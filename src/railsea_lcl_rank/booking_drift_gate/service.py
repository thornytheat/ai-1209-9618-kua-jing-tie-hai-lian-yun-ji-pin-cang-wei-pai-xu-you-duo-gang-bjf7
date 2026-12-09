"""Congestion anomaly attenuation, causal window fence, and rollback baseline cleanup."""

from __future__ import annotations

import math
from typing import Mapping

from railsea_lcl_rank.coldstart_prior_step.contracts import CorridorPriorState
from railsea_lcl_rank.corridor_shard_sum.contracts import (
    MergedCorridorMetric,
    PortShardSummary,
)

from .contracts import (
    CorridorDriftReport,
    DriftGatePolicy,
    ShardGateVerdict,
)


class BookingDriftGate:
    """Guards prior updates against future schedules, stale versions, and congestion spikes."""

    def __init__(self, policy: DriftGatePolicy | None = None) -> None:
        self._policy = policy or DriftGatePolicy()
        self._drift_baselines: dict[str, tuple[str, float, int]] = {}

    @property
    def policy(self) -> DriftGatePolicy:
        """Return active drift gate policy."""
        return self._policy

    def update_policy(self, policy: DriftGatePolicy) -> int:
        """Update gate policy and evict baselines belonging to different prior versions."""
        self._policy = policy
        return self.purge_stale_baselines(policy.active_prior_version)

    def on_version_rollback(self, target_version: str, max_allowed_epoch: int) -> int:
        """Switch gate policy back to target version and purge all mismatched drift baselines."""
        self._policy = DriftGatePolicy(
            active_prior_version=target_version,
            max_allowed_epoch=max_allowed_epoch,
            z_outlier_threshold=self._policy.z_outlier_threshold,
            attenuation_factor=self._policy.attenuation_factor,
            max_congestion_ratio=self._policy.max_congestion_ratio,
            min_active_corridor_weight=self._policy.min_active_corridor_weight,
            fallback_scale=self._policy.fallback_scale,
        )
        return self.purge_stale_baselines(target_version)

    def purge_stale_baselines(self, active_version: str) -> int:
        """Remove cached corridor drift baselines not matching the active version."""
        stale = [
            cid for cid, (ver, _, _) in self._drift_baselines.items() if ver != active_version
        ]
        for cid in stale:
            del self._drift_baselines[cid]
        return len(stale)

    @property
    def tracked_baseline_versions(self) -> set[str]:
        """Return prior versions currently retained in drift baselines."""
        return {ver for ver, _, _ in self._drift_baselines.values()}

    @staticmethod
    def _bounded_trust_scores(raw_logits: Mapping[str, float]) -> dict[str, float]:
        """Convert arbitrary-scale drift logits into normalized finite trust weights."""
        if not raw_logits:
            return {}
        max_val = max(raw_logits.values())
        shifted = {
            cid: math.exp(max(-700.0, min(0.0, val - max_val)))
            for cid, val in raw_logits.items()
        }
        total = sum(shifted.values())
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(raw_logits)
            return {cid: uniform for cid in raw_logits}
        return {cid: val / total for cid, val in shifted.items()}

    def evaluate_shard(
        self,
        summary: PortShardSummary,
        metrics: Mapping[str, MergedCorridorMetric],
        existing_priors: Mapping[str, CorridorPriorState],
    ) -> ShardGateVerdict:
        """Evaluate shard version, causal epoch, and corridor congestion anomalies."""
        if summary.prior_version != self._policy.active_prior_version:
            return ShardGateVerdict(
                shard_id=summary.shard_id,
                accepted=False,
                prior_version=summary.prior_version,
                cutoff_epoch=summary.cutoff_epoch,
                action="reject_version_mismatch",
                reasons=(
                    f"shard prior_version={summary.prior_version} != active={self._policy.active_prior_version}",
                ),
            )

        if summary.cutoff_epoch > self._policy.max_allowed_epoch:
            return ShardGateVerdict(
                shard_id=summary.shard_id,
                accepted=False,
                prior_version=summary.prior_version,
                cutoff_epoch=summary.cutoff_epoch,
                action="reject_future_epoch",
                reasons=(
                    f"cutoff_epoch={summary.cutoff_epoch} > max_allowed={self._policy.max_allowed_epoch}",
                ),
            )

        if summary.active_count <= 0 or not metrics:
            return ShardGateVerdict(
                shard_id=summary.shard_id,
                accepted=True,
                prior_version=summary.prior_version,
                cutoff_epoch=summary.cutoff_epoch,
                action="accept_empty_shard",
                reasons=("no_active_slots",),
            )

        raw_trust_logits: dict[str, float] = {}
        z_by_corridor: dict[str, float] = {}

        for cid in sorted(metrics):
            metric = metrics[cid]
            prior_state = existing_priors.get(cid)
            baseline = (
                prior_state.prior_score
                if prior_state is not None and prior_state.prior_version == self._policy.active_prior_version
                else metric.weighted_mean_score
            )
            scale = max(
                self._policy.fallback_scale,
                math.sqrt(max(0.0, metric.score_variance)),
            )
            z_drift = abs(metric.weighted_mean_score - baseline) / scale
            z_by_corridor[cid] = z_drift
            # High negative drift or extreme logit stays bounded without underflowing to zero.
            raw_trust_logits[cid] = -min(500.0, z_drift)

        trust_scores = self._bounded_trust_scores(raw_trust_logits)
        attenuation_map: dict[str, float] = {}
        reports: dict[str, CorridorDriftReport] = {}
        attenuated_list: list[str] = []
        quarantined_list: list[str] = []

        for cid in sorted(metrics):
            metric = metrics[cid]
            z_drift = z_by_corridor[cid]
            trust = trust_scores.get(cid, 1.0)

            if metric.total_teu_weight < self._policy.min_active_corridor_weight:
                quarantined_list.append(cid)
                attenuation_map[cid] = 0.0
                reports[cid] = CorridorDriftReport(
                    corridor_id=cid,
                    prior_version=summary.prior_version,
                    z_drift=z_drift,
                    mean_booked_ratio=metric.mean_booked_ratio,
                    attenuation_weight=0.0,
                    trust_score=trust,
                    attenuated=False,
                    quarantined=True,
                    reason="below_min_teu_weight",
                )
                continue

            is_congested = metric.mean_booked_ratio >= self._policy.max_congestion_ratio
            is_outlier = z_drift > self._policy.z_outlier_threshold
            if is_congested or is_outlier:
                weight = self._policy.attenuation_factor
                attenuated_list.append(cid)
                reason = "congestion_and_drift_attenuated" if (is_congested and is_outlier) else (
                    "congestion_spike_attenuated" if is_congested else "score_drift_attenuated"
                )
                attenuated = True
            else:
                weight = 1.0
                reason = "nominal"
                attenuated = False

            attenuation_map[cid] = weight
            self._drift_baselines[cid] = (
                summary.prior_version,
                metric.weighted_mean_score,
                summary.cutoff_epoch,
            )
            reports[cid] = CorridorDriftReport(
                corridor_id=cid,
                prior_version=summary.prior_version,
                z_drift=z_drift,
                mean_booked_ratio=metric.mean_booked_ratio,
                attenuation_weight=weight,
                trust_score=trust,
                attenuated=attenuated,
                quarantined=False,
                reason=reason,
            )

        action = "accept_with_attenuation" if attenuated_list else "accept_nominal"
        return ShardGateVerdict(
            shard_id=summary.shard_id,
            accepted=True,
            prior_version=summary.prior_version,
            cutoff_epoch=summary.cutoff_epoch,
            action=action,
            reasons=tuple(sorted({r.reason for r in reports.values()})),
            attenuation_by_corridor=attenuation_map,
            corridor_reports=reports,
            quarantined_corridors=tuple(quarantined_list),
            attenuated_corridors=tuple(attenuated_list),
        )
