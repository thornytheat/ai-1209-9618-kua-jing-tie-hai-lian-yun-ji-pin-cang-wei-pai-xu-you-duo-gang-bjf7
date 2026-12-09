"""Shrinkage prior step updates, gradient clipping, and versioned accumulator cleanup."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Mapping

from railsea_lcl_rank.blank_teu_mask.contracts import ScaledSlotFeature
from railsea_lcl_rank.corridor_shard_sum.contracts import MergedCorridorMetric

from .contracts import (
    CorridorPriorState,
    PriorStepOutcome,
    PriorUpdateConfig,
    RankedSlotScore,
)

_STEP_PREC = 50


def _d(val: float) -> Decimal:
    return Decimal(repr(float(val)))


class ColdStartPriorStepper:
    """Maintains cold-start shrinkage corridor priors with bounded updates and version fencing."""

    def __init__(self, config: PriorUpdateConfig | None = None) -> None:
        self._config = config or PriorUpdateConfig()
        self._pending_accumulators: dict[str, tuple[str, Decimal, Decimal]] = {}

    @property
    def config(self) -> PriorUpdateConfig:
        """Return active prior update configuration."""
        return self._config

    def with_config(self, config: PriorUpdateConfig) -> "ColdStartPriorStepper":
        """Return a new stepper bound to an updated configuration, clearing stale buffers."""
        stepper = ColdStartPriorStepper(config=config)
        return stepper

    def reset_stale_accumulators(self, active_version: str) -> int:
        """Purge any buffered micro-batch accumulators not matching the active prior version."""
        stale_keys = [
            cid for cid, (ver, _, _) in self._pending_accumulators.items() if ver != active_version
        ]
        for key in stale_keys:
            del self._pending_accumulators[key]
        return len(stale_keys)

    def clear_all_accumulators(self) -> int:
        """Flush all pending micro-batch accumulators (used on rollback)."""
        cleared = len(self._pending_accumulators)
        self._pending_accumulators.clear()
        return cleared

    @property
    def pending_versions(self) -> set[str]:
        """Return set of prior versions currently present in pending accumulators."""
        return {ver for ver, _, _ in self._pending_accumulators.values()}

    def buffer_corridor_observation(
        self,
        metric: MergedCorridorMetric,
        attenuation: float = 1.0,
    ) -> None:
        """Stage a corridor observation into the version-checked pending gradient buffer."""
        if metric.prior_version != self._config.prior_version:
            raise ValueError(
                f"stale metric version {metric.prior_version} rejected; active={self._config.prior_version}"
            )
        if metric.active_count <= 0 or metric.total_teu_weight <= 0.0 or attenuation <= 0.0:
            return
        with localcontext() as ctx:
            ctx.prec = _STEP_PREC
            eff_w = _d(metric.total_teu_weight) * _d(attenuation)
            weighted_obs = eff_w * _d(metric.weighted_mean_score)
            if metric.corridor_id in self._pending_accumulators:
                ver, prev_wo, prev_w = self._pending_accumulators[metric.corridor_id]
                if ver != metric.prior_version:
                    raise ValueError(
                        f"accumulator version collision for {metric.corridor_id}: {ver} vs {metric.prior_version}"
                    )
                self._pending_accumulators[metric.corridor_id] = (
                    ver,
                    prev_wo + weighted_obs,
                    prev_w + eff_w,
                )
            else:
                self._pending_accumulators[metric.corridor_id] = (
                    metric.prior_version,
                    weighted_obs,
                    eff_w,
                )

    def apply_metrics(
        self,
        metrics: Mapping[str, MergedCorridorMetric],
        existing_priors: Mapping[str, CorridorPriorState],
        step_epoch: int,
        attenuation_by_corridor: Mapping[str, float] | None = None,
    ) -> PriorStepOutcome:
        """Compute empirical shrinkage prior updates from reduced corridor metrics."""
        attenuation_map = attenuation_by_corridor or {}
        updated_states: dict[str, CorridorPriorState] = dict(existing_priors)
        applied: list[str] = []
        clipped: list[str] = []
        grad_sq_sum = 0.0

        with localcontext() as ctx:
            ctx.prec = _STEP_PREC
            anchor = _d(self._config.global_anchor_score)
            shrink_m = _d(self._config.shrinkage_strength)
            lr = _d(self._config.learning_rate)
            decay = _d(self._config.weight_decay)
            max_norm = _d(self._config.max_grad_norm)

            for cid in sorted(metrics):
                metric = metrics[cid]
                if metric.prior_version != self._config.prior_version:
                    raise ValueError(
                        f"version mismatch for {cid}: expected {self._config.prior_version}, got {metric.prior_version}"
                    )
                atten = float(attenuation_map.get(cid, 1.0))
                if metric.active_count <= 0 or metric.total_teu_weight <= 0.0 or atten <= 0.0:
                    continue

                prev = existing_priors.get(cid)
                if prev is not None and prev.prior_version != self._config.prior_version:
                    prev = None

                prev_samples = _d(prev.effective_samples) if prev else Decimal(0)
                prev_prior = _d(prev.prior_score) if prev else anchor
                prev_cum_grad = _d(prev.cumulative_grad) if prev else Decimal(0)
                prev_rev = prev.lock_rev if prev else 0

                batch_w = _d(metric.total_teu_weight) * _d(atten)
                new_samples = prev_samples + batch_w
                # Cold-start corridors smoothly shrink toward global anchor as sample mass grows.
                shrunk_target = (batch_w * _d(metric.weighted_mean_score) + shrink_m * anchor) / (
                    batch_w + shrink_m
                )
                raw_grad = (shrunk_target - prev_prior) - decay * (prev_prior - anchor)

                if abs(raw_grad) > max_norm:
                    clipped_grad = max_norm if raw_grad > Decimal(0) else -max_norm
                    clipped.append(cid)
                else:
                    clipped_grad = raw_grad

                next_prior = prev_prior + lr * clipped_grad
                lo = _d(self._config.min_score_bound)
                hi = _d(self._config.max_score_bound)
                if next_prior < lo:
                    next_prior = lo
                elif next_prior > hi:
                    next_prior = hi

                shrinkage_weight = float(new_samples / (new_samples + shrink_m))
                grad_float = float(clipped_grad)
                grad_sq_sum += grad_float * grad_float

                updated_states[cid] = CorridorPriorState(
                    corridor_id=cid,
                    prior_version=self._config.prior_version,
                    lock_rev=prev_rev + 1,
                    effective_samples=float(new_samples),
                    prior_score=float(next_prior),
                    shrinkage_weight=shrinkage_weight,
                    cumulative_grad=float(prev_cum_grad + clipped_grad),
                    last_step_epoch=step_epoch,
                )
                applied.append(cid)

        return PriorStepOutcome(
            prior_version=self._config.prior_version,
            updated_states=updated_states,
            applied_corridors=tuple(applied),
            clipped_corridors=tuple(clipped),
            total_grad_norm=math.sqrt(grad_sq_sum),
        )

    def flush_buffered_step(
        self,
        existing_priors: Mapping[str, CorridorPriorState],
        step_epoch: int,
    ) -> PriorStepOutcome:
        """Convert buffered observations into metrics and execute a prior step."""
        self.reset_stale_accumulators(self._config.prior_version)
        synth_metrics: dict[str, MergedCorridorMetric] = {}
        with localcontext() as ctx:
            ctx.prec = _STEP_PREC
            for cid, (ver, weighted_obs, eff_w) in sorted(self._pending_accumulators.items()):
                if eff_w <= Decimal(0):
                    continue
                obs_mean = float(weighted_obs / eff_w)
                synth_metrics[cid] = MergedCorridorMetric(
                    corridor_id=cid,
                    prior_version=ver,
                    active_count=1,
                    total_teu_weight=float(eff_w),
                    weighted_mean_score=obs_mean,
                    score_variance=0.0,
                    mean_tariff=0.0,
                    std_tariff=0.0,
                    mean_transit_days=0.0,
                    std_transit_days=0.0,
                    mean_booked_ratio=0.0,
                    mean_composite_signal=obs_mean,
                    is_flat_route=True,
                )
        self._pending_accumulators.clear()
        return self.apply_metrics(synth_metrics, existing_priors, step_epoch)

    def score_candidate_slots(
        self,
        scaled_features: Iterable[ScaledSlotFeature],
        priors: Mapping[str, CorridorPriorState],
    ) -> list[RankedSlotScore]:
        """Score and rank active candidate LCL slots using smoothed corridor priors."""
        ranked: list[RankedSlotScore] = []
        for feat in scaled_features:
            if not feat.is_active:
                ranked.append(
                    RankedSlotScore(
                        slot_id=feat.slot_id,
                        corridor_id=feat.corridor_id,
                        seaport_code=feat.seaport_code,
                        prior_version=self._config.prior_version,
                        corridor_prior=0.0,
                        slot_adjustment=0.0,
                        final_rank_score=0.0,
                        is_active=False,
                    )
                )
                continue
            prior_state = priors.get(feat.corridor_id)
            if prior_state is not None and prior_state.prior_version == self._config.prior_version:
                base_prior = prior_state.prior_score
                blend = prior_state.shrinkage_weight
            else:
                base_prior = self._config.global_anchor_score
                blend = 0.0

            slot_adj = feat.composite_signal - feat.base_rank_score
            final_score = blend * base_prior + (1.0 - blend) * self._config.global_anchor_score + slot_adj
            ranked.append(
                RankedSlotScore(
                    slot_id=feat.slot_id,
                    corridor_id=feat.corridor_id,
                    seaport_code=feat.seaport_code,
                    prior_version=self._config.prior_version,
                    corridor_prior=base_prior,
                    slot_adjustment=slot_adj,
                    final_rank_score=final_score,
                    is_active=True,
                )
            )

        ranked.sort(
            key=lambda item: (
                0 if item.is_active else 1,
                -item.final_rank_score,
                item.corridor_id,
                item.slot_id,
            )
        )
        return ranked
