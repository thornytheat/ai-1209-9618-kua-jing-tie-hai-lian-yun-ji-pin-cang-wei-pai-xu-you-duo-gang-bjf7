"""Certified-prefix rank adjudication under missing pre-cutoff port reports.

A slot's final score is ``blend * prior + (1 - blend) * anchor + slot_adj``.
Missing port reports only move ``(prior, blend)``; ``slot_adj`` is computed from
the candidate set itself. Prior updates are norm-clipped, so one committed shard
moves any corridor prior by at most ``learning_rate * max_grad_norm`` (clamping
to score bounds only shrinks the move), and one shard of at most
``max_shard_teu_weight`` TEU moves the shrinkage blend ``b = S / (S + m)`` by an
exactly computable amount. For ``k`` missing shards the worst-case per-corridor
score displacement is therefore

    delta = blend_max * k * lr * max_grad_norm + (blend_max - blend) * |prior - anchor|

with ``blend_max = (S + k * w_max) / (S + k * w_max + m)`` (blend is monotone in
accumulated weight). A boundary between adjacent ranks cannot flip when the
score gap exceeds the sum of both sides' displacement bounds, so the longest
prefix guarded by stable boundaries is certified as officially publishable;
the remainder stays provisional until the missing reports arrive.
"""

from __future__ import annotations

import hashlib
import json
from typing import Mapping, Sequence

from railsea_lcl_rank.coldstart_prior_step.contracts import (
    CorridorPriorState,
    PriorUpdateConfig,
    RankedSlotScore,
)

from .contracts import CertifiedRankEntry, RankPublishPolicy


class RankPublishAdjudicator:
    """Decides which leading ranks are flip-proof while port reports are missing."""

    def __init__(self, config: PriorUpdateConfig, policy: RankPublishPolicy | None = None) -> None:
        self._config = config
        self._policy = policy or RankPublishPolicy()

    @property
    def policy(self) -> RankPublishPolicy:
        """Return the active rank publish policy."""
        return self._policy

    def corridor_movement_bound(
        self,
        state: CorridorPriorState | None,
        missing_shard_count: int,
    ) -> float:
        """Upper-bound one corridor's final-score displacement from missing shards."""
        if missing_shard_count <= 0:
            return 0.0
        cfg = self._config
        anchor = cfg.global_anchor_score
        if state is None or state.prior_version != cfg.prior_version:
            samples, blend, prior = 0.0, 0.0, anchor
        else:
            samples = max(0.0, float(state.effective_samples))
            blend = min(1.0, max(0.0, float(state.shrinkage_weight)))
            prior = float(state.prior_score)

        future_weight = missing_shard_count * self._policy.max_shard_teu_weight
        denom = samples + future_weight + cfg.shrinkage_strength
        blend_max = (samples + future_weight) / denom if denom > 0.0 else 1.0
        prior_shift = missing_shard_count * cfg.learning_rate * cfg.max_grad_norm
        blend_drift = max(0.0, blend_max - blend)
        delta = blend_max * prior_shift + blend_drift * abs(prior - anchor)
        return delta * max(1.0, self._policy.safety_margin)

    def adjudicate(
        self,
        ranked: Sequence[RankedSlotScore],
        priors: Mapping[str, CorridorPriorState],
        missing_shard_count: int,
    ) -> tuple[list[CertifiedRankEntry], int]:
        """Split ranked active slots into a certified official prefix and a provisional tail."""
        if missing_shard_count < 0:
            raise ValueError("missing_shard_count must be >= 0")
        active = [item for item in ranked if item.is_active]

        bounds: list[float] = []
        corridor_cache: dict[str, float] = {}
        for item in active:
            cid = item.corridor_id
            if cid not in corridor_cache:
                corridor_cache[cid] = self.corridor_movement_bound(
                    priors.get(cid), missing_shard_count
                )
            bounds.append(corridor_cache[cid])

        certified_len = len(active)
        for idx in range(len(active) - 1):
            gap = active[idx].final_rank_score - active[idx + 1].final_rank_score
            delta_sum = bounds[idx] + bounds[idx + 1]
            # Zero displacement keeps deterministic tie-break order; otherwise the
            # gap must strictly exceed the worst-case mutual displacement.
            stable = delta_sum == 0.0 or gap > delta_sum
            if not stable:
                certified_len = idx
                break

        entries = [
            CertifiedRankEntry(
                rank=idx + 1,
                slot_id=item.slot_id,
                corridor_id=item.corridor_id,
                seaport_code=item.seaport_code,
                final_rank_score=item.final_rank_score,
                movement_bound=bounds[idx],
                status="official" if idx < certified_len else "provisional",
            )
            for idx, item in enumerate(active)
        ]
        return entries, certified_len

    @staticmethod
    def compute_board_digest(
        board_key: str,
        prior_version: str,
        basis_lock_rev: int,
        entries: Sequence[CertifiedRankEntry],
    ) -> str:
        """Compute a deterministic digest binding board content to its ledger basis."""
        payload = {
            "k": board_key,
            "v": prior_version,
            "rev": basis_lock_rev,
            "e": [
                [entry.rank, entry.slot_id, f"{entry.final_rank_score:.12g}", entry.status]
                for entry in entries
            ],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
