"""Deterministic high-precision corridor shard reduction, merging, and retraction."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Iterable

from railsea_lcl_rank.blank_teu_mask.contracts import ScaledSlotFeature
from railsea_lcl_rank.port_slot_ingest.contracts import ValidatedSlot

from .contracts import (
    CorridorAccumulator,
    MergedCorridorMetric,
    PortShardSummary,
)

_SUM_PREC = 64


def _dec(value: float | str) -> Decimal:
    if isinstance(value, str):
        return Decimal(value)
    return Decimal(repr(float(value)))


def _fmt(value: Decimal) -> str:
    return str(+value)


class CorridorShardReducer:
    """Folds port LCL shards deterministically with order invariance and bounded memory."""

    def __init__(self, min_variance_floor: float = 1e-12) -> None:
        self._min_variance_floor = min_variance_floor

    def reduce_validated_slots(
        self,
        slots: Iterable[ValidatedSlot],
        shard_id: str,
        seaport_code: str,
        prior_version: str,
        cutoff_epoch: int,
        scaled_lookup: dict[str, ScaledSlotFeature] | None = None,
    ) -> PortShardSummary:
        """Reduce validated slots into a bounded per-corridor summary, ignoring masked records."""
        ordered = sorted(slots, key=lambda item: item.canonical_key)
        by_corridor: dict[str, list[ValidatedSlot]] = {}
        active_total = 0

        for slot in ordered:
            if not slot.is_active:
                continue
            if slot.prior_version != prior_version:
                raise ValueError(
                    f"prior_version mismatch in shard {shard_id}: {slot.prior_version} != {prior_version}"
                )
            by_corridor.setdefault(slot.corridor_id, []).append(slot)
            active_total += 1

        corridor_states: dict[str, CorridorAccumulator] = {}
        with localcontext() as ctx:
            ctx.prec = _SUM_PREC
            for corridor_id in sorted(by_corridor):
                group = by_corridor[corridor_id]
                w_sum = Decimal(0)
                sc_sum = Decimal(0)
                sc_sq = Decimal(0)
                tf_sum = Decimal(0)
                tf_sq = Decimal(0)
                tr_sum = Decimal(0)
                tr_sq = Decimal(0)
                bk_sum = Decimal(0)
                sig_sum = Decimal(0)
                max_logit = max(_dec(s.congestion_logit) for s in group)
                exp_sum = Decimal(0)

                for slot in group:
                    w = _dec(slot.teu_capacity)
                    sc = _dec(slot.base_rank_score)
                    tf = _dec(slot.tariff_usd_per_cbm)
                    tr = _dec(slot.transit_days)
                    bk = _dec(slot.booked_ratio)
                    lg = _dec(slot.congestion_logit)
                    if scaled_lookup and slot.slot_id in scaled_lookup:
                        sig = _dec(scaled_lookup[slot.slot_id].composite_signal)
                    else:
                        sig = sc

                    w_sum += w
                    sc_sum += w * sc
                    sc_sq += w * sc * sc
                    tf_sum += w * tf
                    tf_sq += w * tf * tf
                    tr_sum += w * tr
                    tr_sq += w * tr * tr
                    bk_sum += w * bk
                    sig_sum += w * sig
                    delta_lg = lg - max_logit
                    if delta_lg < Decimal(-700):
                        delta_lg = Decimal(-700)
                    exp_sum += delta_lg.exp()

                corridor_states[corridor_id] = CorridorAccumulator(
                    corridor_id=corridor_id,
                    prior_version=prior_version,
                    active_count=len(group),
                    weight_sum=_fmt(w_sum),
                    score_w_sum=_fmt(sc_sum),
                    score_sq_w_sum=_fmt(sc_sq),
                    tariff_w_sum=_fmt(tf_sum),
                    tariff_sq_w_sum=_fmt(tf_sq),
                    transit_w_sum=_fmt(tr_sum),
                    transit_sq_w_sum=_fmt(tr_sq),
                    booked_w_sum=_fmt(bk_sum),
                    signal_w_sum=_fmt(sig_sum),
                    max_logit=_fmt(max_logit),
                    exp_sum=_fmt(exp_sum),
                )

        summary = PortShardSummary(
            shard_id=shard_id,
            seaport_code=seaport_code,
            prior_version=prior_version,
            cutoff_epoch=cutoff_epoch,
            slot_count=len(ordered),
            active_count=active_total,
            corridor_states=corridor_states,
            merged_shard_ids=(shard_id,),
            digest="",
        )
        return self._with_digest(summary)

    def _merge_pair(self, left: CorridorAccumulator, right: CorridorAccumulator) -> CorridorAccumulator:
        if left.prior_version != right.prior_version:
            raise ValueError(f"cannot merge mismatched versions: {left.prior_version} vs {right.prior_version}")
        with localcontext() as ctx:
            ctx.prec = _SUM_PREC
            m_left = _dec(left.max_logit)
            m_right = _dec(right.max_logit)
            m_new = m_left if m_left >= m_right else m_right
            s_left = _dec(left.exp_sum) * (m_left - m_new).exp() if (m_left - m_new) > Decimal(-700) else Decimal(0)
            s_right = _dec(right.exp_sum) * (m_right - m_new).exp() if (m_right - m_new) > Decimal(-700) else Decimal(0)

            return CorridorAccumulator(
                corridor_id=left.corridor_id,
                prior_version=left.prior_version,
                active_count=left.active_count + right.active_count,
                weight_sum=_fmt(_dec(left.weight_sum) + _dec(right.weight_sum)),
                score_w_sum=_fmt(_dec(left.score_w_sum) + _dec(right.score_w_sum)),
                score_sq_w_sum=_fmt(_dec(left.score_sq_w_sum) + _dec(right.score_sq_w_sum)),
                tariff_w_sum=_fmt(_dec(left.tariff_w_sum) + _dec(right.tariff_w_sum)),
                tariff_sq_w_sum=_fmt(_dec(left.tariff_sq_w_sum) + _dec(right.tariff_sq_w_sum)),
                transit_w_sum=_fmt(_dec(left.transit_w_sum) + _dec(right.transit_w_sum)),
                transit_sq_w_sum=_fmt(_dec(left.transit_sq_w_sum) + _dec(right.transit_sq_w_sum)),
                booked_w_sum=_fmt(_dec(left.booked_w_sum) + _dec(right.booked_w_sum)),
                signal_w_sum=_fmt(_dec(left.signal_w_sum) + _dec(right.signal_w_sum)),
                max_logit=_fmt(m_new),
                exp_sum=_fmt(s_left + s_right),
            )

    def merge_shards(
        self,
        shards: Iterable[PortShardSummary],
        merged_shard_id: str = "merged",
    ) -> PortShardSummary:
        """Merge multiple port shard summaries commutatively and deduplicate shard IDs."""
        ordered_shards = sorted(shards, key=lambda item: (item.prior_version, item.shard_id))
        if not ordered_shards:
            raise ValueError("cannot merge empty shard sequence")

        prior_version = ordered_shards[0].prior_version
        cutoff_epoch = max(s.cutoff_epoch for s in ordered_shards)
        seen_ids: set[str] = set()
        merged_corridors: dict[str, CorridorAccumulator] = {}
        slot_count = 0
        active_count = 0

        for shard in ordered_shards:
            if shard.prior_version != prior_version:
                raise ValueError(
                    f"mixed prior versions during merge: {shard.prior_version} vs {prior_version}"
                )
            shard_keys = set(shard.merged_shard_ids or (shard.shard_id,))
            if shard_keys & seen_ids:
                continue
            seen_ids.update(shard_keys)
            slot_count += shard.slot_count
            active_count += shard.active_count
            for cid in sorted(shard.corridor_states):
                acc = shard.corridor_states[cid]
                if cid in merged_corridors:
                    merged_corridors[cid] = self._merge_pair(merged_corridors[cid], acc)
                else:
                    merged_corridors[cid] = acc

        summary = PortShardSummary(
            shard_id=merged_shard_id,
            seaport_code="MULTI",
            prior_version=prior_version,
            cutoff_epoch=cutoff_epoch,
            slot_count=slot_count,
            active_count=active_count,
            corridor_states=merged_corridors,
            merged_shard_ids=tuple(sorted(seen_ids)),
            digest="",
        )
        return self._with_digest(summary)

    def retract_shard(
        self,
        base_summary: PortShardSummary,
        retracted: PortShardSummary,
        new_shard_id: str | None = None,
    ) -> PortShardSummary:
        """Subtract exact contributions of a retracted shard from a merged summary."""
        if base_summary.prior_version != retracted.prior_version:
            raise ValueError("cannot retract shard with mismatched prior_version")

        updated_states: dict[str, CorridorAccumulator] = {}
        with localcontext() as ctx:
            ctx.prec = _SUM_PREC
            for cid in sorted(base_summary.corridor_states):
                base_acc = base_summary.corridor_states[cid]
                if cid not in retracted.corridor_states:
                    updated_states[cid] = base_acc
                    continue
                ret_acc = retracted.corridor_states[cid]
                rem_count = base_acc.active_count - ret_acc.active_count
                rem_weight = _dec(base_acc.weight_sum) - _dec(ret_acc.weight_sum)
                if rem_count <= 0 or rem_weight <= Decimal(0):
                    continue

                m_base = _dec(base_acc.max_logit)
                m_ret = _dec(ret_acc.max_logit)
                rem_exp = _dec(base_acc.exp_sum)
                if m_ret <= m_base:
                    shift = m_ret - m_base
                    if shift > Decimal(-700):
                        rem_exp -= _dec(ret_acc.exp_sum) * shift.exp()
                if rem_exp < Decimal(0):
                    rem_exp = Decimal(0)

                updated_states[cid] = CorridorAccumulator(
                    corridor_id=cid,
                    prior_version=base_acc.prior_version,
                    active_count=rem_count,
                    weight_sum=_fmt(rem_weight),
                    score_w_sum=_fmt(_dec(base_acc.score_w_sum) - _dec(ret_acc.score_w_sum)),
                    score_sq_w_sum=_fmt(_dec(base_acc.score_sq_w_sum) - _dec(ret_acc.score_sq_w_sum)),
                    tariff_w_sum=_fmt(_dec(base_acc.tariff_w_sum) - _dec(ret_acc.tariff_w_sum)),
                    tariff_sq_w_sum=_fmt(_dec(base_acc.tariff_sq_w_sum) - _dec(ret_acc.tariff_sq_w_sum)),
                    transit_w_sum=_fmt(_dec(base_acc.transit_w_sum) - _dec(ret_acc.transit_w_sum)),
                    transit_sq_w_sum=_fmt(_dec(base_acc.transit_sq_w_sum) - _dec(ret_acc.transit_sq_w_sum)),
                    booked_w_sum=_fmt(_dec(base_acc.booked_w_sum) - _dec(ret_acc.booked_w_sum)),
                    signal_w_sum=_fmt(_dec(base_acc.signal_w_sum) - _dec(ret_acc.signal_w_sum)),
                    max_logit=_fmt(m_base),
                    exp_sum=_fmt(rem_exp),
                )

        remaining_ids = tuple(
            sid for sid in base_summary.merged_shard_ids if sid not in set(retracted.merged_shard_ids or (retracted.shard_id,))
        )
        summary = PortShardSummary(
            shard_id=new_shard_id or f"{base_summary.shard_id}:retract",
            seaport_code=base_summary.seaport_code,
            prior_version=base_summary.prior_version,
            cutoff_epoch=base_summary.cutoff_epoch,
            slot_count=max(0, base_summary.slot_count - retracted.slot_count),
            active_count=max(0, base_summary.active_count - retracted.active_count),
            corridor_states=updated_states,
            merged_shard_ids=remaining_ids,
            digest="",
        )
        return self._with_digest(summary)

    def materialize_metrics(self, summary: PortShardSummary) -> dict[str, MergedCorridorMetric]:
        """Convert exact decimal corridor accumulators into bounded float metrics."""
        metrics: dict[str, MergedCorridorMetric] = {}
        with localcontext() as ctx:
            ctx.prec = _SUM_PREC
            for cid in sorted(summary.corridor_states):
                acc = summary.corridor_states[cid]
                w = _dec(acc.weight_sum)
                if acc.active_count <= 0 or w <= Decimal(0):
                    continue
                mean_sc = _dec(acc.score_w_sum) / w
                var_sc = (_dec(acc.score_sq_w_sum) / w) - (mean_sc * mean_sc)
                mean_tf = _dec(acc.tariff_w_sum) / w
                var_tf = (_dec(acc.tariff_sq_w_sum) / w) - (mean_tf * mean_tf)
                mean_tr = _dec(acc.transit_w_sum) / w
                var_tr = (_dec(acc.transit_sq_w_sum) / w) - (mean_tr * mean_tr)

                v_sc = max(0.0, float(var_sc))
                v_tf = max(0.0, float(var_tf))
                v_tr = max(0.0, float(var_tr))
                std_tf = 0.0 if v_tf <= self._min_variance_floor else math.sqrt(v_tf)
                std_tr = 0.0 if v_tr <= self._min_variance_floor else math.sqrt(v_tr)
                flat = std_tf == 0.0 and std_tr == 0.0

                metrics[cid] = MergedCorridorMetric(
                    corridor_id=cid,
                    prior_version=acc.prior_version,
                    active_count=acc.active_count,
                    total_teu_weight=float(w),
                    weighted_mean_score=float(mean_sc),
                    score_variance=0.0 if v_sc <= self._min_variance_floor else v_sc,
                    mean_tariff=float(mean_tf),
                    std_tariff=std_tf,
                    mean_transit_days=float(mean_tr),
                    std_transit_days=std_tr,
                    mean_booked_ratio=float(_dec(acc.booked_w_sum) / w),
                    mean_composite_signal=float(_dec(acc.signal_w_sum) / w),
                    is_flat_route=flat,
                )
        return metrics

    @staticmethod
    def _with_digest(summary: PortShardSummary) -> PortShardSummary:
        payload = {
            "version": summary.prior_version,
            "active_count": summary.active_count,
            "corridors": {
                cid: {
                    "c": acc.active_count,
                    "w": acc.weight_sum,
                    "sc": acc.score_w_sum,
                    "sc2": acc.score_sq_w_sum,
                    "tf": acc.tariff_w_sum,
                    "tr": acc.transit_w_sum,
                }
                for cid, acc in sorted(summary.corridor_states.items())
            },
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return PortShardSummary(
            shard_id=summary.shard_id,
            seaport_code=summary.seaport_code,
            prior_version=summary.prior_version,
            cutoff_epoch=summary.cutoff_epoch,
            slot_count=summary.slot_count,
            active_count=summary.active_count,
            corridor_states=summary.corridor_states,
            merged_shard_ids=summary.merged_shard_ids,
            digest=digest,
        )
