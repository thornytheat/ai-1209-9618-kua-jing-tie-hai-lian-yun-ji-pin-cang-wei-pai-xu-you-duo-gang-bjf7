"""Offset-stable feature scaling and strict zero-contribution blank-slot masking."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable

from railsea_lcl_rank.port_slot_ingest.contracts import ValidatedSlot

from .contracts import (
    CorridorFeatureStats,
    FeatureScaleConfig,
    ScaledBatchResult,
    ScaledSlotFeature,
)

_HIGH_PREC = 56


def _to_dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


class BlankTeuFeatureScaler:
    """Standardizes corridor slot features while isolating blank sailings and padding."""

    def __init__(self, config: FeatureScaleConfig | None = None) -> None:
        self._config = config or FeatureScaleConfig()

    @property
    def config(self) -> FeatureScaleConfig:
        """Return scaling hyperparameters."""
        return self._config

    @staticmethod
    def compute_bounded_attention(logits: Iterable[float], active_flags: Iterable[bool]) -> list[float]:
        """Compute shift-stabilized normalized exponential weights over active slots only."""
        logit_list = [float(x) for x in logits]
        flag_list = [bool(f) for f in active_flags]
        active_logits = [val for val, active in zip(logit_list, flag_list) if active]
        if not active_logits:
            return [0.0 for _ in logit_list]

        max_logit = max(active_logits)
        raw_exps = [
            math.exp(max(-700.0, min(0.0, val - max_logit))) if active else 0.0
            for val, active in zip(logit_list, flag_list)
        ]
        denom = sum(raw_exps)
        if denom <= 0.0 or not math.isfinite(denom):
            active_count = len(active_logits)
            uniform = 1.0 / active_count
            return [uniform if active else 0.0 for active in flag_list]
        return [val / denom if active else 0.0 for val, active in zip(raw_exps, flag_list)]

    @staticmethod
    def _shifted_weighted_moments(
        values: list[float],
        weights: list[float],
        min_var_floor: float,
    ) -> tuple[float, float, bool]:
        """Compute weighted mean and standard deviation using shifted high-precision centering."""
        if not values:
            return 0.0, 0.0, True

        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            dec_vals = [_to_dec(v) for v in values]
            dec_wts = [_to_dec(w) for w in weights]
            total_w = sum(dec_wts, Decimal(0))
            if total_w <= Decimal(0):
                return 0.0, 0.0, True

            anchor = min(dec_vals)
            shifted = [v - anchor for v in dec_vals]
            weighted_shift_sum = sum((w * d for w, d in zip(dec_wts, shifted)), Decimal(0))
            shifted_mean = weighted_shift_sum / total_w
            mean_val = anchor + shifted_mean

            sq_dev_sum = sum(
                (w * ((d - shifted_mean) ** 2) for w, d in zip(dec_wts, shifted)),
                Decimal(0),
            )
            var_dec = sq_dev_sum / total_w
            if var_dec < Decimal(0):
                var_dec = Decimal(0)
            var_float = float(var_dec)
            if var_float <= min_var_floor:
                return float(mean_val), 0.0, True
            return float(mean_val), math.sqrt(var_float), False

    def scale_slots(self, slots: Iterable[ValidatedSlot]) -> ScaledBatchResult:
        """Compute corridor stats and scaled feature vectors with strict blank-TEU isolation."""
        ordered = sorted(slots, key=lambda item: item.canonical_key)
        by_corridor: dict[str, list[ValidatedSlot]] = {}
        for slot in ordered:
            by_corridor.setdefault(slot.corridor_id, []).append(slot)

        corridor_stats: dict[str, CorridorFeatureStats] = {}
        scaled_features: list[ScaledSlotFeature] = []
        total_active = 0
        total_masked = 0

        for corridor_id in sorted(by_corridor):
            group = by_corridor[corridor_id]
            active_slots = [s for s in group if s.is_active]
            masked_count = len(group) - len(active_slots)
            total_active += len(active_slots)
            total_masked += masked_count

            if not active_slots:
                corridor_stats[corridor_id] = CorridorFeatureStats(
                    corridor_id=corridor_id,
                    active_count=0,
                    masked_count=masked_count,
                    total_teu_weight=0.0,
                    mean_tariff=0.0,
                    std_tariff=0.0,
                    mean_transit_days=0.0,
                    std_transit_days=0.0,
                    is_flat_route=True,
                    empty_bucket=True,
                    logit_anchor=0.0,
                )
                for slot in group:
                    scaled_features.append(self._zero_feature(slot))
                continue

            weights = [s.teu_capacity for s in active_slots]
            tariffs = [s.tariff_usd_per_cbm for s in active_slots]
            transits = [s.transit_days for s in active_slots]

            mean_tariff, std_tariff, flat_tariff = self._shifted_weighted_moments(
                tariffs, weights, self._config.min_variance_floor
            )
            mean_transit, std_transit, flat_transit = self._shifted_weighted_moments(
                transits, weights, self._config.min_variance_floor
            )

            with localcontext() as ctx:
                ctx.prec = _HIGH_PREC
                total_w_float = float(sum((_to_dec(w) for w in weights), Decimal(0)))

            attn_all = self.compute_bounded_attention(
                (s.congestion_logit for s in group),
                (s.is_active for s in group),
            )
            logit_anchor = max(s.congestion_logit for s in active_slots)
            is_flat = flat_tariff and flat_transit

            corridor_stats[corridor_id] = CorridorFeatureStats(
                corridor_id=corridor_id,
                active_count=len(active_slots),
                masked_count=masked_count,
                total_teu_weight=total_w_float,
                mean_tariff=mean_tariff,
                std_tariff=std_tariff,
                mean_transit_days=mean_transit,
                std_transit_days=std_transit,
                is_flat_route=is_flat,
                empty_bucket=False,
                logit_anchor=logit_anchor,
            )

            for slot, attn in zip(group, attn_all):
                if not slot.is_active:
                    scaled_features.append(self._zero_feature(slot))
                    continue

                with localcontext() as ctx:
                    ctx.prec = _HIGH_PREC
                    z_tf = (
                        0.0
                        if flat_tariff or std_tariff <= 0.0
                        else float((_to_dec(slot.tariff_usd_per_cbm) - _to_dec(mean_tariff)) / _to_dec(std_tariff))
                    )
                    z_tr = (
                        0.0
                        if flat_transit or std_transit <= 0.0
                        else float((_to_dec(slot.transit_days) - _to_dec(mean_transit)) / _to_dec(std_transit))
                    )
                # Lower tariff and shorter transit days increase composite LCL slot attractiveness.
                signal = (
                    slot.base_rank_score
                    - self._config.tariff_weight * z_tf
                    - self._config.transit_weight * z_tr
                    + self._config.congestion_blend * (1.0 - slot.booked_ratio) * attn
                )
                scaled_features.append(
                    ScaledSlotFeature(
                        slot_id=slot.slot_id,
                        corridor_id=slot.corridor_id,
                        seaport_code=slot.seaport_code,
                        sailing_epoch=slot.sailing_epoch,
                        prior_version=slot.prior_version,
                        teu_weight=slot.teu_capacity,
                        base_rank_score=slot.base_rank_score,
                        z_tariff=z_tf,
                        z_transit=z_tr,
                        attention_weight=attn,
                        composite_signal=signal,
                        is_active=True,
                    )
                )

        scaled_features.sort(
            key=lambda item: (item.corridor_id, item.seaport_code, item.sailing_epoch, item.slot_id)
        )
        return ScaledBatchResult(
            features=tuple(scaled_features),
            corridor_stats=corridor_stats,
            total_active=total_active,
            total_masked=total_masked,
        )

    @staticmethod
    def _zero_feature(slot: ValidatedSlot) -> ScaledSlotFeature:
        return ScaledSlotFeature(
            slot_id=slot.slot_id,
            corridor_id=slot.corridor_id,
            seaport_code=slot.seaport_code,
            sailing_epoch=slot.sailing_epoch,
            prior_version=slot.prior_version,
            teu_weight=0.0,
            base_rank_score=0.0,
            z_tariff=0.0,
            z_transit=0.0,
            attention_weight=0.0,
            composite_signal=0.0,
            is_active=False,
        )
