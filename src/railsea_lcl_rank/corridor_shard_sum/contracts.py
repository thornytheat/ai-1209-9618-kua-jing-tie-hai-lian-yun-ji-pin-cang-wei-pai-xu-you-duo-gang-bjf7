"""Contracts for bounded-memory deterministic corridor shard accumulators."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CorridorAccumulator:
    """Exact high-precision sufficient statistics for a corridor inside a port shard."""

    corridor_id: str
    prior_version: str
    active_count: int
    weight_sum: str
    score_w_sum: str
    score_sq_w_sum: str
    tariff_w_sum: str
    tariff_sq_w_sum: str
    transit_w_sum: str
    transit_sq_w_sum: str
    booked_w_sum: str
    signal_w_sum: str
    max_logit: str
    exp_sum: str


@dataclass(frozen=True)
class PortShardSummary:
    """Immutable reduced summary for a single port or micro-batch LCL shard."""

    shard_id: str
    seaport_code: str
    prior_version: str
    cutoff_epoch: int
    slot_count: int
    active_count: int
    corridor_states: dict[str, CorridorAccumulator] = field(default_factory=dict)
    merged_shard_ids: tuple[str, ...] = ()
    digest: str = ""


@dataclass(frozen=True)
class MergedCorridorMetric:
    """Materialized floating-point corridor metrics derived from merged accumulators."""

    corridor_id: str
    prior_version: str
    active_count: int
    total_teu_weight: float
    weighted_mean_score: float
    score_variance: float
    mean_tariff: float
    std_tariff: float
    mean_transit_days: float
    std_transit_days: float
    mean_booked_ratio: float
    mean_composite_signal: float
    is_flat_route: bool
