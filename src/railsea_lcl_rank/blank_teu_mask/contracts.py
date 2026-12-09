"""Contracts for blank-sailing isolation and corridor feature standardization."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureScaleConfig:
    """Configuration for corridor-level tariff/transit scaling and logit weighting."""

    min_variance_floor: float = 1e-12
    tariff_weight: float = 0.55
    transit_weight: float = 0.45
    congestion_blend: float = 0.20


@dataclass(frozen=True)
class CorridorFeatureStats:
    """Summary statistics for a single intermodal corridor after blank-TEU masking."""

    corridor_id: str
    active_count: int
    masked_count: int
    total_teu_weight: float
    mean_tariff: float
    std_tariff: float
    mean_transit_days: float
    std_transit_days: float
    is_flat_route: bool
    empty_bucket: bool
    logit_anchor: float


@dataclass(frozen=True)
class ScaledSlotFeature:
    """Standardized slot feature vector ready for shard reduction and ranking."""

    slot_id: str
    corridor_id: str
    seaport_code: str
    sailing_epoch: int
    prior_version: str
    teu_weight: float
    base_rank_score: float
    z_tariff: float
    z_transit: float
    attention_weight: float
    composite_signal: float
    is_active: bool


@dataclass(frozen=True)
class ScaledBatchResult:
    """Complete feature scaling output grouped with per-corridor diagnostics."""

    features: tuple[ScaledSlotFeature, ...]
    corridor_stats: dict[str, CorridorFeatureStats] = field(default_factory=dict)
    total_active: int = 0
    total_masked: int = 0
