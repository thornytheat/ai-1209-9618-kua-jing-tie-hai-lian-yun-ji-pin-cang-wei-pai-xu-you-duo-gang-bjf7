"""Contracts for shard admission gating, drift attenuation, and version fencing."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DriftGatePolicy:
    """Safety thresholds for shard causal window, version alignment, and drift control."""

    active_prior_version: str = "v1"
    max_allowed_epoch: int = 10_000
    z_outlier_threshold: float = 4.5
    attenuation_factor: float = 0.25
    max_congestion_ratio: float = 0.98
    min_active_corridor_weight: float = 1e-6
    fallback_scale: float = 0.15


@dataclass(frozen=True)
class CorridorDriftReport:
    """Per-corridor drift assessment and attenuation weight."""

    corridor_id: str
    prior_version: str
    z_drift: float
    mean_booked_ratio: float
    attenuation_weight: float
    trust_score: float
    attenuated: bool
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class ShardGateVerdict:
    """Gate decision emitted for an incoming port shard summary."""

    shard_id: str
    accepted: bool
    prior_version: str
    cutoff_epoch: int
    action: str
    reasons: tuple[str, ...] = ()
    attenuation_by_corridor: dict[str, float] = field(default_factory=dict)
    corridor_reports: dict[str, CorridorDriftReport] = field(default_factory=dict)
    quarantined_corridors: tuple[str, ...] = ()
    attenuated_corridors: tuple[str, ...] = ()
