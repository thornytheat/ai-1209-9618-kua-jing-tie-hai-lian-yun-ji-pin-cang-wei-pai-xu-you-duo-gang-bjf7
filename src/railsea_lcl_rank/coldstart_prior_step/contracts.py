"""Contracts for new-corridor cold-start prior shrinkage and ranking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PriorUpdateConfig:
    """Hyperparameters governing empirical shrinkage, clipping, and decay."""

    prior_version: str = "v1"
    global_anchor_score: float = 0.55
    shrinkage_strength: float = 12.0
    learning_rate: float = 0.15
    max_grad_norm: float = 0.50
    weight_decay: float = 0.02
    min_score_bound: float = 0.0
    max_score_bound: float = 1.5


@dataclass(frozen=True)
class CorridorPriorState:
    """Version-tagged prior state persisted per cross-border corridor."""

    corridor_id: str
    prior_version: str
    lock_rev: int
    effective_samples: float
    prior_score: float
    shrinkage_weight: float
    cumulative_grad: float
    last_step_epoch: int


@dataclass(frozen=True)
class PriorStepOutcome:
    """Result of applying a corridor shard update to prior states."""

    prior_version: str
    updated_states: dict[str, CorridorPriorState] = field(default_factory=dict)
    applied_corridors: tuple[str, ...] = ()
    clipped_corridors: tuple[str, ...] = ()
    total_grad_norm: float = 0.0


@dataclass(frozen=True)
class RankedSlotScore:
    """Final LCL slot recommendation score combining corridor prior and slot telemetry."""

    slot_id: str
    corridor_id: str
    seaport_code: str
    prior_version: str
    corridor_prior: float
    slot_adjustment: float
    final_rank_score: float
    is_active: bool
