"""Contracts and exceptions for the SQLite WAL prior store."""

from __future__ import annotations

from dataclasses import dataclass, field


class OptimisticLockError(RuntimeError):
    """Raised when a WAL mutation supplies a stale expected_lock_rev."""


class VersionMismatchError(ValueError):
    """Raised when a shard or operation targets an inactive prior version."""


@dataclass(frozen=True)
class PriorVersionRecord:
    """Published calibration and shrinkage hyperparameters for a prior version."""

    prior_version: str
    global_anchor_score: float
    shrinkage_strength: float
    learning_rate: float
    max_grad_norm: float
    weight_decay: float
    is_active: bool
    created_epoch: int


@dataclass(frozen=True)
class CommitShardRequest:
    """Atomic WAL commit request for a gated corridor shard."""

    idempotency_key: str
    shard_id: str
    prior_version: str
    expected_lock_rev: int
    cutoff_epoch: int
    corridors_payload: dict[str, dict[str, object]]
    attenuation_by_corridor: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CommitShardReceipt:
    """Receipt returned after committing or idempotently replaying a shard."""

    committed: bool
    idempotent_replay: bool
    shard_id: str
    prior_version: str
    new_lock_rev: int
    corridors_updated: int
    message: str


@dataclass(frozen=True)
class RetractShardReceipt:
    """Receipt emitted after retracting a previously committed shard."""

    retracted: bool
    shard_id: str
    prior_version: str
    new_lock_rev: int
    remaining_corridors: int
    message: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Receipt emitted after rolling back to an earlier prior version."""

    target_version: str
    previous_version: str
    new_lock_rev: int
    invalidated_journals: int
    restored_corridors: int
    message: str
    superseded_boards: int = 0


@dataclass(frozen=True)
class PublishBoardReceipt:
    """Receipt returned after publishing or idempotently replaying an official board."""

    published: bool
    idempotent_replay: bool
    board_key: str
    prior_version: str
    basis_lock_rev: int
    certified_count: int
    status: str
    message: str
