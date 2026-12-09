"""Contracts for missing-report rank adjudication and certified official boards."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankPublishPolicy:
    """Assumption bounds used to certify rank stability under missing port reports.

    ``max_shard_teu_weight`` upper-bounds the active TEU weight a single missing
    port shard may contribute; ``safety_margin`` (>= 1.0) inflates the derived
    movement bound for extra conservatism.
    """

    max_shard_teu_weight: float = 500.0
    safety_margin: float = 1.0


@dataclass(frozen=True)
class CertifiedRankEntry:
    """One ranked slot annotated with its publish status and movement bound."""

    rank: int
    slot_id: str
    corridor_id: str
    seaport_code: str
    final_rank_score: float
    movement_bound: float
    status: str  # "official" | "provisional"


@dataclass(frozen=True)
class OfficialRankBoard:
    """Version-bound certified ranking ledger published for one order batch.

    ``prior_version`` and ``basis_lock_rev`` pin the exact WAL ledger basis the
    scores were computed from, so a ledger rollback can never cross versions
    with a published board: boards of invalidated versions are superseded in
    the same rollback transaction.
    """

    board_key: str
    prior_version: str
    basis_lock_rev: int
    missing_shard_count: int
    certified_count: int
    entries: tuple[CertifiedRankEntry, ...] = ()
    board_digest: str = ""
    status: str = "ACTIVE"  # "ACTIVE" | "SUPERSEDED"
