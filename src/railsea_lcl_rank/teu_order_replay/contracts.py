"""Contracts for batch parity verification, fault replay, and linear bench probes."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity measurements across batching, shuffling, sharding, and padding."""

    passed: bool
    item_count: int
    active_count: int
    single_vs_full_diff: float
    micro_vs_full_diff: float
    shuffle_vs_full_diff: float
    shard_split_diff: float
    padded_vs_clean_diff: float
    max_prior_diff: float
    tolerance: float
    corridors_checked: int
    details: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchMetrics:
    """Linear throughput, P95 batch latency, and tracemalloc memory footprint."""

    items: int
    batches: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    memory_bytes_per_item: float


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end adversarial verification summary across all safety invariants."""

    parity_passed: bool
    offset_stability_passed: bool
    extreme_logit_passed: bool
    causal_fence_passed: bool
    rollback_isolation_passed: bool
    retraction_passed: bool
    idempotency_passed: bool
    optimistic_lock_passed: bool
    all_passed: bool
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class LargeScaleReplayReport:
    """Ten-thousand-record out-of-order shard replay parity and resource budgets."""

    passed: bool
    items: int
    shards: int
    max_prior_diff: float
    max_score_diff: float
    rank_order_identical: bool
    elapsed_s: float
    peak_memory_mb: float
    time_budget_s: float
    mem_budget_mb: float
    tolerance: float
