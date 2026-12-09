# Specification — `railsea_lcl_rank`

## 1. Numerical & Operational Invariants

- **Blank-Slot & Padding Isolation**: Records marked `is_blank_sailing=True`, `is_padding=True`, having `teu_capacity <= 0`, or containing sentinel/non-finite feature values must contribute zero weight to corridor means, variances, attention normalizers, shard accumulators, and prior updates.
- **Batching & Order Equivalence**: Given the same active slot set under a fixed `prior_version` and `cutoff_epoch`, single-item processing, micro-batching, full-batching, arbitrary record permutations, and multi-port shard folding must yield identical corridor metrics and prior updates within `1e-12`.
- **Large-Offset & Flat-Route Safety**: Large baseline feature offsets (e.g. `1e9 + delta`) must not cause variance cancellation or negative variance; empty buckets and zero-variance corridors must produce `0.0` standardized signals without raising division-by-zero errors.
- **Extreme Congestion Weighting**: Exponential congestion weights must remain finite and normalized across active slots even when logits reach `+/- 900.0`.
- **Causal Schedule Fence**: Slots or shards exceeding `cutoff_epoch` must be quarantined and excluded from live corridor metrics and prior commits.
- **Transactional Consistency**: SQLite WAL commits enforce `expected_lock_rev` optimistic locking, deduplicate repeated `idempotency_key` submissions, support exact `retract_shard` reversal, and isolate stale accumulators across version rollbacks. All `BEGIN IMMEDIATE` writers on the shared connection are serialized by an application-level reentrant lock, so concurrent retries of the same order/batch commit exactly once.
- **Certified Rank Publishing Under Missing Reports**: With `k` port reports still missing before cutoff, a rank boundary is certified flip-proof when the score gap exceeds the sum of both sides' worst-case displacement `delta = blend_max * k * lr * max_grad_norm + (blend_max - blend) * |prior - anchor|` (per corridor, bounded by `max_shard_teu_weight` per missing shard). The longest certified prefix is published as `official`; the tail stays `provisional` so confirmable slots can be booked before cutoff.
- **Official Board Idempotency & Basis Fencing**: Official boards are keyed by `order_id:batch_id`; concurrent retries never insert a second board. Each board is pinned to the exact ledger basis `(prior_version, lock_rev)` it was computed from — a stale basis is rejected — and a version rollback supersedes cross-version boards in the same transaction, so published ranks never cross ledger versions.
- **Large-Scale Replay Budget**: After 10,000 out-of-order multi-port shard records arrive, corridor priors, candidate scores, and rank order must equal the single full-batch result within `1e-12`, in at most 6 seconds wall-clock and 32 MiB peak traced memory.

## 2. HTTP API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness check |
| `GET` | `/routes` | List registered HTTP routes |
| `GET` | `/api/v1/priors` | Inspect active prior version, lock revision, and corridor states |
| `POST` | `/api/v1/batches/commit` | Ingest, scale, gate, and atomically commit a port LCL shard |
| `POST` | `/api/v1/priors/rollback` | Roll back active prior version and purge stale accumulators |
| `POST` | `/api/v1/shards/retract` | Retract a previously committed port shard |
| `POST` | `/api/v1/rank` | Score candidate LCL slots using current corridor priors |
| `POST` | `/api/v1/boards/publish` | Adjudicate and idempotently publish the certified official rank board |
| `GET` | `/api/v1/boards?key=ORDER:BATCH` | Load a published board and whether its ledger basis is still current |
