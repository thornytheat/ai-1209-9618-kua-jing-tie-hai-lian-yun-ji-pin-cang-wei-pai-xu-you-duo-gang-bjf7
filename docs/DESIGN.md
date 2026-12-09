# Architecture & System Design — `railsea_lcl_rank`

## 1. Domain Problem

Cross-border rail-sea intermodal LCL consolidation routes connect inland rail hubs (such as Chongqing, Xi'an, and Chengdu) with ocean feeder and mainline sailings through coastal transshipment ports (such as Ningbo, Qingdao, Duisburg, and Rotterdam). Ranking available LCL slots across corridors requires aggregating multi-port telemetry batches and updating cold-start corridor priors without letting blank sailings, padding slots, shard ordering, or stale prior versions corrupt ranking scores.

## 2. Module Topology (Strict Acyclic Graph)

1. **`port_slot_ingest`**: Validates slot fields, filters sentinel/blank/padding records, enforces causal sailing cutoff epochs, and emits canonical sorted slot batches.
2. **`blank_teu_mask`**: Standardizes tariff and transit features per corridor with shifted-origin high-precision centering, zero-variance/empty-bucket guards, and overflow-safe congestion weighting.
3. **`corridor_shard_sum`**: Reduces active slot features into bounded-memory exact decimal corridor accumulators and supports commutative shard folding and exact shard retraction.
4. **`coldstart_prior_step`**: Updates corridor ranking priors via empirical shrinkage toward the global anchor, gradient norm clipping, decay, and generation-tagged accumulator cleanup.
5. **`booking_drift_gate`**: Enforces causal epoch and active-version fences on incoming shards and attenuates extreme port-congestion outliers before persistence.
6. **`freight_wal_store`**: Persists prior versions, corridor checkpoints, shard commit journals, and official rank boards in SQLite WAL mode using `BEGIN IMMEDIATE` optimistic locking, idempotency keys, retraction, and rollback; an application-level reentrant lock serializes writers sharing the connection.
7. **`rank_publish_gate`**: Adjudicates which leading ranks are certified flip-proof while port reports are missing, using displacement bounds derived from the stepper's norm clipping and shrinkage limits; publishes official boards pinned to the exact ledger basis.
8. **`teu_order_replay`**: Verifies numerical parity across single-item, micro-batch, full-batch, shuffled, multi-shard, and padded inputs alongside linear-time/bounded-memory benchmarks and the 10k-record out-of-order replay budget probe.

## 3. Cross-Module State & Version Propagation

`freight_wal_store` acts as the authoritative source for the active `prior_version` and `lock_rev`. When `RailSeaRankingCoordinator` processes a port batch:

1. `port_slot_ingest` tags and filters records against the active `prior_version` and causal `cutoff_epoch`.
2. `blank_teu_mask` and `corridor_shard_sum` compute version-bound features and deterministic shard accumulators.
3. `booking_drift_gate` verifies that shard `prior_version` and `cutoff_epoch` match the live policy and attenuates extreme congestion drift.
4. `coldstart_prior_step` computes the clipped shrinkage prior update, and `freight_wal_store` commits the state atomically under optimistic lock verification.
5. On version rollback, `freight_wal_store` restores the target version checkpoint while `booking_drift_gate` and `coldstart_prior_step` purge stale accumulators and drift baselines from invalidated versions.

## 4. Certified Rank Publishing (Missing-Report Adjudication)

Before the sailing cutoff, some port reports may still be missing, and committing them later moves corridor priors — which can flip already-issued ranks. `rank_publish_gate` lets the coordinator publish the part of the ranking that provably cannot flip:

- A slot's final score is `blend * prior + (1 - blend) * anchor + slot_adj`; missing reports only move `(prior, blend)`.
- Norm clipping bounds any single shard's prior move by `learning_rate * max_grad_norm`; the shrinkage blend `S / (S + m)` is monotone in accumulated weight, so `k` missing shards of at most `max_shard_teu_weight` TEU each move it by an exactly computable amount.
- Per corridor, the worst-case final-score displacement is `delta = blend_max * k * lr * max_grad_norm + (blend_max - blend) * |prior - anchor|`.
- A boundary between adjacent ranks is stable when the score gap strictly exceeds both sides' combined displacement. The longest prefix guarded by stable boundaries is published as `official` (bookable immediately); the tail remains `provisional` until the missing reports arrive.

Official boards are persisted in `freight_wal_store.official_boards` keyed by `order_id:batch_id`:

- **Idempotent retries**: the first committed payload wins; concurrent retries of the same order batch replay it and never insert a second board.
- **Basis fencing**: a first publish requires the ledger `(prior_version, lock_rev)` the scores were computed from to still be current, otherwise the caller retries against the fresh basis.
- **Rollback non-crossing**: `rollback_to_version` supersedes boards of invalidated versions in the same transaction, so a published ranking is never served against a crossed ledger basis.
