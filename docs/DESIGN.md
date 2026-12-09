# Architecture & System Design — `railsea_lcl_rank`

## 1. Domain Problem

Cross-border rail-sea intermodal LCL consolidation routes connect inland rail hubs (such as Chongqing, Xi'an, and Chengdu) with ocean feeder and mainline sailings through coastal transshipment ports (such as Ningbo, Qingdao, Duisburg, and Rotterdam). Ranking available LCL slots across corridors requires aggregating multi-port telemetry batches and updating cold-start corridor priors without letting blank sailings, padding slots, shard ordering, or stale prior versions corrupt ranking scores.

## 2. Module Topology (Strict Acyclic Graph)

1. **`port_slot_ingest`**: Validates slot fields, filters sentinel/blank/padding records, enforces causal sailing cutoff epochs, and emits canonical sorted slot batches.
2. **`blank_teu_mask`**: Standardizes tariff and transit features per corridor with shifted-origin high-precision centering, zero-variance/empty-bucket guards, and overflow-safe congestion weighting.
3. **`corridor_shard_sum`**: Reduces active slot features into bounded-memory exact decimal corridor accumulators and supports commutative shard folding and exact shard retraction.
4. **`coldstart_prior_step`**: Updates corridor ranking priors via empirical shrinkage toward the global anchor, gradient norm clipping, decay, and generation-tagged accumulator cleanup.
5. **`booking_drift_gate`**: Enforces causal epoch and active-version fences on incoming shards and attenuates extreme port-congestion outliers before persistence.
6. **`freight_wal_store`**: Persists prior versions, corridor checkpoints, and shard commit journals in SQLite WAL mode using `BEGIN IMMEDIATE` optimistic locking, idempotency keys, retraction, and rollback.
7. **`teu_order_replay`**: Verifies numerical parity across single-item, micro-batch, full-batch, shuffled, multi-shard, and padded inputs alongside linear-time/bounded-memory benchmarks.

## 3. Cross-Module State & Version Propagation

`freight_wal_store` acts as the authoritative source for the active `prior_version` and `lock_rev`. When `RailSeaRankingCoordinator` processes a port batch:

1. `port_slot_ingest` tags and filters records against the active `prior_version` and causal `cutoff_epoch`.
2. `blank_teu_mask` and `corridor_shard_sum` compute version-bound features and deterministic shard accumulators.
3. `booking_drift_gate` verifies that shard `prior_version` and `cutoff_epoch` match the live policy and attenuates extreme congestion drift.
4. `coldstart_prior_step` computes the clipped shrinkage prior update, and `freight_wal_store` commits the state atomically under optimistic lock verification.
5. On version rollback, `freight_wal_store` restores the target version checkpoint while `booking_drift_gate` and `coldstart_prior_step` purge stale accumulators and drift baselines from invalidated versions.
