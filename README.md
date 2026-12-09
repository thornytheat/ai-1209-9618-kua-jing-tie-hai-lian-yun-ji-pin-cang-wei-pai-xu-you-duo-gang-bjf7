> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# railsea_lcl_rank

Cross-border rail-sea intermodal LCL (Less-than-Container-Load) slot ranking feature batching, shard reduction, and cold-start corridor prior smoothing service built exclusively on the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m railsea_lcl_rank.cli demo
PYTHONPATH=src python3 -m railsea_lcl_rank.cli bench --items 400
PYTHONPATH=src python3 -m railsea_lcl_rank.cli fault-replay
PYTHONPATH=src python3 -m railsea_lcl_rank.cli replay --items 10000 --time-budget-s 6 --mem-budget-mb 32

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m railsea_lcl_rank.cli serve --host 0.0.0.0 --port 8000
```

## Capabilities

- **Intermodal Slot Intake (`port_slot_ingest`)**: Validates rail-hub and seaport LCL slot batches, enforces causal sailing cutoff epochs, flags blank sailings and placeholder padding, and deduplicates slot records.
- **Blank-TEU Masking & Feature Scaling (`blank_teu_mask`)**: Standardizes tariff and transit-day features with shifted-origin high-precision centering, zero-variance/empty-bucket guards, and bounded congestion weighting.
- **Cross-Corridor Shard Reduction (`corridor_shard_sum`)**: Accumulates and folds multi-port feature shards deterministically across single-item, micro-batch, full-batch, shuffled, and multi-shard execution topologies.
- **Cold-Start Prior Smoothing (`coldstart_prior_step`)**: Applies empirical shrinkage toward global corridor anchors with norm-clipped updates, weight decay, and generation-isolated accumulators.
- **Congestion Drift Gate (`booking_drift_gate`)**: Guards against future-epoch leakage, version drift, and extreme port-congestion spikes without erasing valid sparse corridors.
- **SQLite WAL Prior Ledger (`freight_wal_store`)**: Persists corridor priors, versioned snapshots, and official rank boards with `BEGIN IMMEDIATE` optimistic locking, idempotent shard commits, late-shard retraction, version rollback, and thread-safe writer serialization.
- **Certified Rank Publishing (`rank_publish_gate`)**: Certifies the flip-proof official rank prefix while port reports are missing (displacement bounds from gradient clipping and shrinkage limits), publishes boards idempotently per order batch, and supersedes cross-version boards on ledger rollback.
- **Order Parity & Linear Bench Probe (`teu_order_replay`)**: Verifies strict numerical equivalence across batching and shuffling topologies, including a 10,000-record out-of-order shard replay that must match full-batch scores and ranks within 6 s and 32 MiB peak memory.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18377` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18377/healthz
docker compose down --remove-orphans -v
```
