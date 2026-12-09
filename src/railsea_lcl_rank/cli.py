"""Command-line entrypoints for demo, linear bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from railsea_lcl_rank.port_slot_ingest.contracts import RawLclSlot
from railsea_lcl_rank.teu_order_replay.service import TeuOrderVerifier

from .coordinator import RailSeaRankingCoordinator
from .http_api import create_http_server


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Run an end-to-end cross-border rail-sea LCL batch commit and ranking demonstration."""
    coord = RailSeaRankingCoordinator(db_path=db_path)
    try:
        sample_slots = TeuOrderVerifier.build_sample_slots(num_items=16, seed=21)
        # Include a blank sailing slot to verify zero-contribution isolation.
        sample_slots.append(
            RawLclSlot(
                slot_id="BLANK-DEMO-1",
                corridor_id="CQ-HAM",
                rail_hub="CHONGQING",
                seaport_code="NGB",
                sailing_epoch=105,
                transit_days=40.0,
                tariff_usd_per_cbm=999.0,
                teu_capacity=10.0,
                booked_ratio=0.1,
                congestion_logit=5.0,
                base_rank_score=0.99,
                is_blank_sailing=True,
                prior_version="v1",
            )
        )
        commit_res = coord.commit_port_batch(
            slots=sample_slots,
            shard_id="demo-shard-01",
            seaport_code="MULTI",
            cutoff_epoch=200,
            idempotency_key="demo-idem-01",
        )
        ranked = coord.rank_candidates(sample_slots[:6], cutoff_epoch=200)
        snapshot = coord.status_snapshot()
        return {
            "command": "demo",
            "commit": commit_res,
            "top_ranked": [asdict(item) for item in ranked[:4]],
            "snapshot": snapshot,
        }
    finally:
        coord.close()


def run_bench(items: int, batch_size: int) -> dict[str, object]:
    """Run the linear throughput and tracemalloc peak-memory probe."""
    verifier = TeuOrderVerifier()
    metrics = verifier.run_linear_bench(num_items=items, batch_size=batch_size)
    return {"command": "bench", "metrics": asdict(metrics)}


def run_fault_replay() -> dict[str, object]:
    """Execute the adversarial numerical and transactional fault replay suite."""
    verifier = TeuOrderVerifier()
    report = verifier.run_fault_replay()
    return {"command": "fault-replay", "report": asdict(report)}


def run_large_scale_replay(items: int, seed: int, time_budget_s: float, mem_budget_mb: float) -> dict[str, object]:
    """Verify 10k-scale out-of-order shard replay parity within resource budgets."""
    verifier = TeuOrderVerifier()
    report = verifier.verify_large_scale_replay(
        num_items=items,
        seed=seed,
        time_budget_s=time_budget_s,
        mem_budget_mb=mem_budget_mb,
    )
    return {"command": "replay", "report": asdict(report)}


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="railsea-lcl-rank",
        description="Cross-border rail-sea LCL slot ranking and cold-start prior CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end LCL slot batch commit and ranking demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite database path")

    bench_p = sub.add_parser("bench", help="Benchmark linear throughput and peak memory")
    bench_p.add_argument("--items", type=int, default=800, help="Number of LCL slots to process")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Micro-batch size")

    sub.add_parser("fault-replay", help="Run parity, offset, causal, lock, and rollback checks")

    replay_p = sub.add_parser(
        "replay",
        help="Verify out-of-order 10k shard replay equals full-batch scores and ranks",
    )
    replay_p.add_argument("--items", type=int, default=10_000, help="Number of LCL slot records")
    replay_p.add_argument("--seed", type=int, default=2026, help="Deterministic data seed")
    replay_p.add_argument("--time-budget-s", type=float, default=6.0, help="Wall-clock budget seconds")
    replay_p.add_argument("--mem-budget-mb", type=float, default=32.0, help="Peak memory budget MiB")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=18377, help="Bind TCP port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("RAILSEA_DB_PATH", ":memory:"),
        help="SQLite WAL file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo(db_path=args.db), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench(items=args.items, batch_size=args.batch_size), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "fault-replay":
        res = run_fault_replay()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["report"]["all_passed"] else 1
    if args.subcommand == "replay":
        res = run_large_scale_replay(
            items=args.items,
            seed=args.seed,
            time_budget_s=args.time_budget_s,
            mem_budget_mb=args.mem_budget_mb,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["report"]["passed"] else 1
    if args.subcommand == "serve":
        coord = RailSeaRankingCoordinator(db_path=args.db)
        server = create_http_server(coord, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
