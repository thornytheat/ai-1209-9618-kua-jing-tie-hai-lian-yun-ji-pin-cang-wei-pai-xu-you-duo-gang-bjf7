"""Unit tests for coordinator, HTTP API router, ephemeral server smoke, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from railsea_lcl_rank.cli import main as cli_main
from railsea_lcl_rank.coordinator import RailSeaRankingCoordinator
from railsea_lcl_rank.http_api import RailSeaApiRouter, create_http_server


def _slot_dict(slot_id: str, corridor_id: str = "CQ-HAM", is_blank: bool = False) -> dict[str, object]:
    return {
        "slot_id": slot_id,
        "corridor_id": corridor_id,
        "rail_hub": "CHONGQING",
        "seaport_code": "NGB",
        "sailing_epoch": 110,
        "transit_days": 23.0,
        "tariff_usd_per_cbm": 160.0,
        "teu_capacity": 2.0,
        "booked_ratio": 0.4,
        "congestion_logit": 0.5,
        "base_rank_score": 0.80,
        "is_blank_sailing": is_blank,
        "is_padding": False,
        "prior_version": "v1",
    }


class TestCliAndHttpApi(unittest.TestCase):
    """Tests for coordinator cross-module propagation, HTTP endpoints, and CLI commands."""

    def test_healthz_routes_and_unknown_404(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        try:
            router = RailSeaApiRouter(coord)
            st, body = router.handle("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(body["status"], "ok")

            st_r, body_r = router.handle("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(body_r["routes"]), 5)

            st_404, body_404 = router.handle("GET", "/nonexistent")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            coord.close()

    def test_batch_commit_idempotency_conflict_and_rank(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        try:
            router = RailSeaApiRouter(coord)
            payload = {
                "shard_id": "http-sh-1",
                "seaport_code": "NGB",
                "cutoff_epoch": 200,
                "idempotency_key": "http-idem-1",
                "expected_lock_rev": 0,
                "slots": [_slot_dict("S1"), _slot_dict("S2-BLANK", is_blank=True)],
            }
            st1, b1 = router.handle("POST", "/api/v1/batches/commit", payload)
            self.assertEqual(st1, 200)
            self.assertTrue(b1["committed"])
            self.assertEqual(b1["ingest_metadata"]["masked_count"], 1)

            st_dup, b_dup = router.handle("POST", "/api/v1/batches/commit", payload)
            self.assertEqual(st_dup, 200)
            self.assertTrue(b_dup["idempotent_replay"])

            conflict_payload = dict(payload, shard_id="http-sh-2", idempotency_key="http-idem-2", expected_lock_rev=0)
            st_c, b_c = router.handle("POST", "/api/v1/batches/commit", conflict_payload)
            self.assertEqual(st_c, 409)
            self.assertEqual(b_c["error"], "optimistic_lock_conflict")

            st_rank, b_rank = router.handle(
                "POST",
                "/api/v1/rank",
                {"cutoff_epoch": 200, "slots": [_slot_dict("R1"), _slot_dict("R2", is_blank=True)]},
            )
            self.assertEqual(st_rank, 200)
            self.assertEqual(b_rank["ranked"][0]["slot_id"], "R1")
            self.assertFalse(b_rank["ranked"][-1]["is_active"])
        finally:
            coord.close()

    def test_rollback_and_retract_via_http_router(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        try:
            router = RailSeaApiRouter(coord)
            st1, b1 = router.handle(
                "POST",
                "/api/v1/batches/commit",
                {
                    "shard_id": "sh-1",
                    "seaport_code": "NGB",
                    "cutoff_epoch": 200,
                    "idempotency_key": "k1",
                    "expected_lock_rev": 0,
                    "slots": [_slot_dict("S1")],
                },
            )
            self.assertEqual(st1, 200)
            rev_after_v1 = b1["new_lock_rev"]

            rev_v2 = coord.publish_version("v2", global_anchor_score=0.60, expected_lock_rev=rev_after_v1)
            st_rb, b_rb = router.handle(
                "POST",
                "/api/v1/priors/rollback",
                {"target_version": "v1", "expected_lock_rev": rev_v2},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(b_rb["target_version"], "v1")

            st_ret, b_ret = router.handle(
                "POST",
                "/api/v1/shards/retract",
                {"shard_id": "sh-1", "expected_lock_rev": b_rb["new_lock_rev"]},
            )
            self.assertEqual(st_ret, 200)
            self.assertTrue(b_ret["retracted"])
        finally:
            coord.close()

    def test_ephemeral_http_server_smoke(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        server = create_http_server(coord, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1.0)
            coord.close()

    def test_cli_demo_command_succeeds(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertTrue(payload["commit"]["committed"])

    def test_cli_bench_and_fault_replay_succeed(self) -> None:
        buf_b = io.StringIO()
        with contextlib.redirect_stdout(buf_b):
            rc_bench = cli_main(["bench", "--items", "90", "--batch-size", "18"])
        buf_f = io.StringIO()
        with contextlib.redirect_stdout(buf_f):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_bench, 0)
        self.assertEqual(rc_fault, 0)
        self.assertEqual(json.loads(buf_b.getvalue())["metrics"]["items"], 90)
        self.assertTrue(json.loads(buf_f.getvalue())["report"]["all_passed"])

    def test_cli_replay_command_succeeds(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["replay", "--items", "600", "--time-budget-s", "30", "--mem-budget-mb", "64"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "replay")
        self.assertTrue(payload["report"]["passed"])
        self.assertTrue(payload["report"]["rank_order_identical"])

    def test_board_publish_get_and_idempotent_replay_via_http(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        try:
            router = RailSeaApiRouter(coord)
            payload = {
                "order_id": "ORD-77",
                "batch_id": "B1",
                "cutoff_epoch": 200,
                "missing_shard_count": 1,
                "slots": [_slot_dict("P1"), _slot_dict("P2"), _slot_dict("P3")],
            }
            st1, b1 = router.handle("POST", "/api/v1/boards/publish", payload)
            self.assertEqual(st1, 200)
            self.assertFalse(b1["idempotent_replay"])
            self.assertEqual(b1["prior_version"], "v1")
            self.assertEqual(b1["total_ranked"], 3)
            self.assertIn(b1["certified_count"], range(0, 4))
            statuses = {entry["status"] for entry in b1["entries"]}
            self.assertTrue(statuses <= {"official", "provisional"})

            st_dup, b_dup = router.handle("POST", "/api/v1/boards/publish", payload)
            self.assertEqual(st_dup, 200)
            self.assertTrue(b_dup["idempotent_replay"])
            self.assertEqual(b_dup["board_digest"], b1["board_digest"])

            st_g, b_g = router.handle("GET", "/api/v1/boards?key=ORD-77:B1")
            self.assertEqual(st_g, 200)
            self.assertTrue(b_g["is_current"])
            self.assertEqual(b_g["status"], "ACTIVE")

            st_404, b_404 = router.handle("GET", "/api/v1/boards?key=ORD-none:B9")
            self.assertEqual(st_404, 404)
            self.assertEqual(b_404["error"], "board_not_found")

            st_422, _ = router.handle("POST", "/api/v1/boards/publish", {"batch_id": "B1"})
            self.assertEqual(st_422, 422)
        finally:
            coord.close()
