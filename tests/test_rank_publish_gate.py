"""Unit tests for rank_publish_gate adjudication, board idempotency, and rollback fencing."""

from __future__ import annotations

import math
import random
import threading
import unittest

from railsea_lcl_rank.coldstart_prior_step import (
    CorridorPriorState,
    PriorUpdateConfig,
    RankedSlotScore,
)
from railsea_lcl_rank.coordinator import RailSeaRankingCoordinator
from railsea_lcl_rank.freight_wal_store import (
    FreightWalStore,
    OptimisticLockError,
    PriorVersionRecord,
)
from railsea_lcl_rank.port_slot_ingest import RawLclSlot
from railsea_lcl_rank.rank_publish_gate import (
    RankPublishAdjudicator,
    RankPublishPolicy,
)


def _ranked(slot_id: str, score: float, corridor: str = "CQ-HAM") -> RankedSlotScore:
    return RankedSlotScore(
        slot_id=slot_id,
        corridor_id=corridor,
        seaport_code="NGB",
        prior_version="v1",
        corridor_prior=0.55,
        slot_adjustment=0.0,
        final_rank_score=score,
        is_active=True,
    )


def _slot(slot_id: str, version: str = "v1", port: str = "NGB", score: float = 0.8) -> RawLclSlot:
    return RawLclSlot(
        slot_id=slot_id,
        corridor_id="CQ-HAM",
        rail_hub="CHONGQING",
        seaport_code=port,
        sailing_epoch=110,
        transit_days=23.0,
        tariff_usd_per_cbm=160.0,
        teu_capacity=2.0,
        booked_ratio=0.4,
        congestion_logit=0.5,
        base_rank_score=score,
        prior_version=version,
    )


class TestMovementBoundMath(unittest.TestCase):
    """Closed-form displacement bounds derived from clipping and shrinkage limits."""

    def test_cold_start_bound_matches_closed_form(self) -> None:
        adj = RankPublishAdjudicator(
            PriorUpdateConfig(prior_version="v1"), RankPublishPolicy(max_shard_teu_weight=500.0)
        )
        delta = adj.corridor_movement_bound(None, missing_shard_count=1)
        expected = (500.0 / 512.0) * 0.15 * 0.50
        self.assertTrue(math.isclose(delta, expected, rel_tol=1e-12))

    def test_existing_prior_bound_includes_blend_drift(self) -> None:
        adj = RankPublishAdjudicator(
            PriorUpdateConfig(prior_version="v1"), RankPublishPolicy(max_shard_teu_weight=500.0)
        )
        state = CorridorPriorState("CQ-HAM", "v1", 3, 100.0, 0.9, 100.0 / 112.0, 0.5, 100)
        delta = adj.corridor_movement_bound(state, missing_shard_count=2)
        blend_max = 1100.0 / 1112.0
        expected = blend_max * 2 * 0.075 + (blend_max - 100.0 / 112.0) * abs(0.9 - 0.55)
        self.assertTrue(math.isclose(delta, expected, rel_tol=1e-12))

    def test_zero_missing_reports_zero_bound(self) -> None:
        adj = RankPublishAdjudicator(PriorUpdateConfig(prior_version="v1"))
        self.assertEqual(adj.corridor_movement_bound(None, 0), 0.0)

    def test_stale_version_state_treated_as_cold_start(self) -> None:
        adj = RankPublishAdjudicator(PriorUpdateConfig(prior_version="v1"))
        stale = CorridorPriorState("CQ-HAM", "v0", 9, 100.0, 0.9, 0.9, 0.5, 100)
        self.assertEqual(
            adj.corridor_movement_bound(stale, 1),
            adj.corridor_movement_bound(None, 1),
        )


class TestCertifiedPrefixAdjudication(unittest.TestCase):
    """Certified official prefix must be flip-proof under bounded score movement."""

    def test_unstable_boundary_truncates_official_prefix(self) -> None:
        adj = RankPublishAdjudicator(
            PriorUpdateConfig(prior_version="v1"), RankPublishPolicy(max_shard_teu_weight=500.0)
        )
        ranked = [_ranked("A", 1.0), _ranked("B", 0.5), _ranked("C", 0.499), _ranked("D", 0.1)]
        entries, certified = adj.adjudicate(ranked, priors={}, missing_shard_count=1)
        # delta ~= 0.0732; gap A-B = 0.5 > 2*delta, gap B-C = 0.001 < 2*delta.
        self.assertEqual(certified, 1)
        self.assertEqual([e.status for e in entries], ["official", "provisional", "provisional", "provisional"])
        self.assertEqual([e.rank for e in entries], [1, 2, 3, 4])

    def test_no_missing_reports_certifies_all(self) -> None:
        adj = RankPublishAdjudicator(PriorUpdateConfig(prior_version="v1"))
        ranked = [_ranked("A", 0.9), _ranked("B", 0.9), _ranked("C", 0.3)]
        entries, certified = adj.adjudicate(ranked, priors={}, missing_shard_count=0)
        self.assertEqual(certified, 3)
        self.assertTrue(all(e.status == "official" for e in entries))

    def test_first_boundary_unstable_certifies_nothing(self) -> None:
        adj = RankPublishAdjudicator(PriorUpdateConfig(prior_version="v1"))
        ranked = [_ranked("A", 0.55), _ranked("B", 0.54), _ranked("C", 0.1)]
        _, certified = adj.adjudicate(ranked, priors={}, missing_shard_count=3)
        self.assertEqual(certified, 0)

    def test_certified_prefix_survives_worst_case_perturbation(self) -> None:
        adj = RankPublishAdjudicator(
            PriorUpdateConfig(prior_version="v1"), RankPublishPolicy(max_shard_teu_weight=500.0)
        )
        rng = random.Random(11)
        for _ in range(25):
            scores = sorted((rng.uniform(-0.2, 1.2) for _ in range(40)), reverse=True)
            ranked = [_ranked(f"S{i:03d}", sc) for i, sc in enumerate(scores)]
            entries, certified = adj.adjudicate(ranked, priors={}, missing_shard_count=1)
            # Adversarially displace every score within its bound, then re-sort.
            perturbed = [
                (e.slot_id, e.final_rank_score + e.movement_bound * (1.0 if i % 2 else -1.0))
                for i, e in enumerate(entries)
            ]
            perturbed.sort(key=lambda item: (-item[1], item[0]))
            self.assertEqual(
                [sid for sid, _ in perturbed[:certified]],
                [e.slot_id for e in entries[:certified]],
            )


class TestOfficialBoardLedger(unittest.TestCase):
    """WAL-backed official boards: idempotent retries, basis fencing, rollback supersede."""

    def test_idempotent_replay_returns_first_stored_board(self) -> None:
        store = FreightWalStore(":memory:")
        try:
            r1 = store.publish_official_board("ORD-1:B1", "v1", 0, 1, 3, '{"digest":"a"}')
            r2 = store.publish_official_board("ORD-1:B1", "v1", 0, 99, 99, '{"digest":"b"}')
            self.assertFalse(r1.idempotent_replay)
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(r2.certified_count, 3)
            row = store.get_official_board("ORD-1:B1")
            self.assertIsNotNone(row)
            self.assertEqual(row["board_json"], '{"digest":"a"}')
            self.assertEqual(store.count_official_boards(), 1)
        finally:
            store.close()

    def test_stale_basis_lock_rev_rejected(self) -> None:
        store = FreightWalStore(":memory:")
        try:
            store.publish_official_board("ORD-1:B1", "v1", 0, 0, 1, "{}")
            # Advance the ledger so basis rev 0 becomes stale.
            store.publish_prior_version(
                PriorVersionRecord("v2", 0.6, 10.0, 0.2, 0.5, 0.02, True, 10),
                expected_lock_rev=0,
            )
            with self.assertRaises(OptimisticLockError):
                store.publish_official_board("ORD-2:B1", "v2", 0, 0, 1, "{}")
        finally:
            store.close()

    def test_concurrent_same_key_publish_inserts_once(self) -> None:
        store = FreightWalStore(":memory:")
        barrier = threading.Barrier(8)
        receipts: list[object] = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                receipts.append(store.publish_official_board("ORD-X:B9", "v1", 0, 1, 2, '{"digest":"z"}'))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        try:
            self.assertEqual(errors, [])
            self.assertEqual(len(receipts), 8)
            fresh = [r for r in receipts if not r.idempotent_replay]
            self.assertEqual(len(fresh), 1)
            self.assertEqual(store.count_official_boards(), 1)
        finally:
            store.close()

    def test_rollback_supersedes_cross_version_boards(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        try:
            slots_v1 = [_slot("A1"), _slot("A2", score=0.6)]
            b1 = coord.publish_rank_board(slots_v1, 200, "ORD-1", "B1", missing_shard_count=1)
            self.assertFalse(b1["idempotent_replay"])
            self.assertEqual(b1["basis_lock_rev"], 0)

            coord.publish_version("v2", global_anchor_score=0.60)
            slots_v2 = [_slot("B1", version="v2"), _slot("B2", version="v2", score=0.7)]
            b2 = coord.publish_rank_board(slots_v2, 200, "ORD-1", "B2", missing_shard_count=0)
            self.assertEqual(b2["prior_version"], "v2")

            res = coord.rollback_version("v1")
            self.assertEqual(res["superseded_boards"], 1)

            view1 = coord.get_rank_board("ORD-1:B1")
            view2 = coord.get_rank_board("ORD-1:B2")
            self.assertIsNotNone(view1)
            self.assertIsNotNone(view2)
            self.assertEqual(view1["status"], "ACTIVE")
            self.assertTrue(view1["is_current"])
            self.assertEqual(view2["status"], "SUPERSEDED")
            self.assertFalse(view2["is_current"])
        finally:
            coord.close()

    def test_concurrent_retries_do_not_create_new_board(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        slots = [_slot(f"C{i}", score=0.5 + 0.01 * i) for i in range(6)]
        barrier = threading.Barrier(6)
        results: list[dict[str, object]] = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                results.append(
                    coord.publish_rank_board(slots, 200, "ORD-9", "B7", missing_shard_count=2)
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        try:
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 6)
            self.assertEqual(sum(1 for r in results if not r["idempotent_replay"]), 1)
            digests = {r["board_digest"] for r in results}
            self.assertEqual(len(digests), 1)
            view = coord.get_rank_board("ORD-9:B7")
            self.assertIsNotNone(view)
            self.assertEqual(view["certified_count"], results[0]["certified_count"])
        finally:
            coord.close()

    def test_missing_count_negative_rejected(self) -> None:
        coord = RailSeaRankingCoordinator(":memory:")
        try:
            with self.assertRaises(ValueError):
                coord.publish_rank_board([_slot("Z1")], 200, "ORD-1", "B-neg", missing_shard_count=-1)
        finally:
            coord.close()


class TestConcurrentShardCommit(unittest.TestCase):
    """Concurrent same-key shard retries commit once and replay the rest."""

    def test_concurrent_same_idempotency_key_commits_once(self) -> None:
        from railsea_lcl_rank.coldstart_prior_step import ColdStartPriorStepper
        from railsea_lcl_rank.corridor_shard_sum import CorridorShardReducer
        from railsea_lcl_rank.port_slot_ingest import IngestWindowPolicy, PortSlotIngestor

        store = FreightWalStore(":memory:")
        try:
            ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
            ing = ingestor.ingest_batch([_slot("K1"), _slot("K2", score=0.7)])
            reducer = CorridorShardReducer()
            summary = reducer.reduce_validated_slots(ing.accepted_slots, "sh-k", "NGB", "v1", 120)
            stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v1"))
            outcome = stepper.apply_metrics(reducer.materialize_metrics(summary), {}, 120)

            barrier = threading.Barrier(5)
            receipts: list[object] = []
            errors: list[BaseException] = []

            def worker() -> None:
                try:
                    barrier.wait(timeout=5.0)
                    receipts.append(
                        store.commit_shard("same-key", summary, outcome.updated_states, {}, expected_lock_rev=0)
                    )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

            self.assertEqual(errors, [])
            self.assertEqual(len(receipts), 5)
            fresh = [r for r in receipts if not r.idempotent_replay]
            self.assertEqual(len(fresh), 1)
            self.assertTrue(all(r.new_lock_rev == 1 for r in receipts))
            self.assertEqual(store.get_lock_rev(), 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
