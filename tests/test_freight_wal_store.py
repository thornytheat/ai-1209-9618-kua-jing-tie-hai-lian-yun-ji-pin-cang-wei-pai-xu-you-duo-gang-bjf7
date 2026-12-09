"""Unit tests for freight_wal_store WAL transactions, optimistic locks, and rollbacks."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from railsea_lcl_rank.coldstart_prior_step import ColdStartPriorStepper, PriorUpdateConfig
from railsea_lcl_rank.corridor_shard_sum import CorridorShardReducer
from railsea_lcl_rank.freight_wal_store import (
    FreightWalStore,
    OptimisticLockError,
    PriorVersionRecord,
    VersionMismatchError,
)
from railsea_lcl_rank.port_slot_ingest import (
    IngestWindowPolicy,
    PortSlotIngestor,
    RawLclSlot,
)


def _reduce_shard(shard_id: str, port: str, version: str, score: float, slot_prefix: str):
    ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version=version))
    slots = [
        RawLclSlot(f"{slot_prefix}-1", "CQ-HAM", "CHONGQING", port, 100, 22.0, 150.0, 2.0, 0.3, 0.0, score, prior_version=version),
        RawLclSlot(f"{slot_prefix}-2", "XA-RTM", "XIAN", port, 101, 25.0, 175.0, 3.0, 0.4, 0.2, score - 0.1, prior_version=version),
    ]
    ing = ingestor.ingest_batch(slots)
    reducer = CorridorShardReducer()
    return reducer.reduce_validated_slots(ing.accepted_slots, shard_id, port, version, 120)


class TestFreightWalStore(unittest.TestCase):
    """Tests for SQLite WAL durability, optimistic locks, idempotency, retraction, and rollback."""

    def test_file_backed_wal_mode_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "ledger.sqlite")
            store = FreightWalStore(db_path=db_path)
            try:
                self.assertEqual(store.journal_mode, "wal")
                self.assertEqual(store.get_active_version().prior_version, "v1")
            finally:
                store.close()

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        store = FreightWalStore(":memory:")
        try:
            reducer = CorridorShardReducer()
            stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v1"))
            sh1 = _reduce_shard("sh-1", "NGB", "v1", 0.80, "A")
            out1 = stepper.apply_metrics(reducer.materialize_metrics(sh1), {}, 120)

            r1 = store.commit_shard("idem-1", sh1, out1.updated_states, {"CQ-HAM": 1.0, "XA-RTM": 1.0}, 0)
            self.assertFalse(r1.idempotent_replay)
            self.assertEqual(r1.new_lock_rev, 1)

            replay = store.commit_shard("idem-1", sh1, out1.updated_states, {"CQ-HAM": 1.0, "XA-RTM": 1.0}, 0)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.new_lock_rev, 1)

            sh2 = _reduce_shard("sh-2", "QDG", "v1", 0.75, "B")
            with self.assertRaises(OptimisticLockError):
                store.commit_shard("idem-2", sh2, out1.updated_states, {}, expected_lock_rev=0)
        finally:
            store.close()

    def test_late_shard_retraction_and_wal_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "wal_retract.sqlite")
            store = FreightWalStore(db_path=db_path)
            reducer = CorridorShardReducer()
            stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v1"))

            sh_a = _reduce_shard("sh-a", "NGB", "v1", 0.85, "A")
            out_a = stepper.apply_metrics(reducer.materialize_metrics(sh_a), {}, 120)
            ra = store.commit_shard("k-a", sh_a, out_a.updated_states, {"CQ-HAM": 1.0, "XA-RTM": 1.0}, 0)
            priors_a = store.load_corridor_priors("v1")

            sh_b = _reduce_shard("sh-b", "QDG", "v1", 0.40, "B")
            out_b = stepper.apply_metrics(reducer.materialize_metrics(sh_b), priors_a, 121)
            rb = store.commit_shard("k-b", sh_b, out_b.updated_states, {"CQ-HAM": 1.0, "XA-RTM": 1.0}, ra.new_lock_rev)
            self.assertNotAlmostEqual(
                store.load_corridor_priors("v1")["CQ-HAM"].prior_score,
                priors_a["CQ-HAM"].prior_score,
            )

            ret = store.retract_committed_shard("sh-b", expected_lock_rev=rb.new_lock_rev)
            self.assertTrue(ret.retracted)
            store.close()

            reopened = FreightWalStore(db_path=db_path)
            try:
                recovered = reopened.load_corridor_priors("v1")
                for cid in priors_a:
                    self.assertTrue(
                        math.isclose(recovered[cid].prior_score, priors_a[cid].prior_score, abs_tol=1e-12)
                    )
            finally:
                reopened.close()

    def test_rollback_isolates_stale_accumulators(self) -> None:
        store = FreightWalStore(":memory:")
        try:
            reducer = CorridorShardReducer()
            stepper_v1 = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v1"))
            sh1 = _reduce_shard("sh-v1", "NGB", "v1", 0.82, "A")
            out1 = stepper_v1.apply_metrics(reducer.materialize_metrics(sh1), {}, 100)
            r1 = store.commit_shard("kv1", sh1, out1.updated_states, {}, 0)
            priors_v1 = store.load_corridor_priors("v1")

            rev_pub = store.publish_prior_version(
                PriorVersionRecord("v2", 0.60, 10.0, 0.20, 0.50, 0.02, True, 200),
                expected_lock_rev=r1.new_lock_rev,
            )
            stepper_v2 = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v2", global_anchor_score=0.60))
            sh2 = _reduce_shard("sh-v2", "QDG", "v2", 0.95, "B")
            out2 = stepper_v2.apply_metrics(reducer.materialize_metrics(sh2), {}, 201)
            r2 = store.commit_shard("kv2", sh2, out2.updated_states, {}, rev_pub)
            self.assertIsNotNone(store.load_version_accumulator("v2"))

            rb = store.rollback_to_version("v1", expected_lock_rev=r2.new_lock_rev)
            self.assertEqual(rb.target_version, "v1")
            self.assertGreaterEqual(rb.invalidated_journals, 1)
            self.assertIsNone(store.load_version_accumulator("v2"))
            self.assertEqual(store.load_corridor_priors("v1")["CQ-HAM"].prior_score, priors_v1["CQ-HAM"].prior_score)
        finally:
            store.close()

    def test_version_mismatch_commit_rejected(self) -> None:
        store = FreightWalStore(":memory:")
        try:
            sh_v2 = _reduce_shard("sh-v2", "NGB", "v2", 0.80, "A")
            with self.assertRaises(VersionMismatchError):
                store.commit_shard("k-bad-ver", sh_v2, {}, {}, expected_lock_rev=0)
        finally:
            store.close()

    def test_unknown_rollback_target_raises(self) -> None:
        store = FreightWalStore(":memory:")
        try:
            with self.assertRaises(VersionMismatchError):
                store.rollback_to_version("v99", expected_lock_rev=0)
        finally:
            store.close()
