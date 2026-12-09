"""Unit tests for corridor_shard_sum deterministic reduction and retraction."""

from __future__ import annotations

import random
import unittest

from railsea_lcl_rank.corridor_shard_sum import CorridorShardReducer
from railsea_lcl_rank.port_slot_ingest import (
    IngestWindowPolicy,
    PortSlotIngestor,
    RawLclSlot,
)


def _sample_validated(seed: int = 12, count: int = 18):
    rng = random.Random(seed)
    ports = ("NGB", "QDG", "SHA")
    corridors = ("CQ-HAM", "XA-RTM")
    raw = [
        RawLclSlot(
            slot_id=f"SL-{i:03d}",
            corridor_id=corridors[i % 2],
            rail_hub="CHONGQING",
            seaport_code=ports[i % 3],
            sailing_epoch=100 + i,
            transit_days=20.0 + rng.uniform(0.0, 8.0),
            tariff_usd_per_cbm=140.0 + rng.uniform(0.0, 60.0),
            teu_capacity=0.5 + rng.uniform(0.2, 2.0),
            booked_ratio=rng.uniform(0.1, 0.9),
            congestion_logit=rng.uniform(-4.0, 4.0),
            base_rank_score=rng.uniform(0.4, 0.9),
        )
        for i in range(count)
    ]
    ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
    return ingestor.ingest_batch(raw).accepted_slots


class TestCorridorShardSum(unittest.TestCase):
    """Tests for order-independent shard folding, deduplication, and exact retraction."""

    def test_order_and_shard_partition_equivalence(self) -> None:
        validated = list(_sample_validated(seed=19, count=20))
        reducer = CorridorShardReducer()
        full = reducer.reduce_validated_slots(validated, "full", "MULTI", "v1", 500)
        full_metrics = reducer.materialize_metrics(full)

        shuffled = list(validated)
        random.Random(99).shuffle(shuffled)
        shards = [
            reducer.reduce_validated_slots([slot], f"s-{idx}", slot.seaport_code, "v1", 500)
            for idx, slot in enumerate(shuffled)
        ]
        merged = reducer.merge_shards(shards, merged_shard_id="single-folded")
        merged_metrics = reducer.materialize_metrics(merged)

        self.assertEqual(full.digest, merged.digest)
        for cid in full_metrics:
            self.assertAlmostEqual(
                full_metrics[cid].weighted_mean_score,
                merged_metrics[cid].weighted_mean_score,
                places=13,
            )
            self.assertAlmostEqual(
                full_metrics[cid].score_variance,
                merged_metrics[cid].score_variance,
                places=13,
            )

    def test_masked_slots_excluded_from_shard_reduction(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
        raw = [
            RawLclSlot("A1", "CQ-HAM", "CHONGQING", "NGB", 10, 22.0, 150.0, 2.0, 0.3, 0.0, 0.7),
            RawLclSlot("B1", "CQ-HAM", "CHONGQING", "NGB", 11, 90.0, 900.0, 9.0, 0.9, 9.0, 0.1, is_blank_sailing=True),
        ]
        ing = ingestor.ingest_batch(raw)
        reducer = CorridorShardReducer()
        summary = reducer.reduce_validated_slots(ing.all_slots, "sh-mask", "NGB", "v1", 500)
        self.assertEqual(summary.active_count, 1)
        metrics = reducer.materialize_metrics(summary)
        self.assertAlmostEqual(metrics["CQ-HAM"].weighted_mean_score, 0.7, places=12)

    def test_duplicate_shard_id_ignored_during_merge(self) -> None:
        validated = list(_sample_validated(seed=5, count=8))
        reducer = CorridorShardReducer()
        s1 = reducer.reduce_validated_slots(validated[:4], "sh-1", "NGB", "v1", 500)
        s2 = reducer.reduce_validated_slots(validated[4:], "sh-2", "QDG", "v1", 500)
        once = reducer.merge_shards([s1, s2], "m1")
        dup = reducer.merge_shards([s1, s2, s1], "m2")
        self.assertEqual(once.digest, dup.digest)
        self.assertEqual(once.active_count, dup.active_count)

    def test_exact_shard_retraction_restores_base_metrics(self) -> None:
        validated = list(_sample_validated(seed=7, count=12))
        reducer = CorridorShardReducer()
        sh_a = reducer.reduce_validated_slots(validated[:6], "sh-a", "NGB", "v1", 500)
        sh_b = reducer.reduce_validated_slots(validated[6:], "sh-b", "QDG", "v1", 500)
        merged = reducer.merge_shards([sh_a, sh_b], "merged-ab")
        retracted = reducer.retract_shard(merged, sh_b)

        m_a = reducer.materialize_metrics(sh_a)
        m_ret = reducer.materialize_metrics(retracted)
        self.assertEqual(set(m_a), set(m_ret))
        for cid in m_a:
            self.assertAlmostEqual(m_a[cid].weighted_mean_score, m_ret[cid].weighted_mean_score, places=12)
            self.assertAlmostEqual(m_a[cid].mean_tariff, m_ret[cid].mean_tariff, places=12)

    def test_large_offset_variance_inside_reducer(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
        base = 1_000_000_000.0
        raw = [
            RawLclSlot("O1", "CQ-HAM", "CHONGQING", "NGB", 10, 22.0, base + 0.0, 1.0, 0.2, 0.0, 0.5),
            RawLclSlot("O2", "CQ-HAM", "CHONGQING", "NGB", 11, 22.0, base + 3.0, 1.0, 0.2, 0.0, 0.5),
        ]
        validated = ingestor.ingest_batch(raw).accepted_slots
        reducer = CorridorShardReducer()
        summary = reducer.reduce_validated_slots(validated, "sh-off", "NGB", "v1", 500)
        metrics = reducer.materialize_metrics(summary)
        self.assertAlmostEqual(metrics["CQ-HAM"].std_tariff, 1.5, places=9)

    def test_mixed_version_merge_rejected(self) -> None:
        ing_v1 = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
        ing_v2 = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v2"))
        s1 = ing_v1.ingest_batch([RawLclSlot("A", "CQ-HAM", "CQ", "NGB", 10, 20.0, 100.0, 1.0, 0.2, 0.0, 0.6, prior_version="v1")]).accepted_slots
        s2 = ing_v2.ingest_batch([RawLclSlot("B", "CQ-HAM", "CQ", "NGB", 11, 20.0, 100.0, 1.0, 0.2, 0.0, 0.6, prior_version="v2")]).accepted_slots
        reducer = CorridorShardReducer()
        sh1 = reducer.reduce_validated_slots(s1, "sh1", "NGB", "v1", 500)
        sh2 = reducer.reduce_validated_slots(s2, "sh2", "NGB", "v2", 500)
        with self.assertRaises(ValueError):
            reducer.merge_shards([sh1, sh2])
