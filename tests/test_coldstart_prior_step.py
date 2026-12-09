"""Unit tests for coldstart_prior_step shrinkage, clipping, and version isolation."""

from __future__ import annotations

import unittest

from railsea_lcl_rank.blank_teu_mask import BlankTeuFeatureScaler
from railsea_lcl_rank.coldstart_prior_step import (
    ColdStartPriorStepper,
    CorridorPriorState,
    PriorUpdateConfig,
)
from railsea_lcl_rank.corridor_shard_sum import MergedCorridorMetric
from railsea_lcl_rank.port_slot_ingest import (
    IngestWindowPolicy,
    PortSlotIngestor,
    RawLclSlot,
)


def _metric(cid: str, version: str = "v1", weight: float = 4.0, score: float = 0.85) -> MergedCorridorMetric:
    return MergedCorridorMetric(
        corridor_id=cid,
        prior_version=version,
        active_count=2,
        total_teu_weight=weight,
        weighted_mean_score=score,
        score_variance=0.01,
        mean_tariff=150.0,
        std_tariff=5.0,
        mean_transit_days=24.0,
        std_transit_days=1.0,
        mean_booked_ratio=0.4,
        mean_composite_signal=score,
        is_flat_route=False,
    )


class TestColdstartPriorStep(unittest.TestCase):
    """Tests for empirical shrinkage, gradient clipping, and stale buffer cleanup."""

    def test_coldstart_shrinkage_smooths_sparse_corridor_toward_anchor(self) -> None:
        cfg = PriorUpdateConfig(
            prior_version="v1",
            global_anchor_score=0.55,
            shrinkage_strength=12.0,
            learning_rate=1.0,
            max_grad_norm=1.0,
            weight_decay=0.0,
        )
        stepper = ColdStartPriorStepper(cfg)
        sparse = _metric("NEW-LINE", weight=1.0, score=0.95)
        dense = _metric("MATURE-LINE", weight=120.0, score=0.95)
        outcome = stepper.apply_metrics({"NEW-LINE": sparse, "MATURE-LINE": dense}, {}, step_epoch=100)
        self.assertLess(
            outcome.updated_states["NEW-LINE"].prior_score,
            outcome.updated_states["MATURE-LINE"].prior_score,
        )
        self.assertGreater(outcome.updated_states["NEW-LINE"].prior_score, 0.55)

    def test_gradient_norm_clipping_bounds_extreme_step(self) -> None:
        cfg = PriorUpdateConfig(
            prior_version="v1",
            global_anchor_score=0.50,
            shrinkage_strength=1.0,
            learning_rate=0.5,
            max_grad_norm=0.10,
            weight_decay=0.0,
        )
        stepper = ColdStartPriorStepper(cfg)
        extreme = _metric("SPIKE", weight=500.0, score=1.50)
        outcome = stepper.apply_metrics({"SPIKE": extreme}, {}, step_epoch=100)
        self.assertIn("SPIKE", outcome.clipped_corridors)
        self.assertAlmostEqual(outcome.updated_states["SPIKE"].prior_score, 0.55, places=9)

    def test_buffered_micro_batches_match_full_batch_observation(self) -> None:
        cfg = PriorUpdateConfig(prior_version="v1")
        s_micro = ColdStartPriorStepper(cfg)
        s_micro.buffer_corridor_observation(_metric("CQ-HAM", weight=2.0, score=0.70))
        s_micro.buffer_corridor_observation(_metric("CQ-HAM", weight=6.0, score=0.90))
        out_micro = s_micro.flush_buffered_step({}, step_epoch=100)

        s_full = ColdStartPriorStepper(cfg)
        out_full = s_full.apply_metrics({"CQ-HAM": _metric("CQ-HAM", weight=8.0, score=0.85)}, {}, step_epoch=100)
        self.assertAlmostEqual(
            out_micro.updated_states["CQ-HAM"].prior_score,
            out_full.updated_states["CQ-HAM"].prior_score,
            places=12,
        )

    def test_version_mismatch_rejected_and_stale_accumulators_purged(self) -> None:
        stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v2"))
        with self.assertRaises(ValueError):
            stepper.buffer_corridor_observation(_metric("CQ-HAM", version="v1"))

        stepper.buffer_corridor_observation(_metric("CQ-HAM", version="v2"))
        self.assertEqual(stepper.pending_versions, {"v2"})
        purged = stepper.reset_stale_accumulators("v1")
        self.assertEqual(purged, 1)
        self.assertEqual(stepper.pending_versions, set())

    def test_stale_prior_state_ignored_on_version_switch(self) -> None:
        stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v2", global_anchor_score=0.55))
        stale_v1 = {
            "CQ-HAM": CorridorPriorState("CQ-HAM", "v1", 3, 20.0, 0.99, 0.7, 0.4, 90)
        }
        out = stepper.apply_metrics({"CQ-HAM": _metric("CQ-HAM", version="v2", weight=4.0, score=0.55)}, stale_v1, 200)
        self.assertAlmostEqual(out.updated_states["CQ-HAM"].prior_score, 0.55, places=9)
        self.assertEqual(out.updated_states["CQ-HAM"].lock_rev, 1)

    def test_candidate_slot_scoring_puts_masked_slots_last_at_zero(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
        raw = [
            RawLclSlot("LOW", "CQ-HAM", "CQ", "NGB", 10, 30.0, 220.0, 1.0, 0.6, 0.0, 0.4),
            RawLclSlot("HIGH", "CQ-HAM", "CQ", "NGB", 11, 20.0, 130.0, 2.0, 0.2, 0.5, 0.8),
            RawLclSlot("BLANK", "CQ-HAM", "CQ", "NGB", 12, 15.0, 90.0, 5.0, 0.1, 2.0, 0.99, is_blank_sailing=True),
        ]
        ing = ingestor.ingest_batch(raw)
        scaled = BlankTeuFeatureScaler().scale_slots(ing.all_slots)
        stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v1"))
        ranked = stepper.score_candidate_slots(scaled.features, {})
        self.assertEqual(ranked[0].slot_id, "HIGH")
        self.assertEqual(ranked[-1].slot_id, "BLANK")
        self.assertFalse(ranked[-1].is_active)
        self.assertEqual(ranked[-1].final_rank_score, 0.0)
