"""Unit tests for booking_drift_gate causal fence, congestion attenuation, and version isolation."""

from __future__ import annotations

import math
import unittest

from railsea_lcl_rank.booking_drift_gate import BookingDriftGate, DriftGatePolicy
from railsea_lcl_rank.coldstart_prior_step import CorridorPriorState
from railsea_lcl_rank.corridor_shard_sum import MergedCorridorMetric, PortShardSummary


def _summary(shard_id: str, version: str = "v1", cutoff: int = 100, active: int = 2) -> PortShardSummary:
    return PortShardSummary(
        shard_id=shard_id,
        seaport_code="NGB",
        prior_version=version,
        cutoff_epoch=cutoff,
        slot_count=active,
        active_count=active,
        corridor_states={},
        merged_shard_ids=(shard_id,),
        digest="d",
    )


def _metric(
    cid: str,
    version: str = "v1",
    weight: float = 4.0,
    score: float = 0.60,
    var: float = 0.01,
    booked: float = 0.45,
) -> MergedCorridorMetric:
    return MergedCorridorMetric(
        corridor_id=cid,
        prior_version=version,
        active_count=2,
        total_teu_weight=weight,
        weighted_mean_score=score,
        score_variance=var,
        mean_tariff=150.0,
        std_tariff=5.0,
        mean_transit_days=24.0,
        std_transit_days=1.0,
        mean_booked_ratio=booked,
        mean_composite_signal=score,
        is_flat_route=False,
    )


class TestBookingDriftGate(unittest.TestCase):
    """Tests for shard admission gating, anomaly attenuation, and rollback cleanup."""

    def test_future_shard_timestamp_gated(self) -> None:
        gate = BookingDriftGate(DriftGatePolicy(active_prior_version="v1", max_allowed_epoch=120))
        verdict = gate.evaluate_shard(_summary("sh-fut", cutoff=121), {"CQ-HAM": _metric("CQ-HAM")}, {})
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.action, "reject_future_epoch")

    def test_stale_calibration_version_fence(self) -> None:
        gate = BookingDriftGate(DriftGatePolicy(active_prior_version="v2", max_allowed_epoch=200))
        verdict = gate.evaluate_shard(_summary("sh-old", version="v1"), {"CQ-HAM": _metric("CQ-HAM", version="v1")}, {})
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.action, "reject_version_mismatch")

    def test_extreme_congestion_and_drift_attenuated_without_erasing_sparse(self) -> None:
        gate = BookingDriftGate(
            DriftGatePolicy(
                active_prior_version="v1",
                max_allowed_epoch=200,
                z_outlier_threshold=3.0,
                attenuation_factor=0.25,
                max_congestion_ratio=0.95,
            )
        )
        priors = {
            "CQ-HAM": CorridorPriorState("CQ-HAM", "v1", 2, 10.0, 0.55, 0.5, 0.1, 90),
            "NEW-LINE": CorridorPriorState("NEW-LINE", "v1", 1, 1.0, 0.55, 0.1, 0.0, 90),
        }
        metrics = {
            "CQ-HAM": _metric("CQ-HAM", score=2.50, var=0.01, booked=0.99),
            "NEW-LINE": _metric("NEW-LINE", weight=0.5, score=0.58, var=0.01, booked=0.30),
        }
        verdict = gate.evaluate_shard(_summary("sh-spike", cutoff=100), metrics, priors)
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.attenuation_by_corridor["CQ-HAM"], 0.25)
        self.assertEqual(verdict.attenuation_by_corridor["NEW-LINE"], 1.0)
        self.assertIn("CQ-HAM", verdict.attenuated_corridors)

    def test_extreme_drift_trust_weights_no_overflow_or_underflow(self) -> None:
        gate = BookingDriftGate(DriftGatePolicy(active_prior_version="v1", max_allowed_epoch=200))
        priors = {"CQ-HAM": CorridorPriorState("CQ-HAM", "v1", 1, 5.0, 0.50, 0.3, 0.0, 90)}
        metrics = {
            "CQ-HAM": _metric("CQ-HAM", score=1e6, var=1e-12),
            "XA-RTM": _metric("XA-RTM", score=0.55, var=0.02),
        }
        verdict = gate.evaluate_shard(_summary("sh-ext", cutoff=100), metrics, priors)
        self.assertTrue(verdict.accepted)
        total_trust = sum(r.trust_score for r in verdict.corridor_reports.values())
        self.assertAlmostEqual(total_trust, 1.0, places=12)
        for rep in verdict.corridor_reports.values():
            self.assertTrue(math.isfinite(rep.trust_score))

    def test_low_weight_corridor_quarantined(self) -> None:
        gate = BookingDriftGate(
            DriftGatePolicy(active_prior_version="v1", max_allowed_epoch=200, min_active_corridor_weight=0.1)
        )
        verdict = gate.evaluate_shard(
            _summary("sh-tiny", cutoff=100),
            {"TINY": _metric("TINY", weight=0.001)},
            {},
        )
        self.assertTrue(verdict.accepted)
        self.assertIn("TINY", verdict.quarantined_corridors)
        self.assertEqual(verdict.attenuation_by_corridor["TINY"], 0.0)

    def test_rollback_clears_stale_version_baselines(self) -> None:
        gate = BookingDriftGate(DriftGatePolicy(active_prior_version="v2", max_allowed_epoch=200))
        gate.evaluate_shard(_summary("sh-v2", version="v2", cutoff=110), {"CQ-HAM": _metric("CQ-HAM", version="v2")}, {})
        self.assertEqual(gate.tracked_baseline_versions, {"v2"})
        purged = gate.on_version_rollback("v1", max_allowed_epoch=200)
        self.assertEqual(purged, 1)
        self.assertEqual(gate.tracked_baseline_versions, set())
        self.assertEqual(gate.policy.active_prior_version, "v1")
