"""Unit tests for blank_teu_mask scaling, offset safety, and logit stability."""

from __future__ import annotations

import math
import unittest

from railsea_lcl_rank.blank_teu_mask import BlankTeuFeatureScaler, FeatureScaleConfig
from railsea_lcl_rank.port_slot_ingest import (
    IngestWindowPolicy,
    PortSlotIngestor,
    RawLclSlot,
)


def _ingest(slots: list[RawLclSlot]):
    ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))
    return ingestor.ingest_batch(slots).all_slots


class TestBlankTeuMask(unittest.TestCase):
    """Tests for blank-TEU isolation, offset variance stability, and bounded attention."""

    def test_large_offset_variance_stability(self) -> None:
        scaler = BlankTeuFeatureScaler()
        base = 1_000_000_000.0
        slots = [
            RawLclSlot("S1", "CQ-HAM", "CHONGQING", "NGB", 10, 22.0, base + 0.0, 1.0, 0.3, 0.0, 0.6),
            RawLclSlot("S2", "CQ-HAM", "CHONGQING", "NGB", 11, 24.0, base + 1.0, 1.0, 0.3, 0.0, 0.6),
            RawLclSlot("S3", "CQ-HAM", "CHONGQING", "NGB", 12, 26.0, base + 2.0, 1.0, 0.3, 0.0, 0.6),
        ]
        res = scaler.scale_slots(_ingest(slots))
        stats = res.corridor_stats["CQ-HAM"]
        self.assertAlmostEqual(stats.mean_tariff, base + 1.0, places=6)
        self.assertAlmostEqual(stats.std_tariff, math.sqrt(2.0 / 3.0), places=9)
        self.assertFalse(stats.is_flat_route)

    def test_zero_variance_and_empty_bucket_guard(self) -> None:
        scaler = BlankTeuFeatureScaler()
        flat_slots = [
            RawLclSlot("F1", "FLAT-1", "XIAN", "QDG", 10, 20.0, 150.0, 2.0, 0.5, 1.0, 0.7),
            RawLclSlot("F2", "FLAT-1", "XIAN", "QDG", 11, 20.0, 150.0, 3.0, 0.5, 1.0, 0.7),
            RawLclSlot("E1", "EMPTY-1", "XIAN", "QDG", 10, 20.0, 150.0, 2.0, 0.5, 1.0, 0.7, is_blank_sailing=True),
        ]
        res = scaler.scale_slots(_ingest(flat_slots))
        self.assertTrue(res.corridor_stats["FLAT-1"].is_flat_route)
        self.assertFalse(res.corridor_stats["FLAT-1"].empty_bucket)
        self.assertTrue(res.corridor_stats["EMPTY-1"].empty_bucket)
        for feat in res.features:
            self.assertEqual(feat.z_tariff, 0.0)
            self.assertEqual(feat.z_transit, 0.0)
            self.assertTrue(math.isfinite(feat.composite_signal))

    def test_blank_and_padding_zero_contribution(self) -> None:
        scaler = BlankTeuFeatureScaler()
        clean = [
            RawLclSlot("A1", "XA-RTM", "XIAN", "QDG", 10, 20.0, 140.0, 2.0, 0.2, 0.5, 0.7),
            RawLclSlot("A2", "XA-RTM", "XIAN", "QDG", 11, 26.0, 180.0, 2.0, 0.4, 1.5, 0.8),
        ]
        with_blanks = clean + [
            RawLclSlot("B1", "XA-RTM", "XIAN", "QDG", 12, 99.0, 9999.0, 25.0, 0.9, 50.0, 0.1, is_blank_sailing=True),
            RawLclSlot("P1", "XA-RTM", "XIAN", "QDG", 13, 1.0, 1.0, 25.0, 0.1, -50.0, 0.99, is_padding=True),
        ]
        res_clean = scaler.scale_slots(_ingest(clean))
        res_padded = scaler.scale_slots(_ingest(with_blanks))

        self.assertEqual(res_clean.corridor_stats["XA-RTM"].mean_tariff, res_padded.corridor_stats["XA-RTM"].mean_tariff)
        self.assertEqual(res_clean.corridor_stats["XA-RTM"].std_tariff, res_padded.corridor_stats["XA-RTM"].std_tariff)
        active_clean = [f for f in res_clean.features if f.is_active]
        active_padded = [f for f in res_padded.features if f.is_active]
        for a, b in zip(active_clean, active_padded):
            self.assertAlmostEqual(a.composite_signal, b.composite_signal, places=12)
        for masked in [f for f in res_padded.features if not f.is_active]:
            self.assertEqual(masked.attention_weight, 0.0)
            self.assertEqual(masked.composite_signal, 0.0)

    def test_extreme_congestion_logit_overflow_and_underflow_protection(self) -> None:
        attn_pos = BlankTeuFeatureScaler.compute_bounded_attention([950.0, 950.0, -950.0], [True, True, True])
        self.assertAlmostEqual(sum(attn_pos), 1.0, places=12)
        self.assertAlmostEqual(attn_pos[0], 0.5, places=12)
        self.assertAlmostEqual(attn_pos[1], 0.5, places=12)

        attn_neg = BlankTeuFeatureScaler.compute_bounded_attention([-950.0, -951.0, 900.0], [True, True, False])
        self.assertAlmostEqual(sum(attn_neg), 1.0, places=12)
        self.assertEqual(attn_neg[2], 0.0)
        self.assertGreater(attn_neg[0], attn_neg[1])

    def test_all_masked_attention_returns_zeros(self) -> None:
        attn = BlankTeuFeatureScaler.compute_bounded_attention([10.0, -20.0], [False, False])
        self.assertEqual(attn, [0.0, 0.0])

    def test_weighted_moments_respect_teu_capacity(self) -> None:
        scaler = BlankTeuFeatureScaler(FeatureScaleConfig())
        slots = [
            RawLclSlot("H1", "CD-DUI", "CHENGDU", "SHA", 10, 20.0, 100.0, 3.0, 0.3, 0.0, 0.6),
            RawLclSlot("H2", "CD-DUI", "CHENGDU", "SHA", 11, 28.0, 200.0, 1.0, 0.3, 0.0, 0.6),
        ]
        res = scaler.scale_slots(_ingest(slots))
        stats = res.corridor_stats["CD-DUI"]
        self.assertAlmostEqual(stats.mean_tariff, 125.0, places=12)
        self.assertAlmostEqual(stats.mean_transit_days, 22.0, places=12)
