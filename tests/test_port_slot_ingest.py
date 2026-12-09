"""Unit tests for port_slot_ingest causal window, masking, and slicing."""

from __future__ import annotations

import math
import unittest

from railsea_lcl_rank.port_slot_ingest import (
    IngestWindowPolicy,
    PortSlotIngestor,
    RawLclSlot,
)


def _make_slot(
    slot_id: str,
    corridor_id: str = "CQ-HAM",
    seaport_code: str = "NGB",
    sailing_epoch: int = 100,
    transit_days: float = 24.0,
    tariff: float = 160.0,
    teu: float = 1.5,
    booked: float = 0.4,
    logit: float = 0.2,
    score: float = 0.7,
    is_blank: bool = False,
    is_padding: bool = False,
    prior_version: str = "v1",
) -> RawLclSlot:
    return RawLclSlot(
        slot_id=slot_id,
        corridor_id=corridor_id,
        rail_hub="CHONGQING",
        seaport_code=seaport_code,
        sailing_epoch=sailing_epoch,
        transit_days=transit_days,
        tariff_usd_per_cbm=tariff,
        teu_capacity=teu,
        booked_ratio=booked,
        congestion_logit=logit,
        base_rank_score=score,
        is_blank_sailing=is_blank,
        is_padding=is_padding,
        prior_version=prior_version,
    )


class TestPortSlotIngest(unittest.TestCase):
    """Tests for intermodal LCL slot validation and causal cutoff enforcement."""

    def test_valid_slots_sorted_and_digest_invariant(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=150, allowed_prior_version="v1"))
        slots_a = [_make_slot("S2", seaport_code="QDG"), _make_slot("S1", seaport_code="NGB")]
        slots_b = list(reversed(slots_a))
        res_a = ingestor.ingest_batch(slots_a)
        res_b = ingestor.ingest_batch(slots_b)
        self.assertEqual(len(res_a.accepted_slots), 2)
        self.assertEqual(res_a.accepted_slots[0].slot_id, "S1")
        self.assertEqual(res_a.batch_digest, res_b.batch_digest)

    def test_blank_sailing_and_padding_mask_isolation(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=150, allowed_prior_version="v1"))
        slots = [
            _make_slot("ACT-1"),
            _make_slot("BLANK-1", is_blank=True, teu=10.0, tariff=9999.0),
            _make_slot("PAD-1", is_padding=True, teu=5.0, score=0.99),
            _make_slot("ZERO-TEU", teu=0.0),
        ]
        res = ingestor.ingest_batch(slots)
        self.assertEqual([s.slot_id for s in res.accepted_slots], ["ACT-1"])
        self.assertEqual(len(res.masked_slots), 3)
        for masked in res.masked_slots:
            self.assertFalse(masked.is_active)
            self.assertEqual(masked.teu_capacity, 0.0)
            self.assertEqual(masked.tariff_usd_per_cbm, 0.0)
            self.assertEqual(masked.base_rank_score, 0.0)

    def test_sentinel_and_nonfinite_fields_masked(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=150, allowed_prior_version="v1"))
        slots = [
            _make_slot("GOOD-1"),
            _make_slot("SENT-1", tariff=-999.0),
            _make_slot("NAN-1", transit_days=math.nan),
            _make_slot("INF-1", booked=math.inf),
        ]
        res = ingestor.ingest_batch(slots)
        self.assertEqual([s.slot_id for s in res.accepted_slots], ["GOOD-1"])
        self.assertEqual(len(res.masked_slots), 3)
        self.assertTrue(all(m.mask_reason == "sentinel_or_nonfinite" for m in res.masked_slots))

    def test_future_window_leakage_fence(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=120, allowed_prior_version="v1"))
        slots = [
            _make_slot("ON-TIME", sailing_epoch=120),
            _make_slot("FUTURE-1", sailing_epoch=121),
            _make_slot("FUTURE-2", sailing_epoch=300),
        ]
        res = ingestor.ingest_batch(slots)
        self.assertEqual([s.slot_id for s in res.accepted_slots], ["ON-TIME"])
        self.assertEqual(set(res.future_rejected_ids), {"FUTURE-1", "FUTURE-2"})
        self.assertEqual(len(res.masked_slots), 0)

    def test_duplicate_slot_key_deduplicated(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=150, allowed_prior_version="v1"))
        seen: set[tuple[str, str, int, str]] = set()
        first = ingestor.ingest_batch([_make_slot("DUP-1"), _make_slot("DUP-1")], seen_keys=seen)
        second = ingestor.ingest_batch([_make_slot("DUP-1"), _make_slot("NEW-2")], seen_keys=seen)
        self.assertEqual([s.slot_id for s in first.accepted_slots], ["DUP-1"])
        self.assertEqual(first.duplicate_dropped_ids, ("DUP-1",))
        self.assertEqual([s.slot_id for s in second.accepted_slots], ["NEW-2"])
        self.assertEqual(second.duplicate_dropped_ids, ("DUP-1",))

    def test_prior_version_mismatch_quarantined_and_slicing(self) -> None:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=150, allowed_prior_version="v2"))
        slots = [
            _make_slot("V2-A", prior_version="v2"),
            _make_slot("V1-OLD", prior_version="v1"),
            _make_slot("V2-B", prior_version="v2"),
        ]
        res = ingestor.ingest_batch(slots)
        self.assertEqual([s.slot_id for s in res.accepted_slots], ["V2-A", "V2-B"])
        self.assertEqual(res.version_mismatch_ids, ("V1-OLD",))
        chunks = PortSlotIngestor.slice_micro_batches(res.accepted_slots, batch_size=1)
        self.assertEqual(len(chunks), 2)
        with self.assertRaises(ValueError):
            PortSlotIngestor.slice_micro_batches(res.accepted_slots, batch_size=0)
