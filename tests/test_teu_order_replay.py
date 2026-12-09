"""Unit tests for teu_order_replay parity verification and linear memory probe."""

from __future__ import annotations

import unittest

from railsea_lcl_rank.teu_order_replay import TeuOrderVerifier


class TestTeuOrderReplay(unittest.TestCase):
    """Tests for multi-topology equivalence, fault replay, and linear memory bounds."""

    def test_single_micro_full_shuffle_exact_parity(self) -> None:
        verifier = TeuOrderVerifier(tolerance=1e-12)
        report = verifier.verify_order_and_padding_parity(seed=42)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.single_vs_full_diff, 1e-12)
        self.assertLessEqual(report.micro_vs_full_diff, 1e-12)
        self.assertLessEqual(report.shuffle_vs_full_diff, 1e-12)
        self.assertLessEqual(report.shard_split_diff, 1e-12)
        self.assertLessEqual(report.max_prior_diff, 1e-12)

    def test_padded_vs_unpadded_zero_contribution(self) -> None:
        verifier = TeuOrderVerifier(tolerance=1e-12)
        slots = verifier.build_sample_slots(num_items=24, seed=17)
        report = verifier.verify_order_and_padding_parity(slots=slots, seed=17)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.padded_vs_clean_diff, 1e-12)

    def test_fault_replay_suite_passes_all_invariants(self) -> None:
        verifier = TeuOrderVerifier()
        report = verifier.run_fault_replay()
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.offset_stability_passed)
        self.assertTrue(report.extreme_logit_passed)
        self.assertTrue(report.causal_fence_passed)
        self.assertTrue(report.rollback_isolation_passed)
        self.assertTrue(report.retraction_passed)
        self.assertTrue(report.idempotency_passed)
        self.assertTrue(report.optimistic_lock_passed)

    def test_linear_memory_footprint_probe(self) -> None:
        verifier = TeuOrderVerifier()
        small = verifier.run_linear_bench(num_items=80, batch_size=16)
        larger = verifier.run_linear_bench(num_items=240, batch_size=16)
        self.assertGreater(small.items_per_sec, 0.0)
        self.assertGreater(larger.items_per_sec, 0.0)
        # Peak memory stays bounded rather than growing quadratically with item count.
        self.assertLess(larger.peak_memory_kb, 4096.0)

    def test_large_scale_out_of_order_replay_within_budget(self) -> None:
        verifier = TeuOrderVerifier(tolerance=1e-12)
        report = verifier.verify_large_scale_replay(
            num_items=10_000, time_budget_s=6.0, mem_budget_mb=32.0
        )
        self.assertTrue(report.rank_order_identical)
        self.assertLessEqual(report.max_prior_diff, 1e-12)
        self.assertLessEqual(report.max_score_diff, 1e-12)
        self.assertLessEqual(report.elapsed_s, 6.0)
        self.assertLessEqual(report.peak_memory_mb, 32.0)
        self.assertTrue(report.passed)

    def test_deterministic_sample_builder_reproducible(self) -> None:
        a = TeuOrderVerifier.build_sample_slots(num_items=12, seed=5)
        b = TeuOrderVerifier.build_sample_slots(num_items=12, seed=5)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)

    def test_different_seeds_preserve_order_parity(self) -> None:
        verifier = TeuOrderVerifier(tolerance=1e-12)
        for seed in (3, 19, 77):
            rep = verifier.verify_order_and_padding_parity(seed=seed)
            self.assertTrue(rep.passed)
