"""Order-invariance verification, adversarial fault replay, and O(N) memory benchmark."""

from __future__ import annotations

from dataclasses import replace
import math
import random
import time
import tracemalloc
from typing import Sequence

from railsea_lcl_rank.blank_teu_mask.service import BlankTeuFeatureScaler
from railsea_lcl_rank.booking_drift_gate.contracts import DriftGatePolicy
from railsea_lcl_rank.booking_drift_gate.service import BookingDriftGate
from railsea_lcl_rank.coldstart_prior_step.contracts import CorridorPriorState, PriorUpdateConfig
from railsea_lcl_rank.coldstart_prior_step.service import ColdStartPriorStepper
from railsea_lcl_rank.corridor_shard_sum.contracts import MergedCorridorMetric
from railsea_lcl_rank.corridor_shard_sum.service import CorridorShardReducer
from railsea_lcl_rank.freight_wal_store.contracts import OptimisticLockError, PriorVersionRecord
from railsea_lcl_rank.freight_wal_store.service import FreightWalStore
from railsea_lcl_rank.port_slot_ingest.contracts import IngestWindowPolicy, RawLclSlot
from railsea_lcl_rank.port_slot_ingest.service import PortSlotIngestor

from .contracts import BenchMetrics, FaultReplayReport, LargeScaleReplayReport, ParityReport


class TeuOrderVerifier:
    """Executes multi-topology numerical parity checks and linear scaling benchmarks."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = tolerance

    @staticmethod
    def build_sample_slots(num_items: int = 36, seed: int = 7) -> list[RawLclSlot]:
        """Generate deterministic synthetic cross-border rail-sea LCL slots."""
        rng = random.Random(seed)
        corridors = (("CQ-HAM", "CHONGQING", "NGB"), ("XA-RTM", "XIAN", "QDG"), ("CD-DUI", "CHENGDU", "SHA"), ("ZZ-ANT", "ZHENGZHOU", "TSN"))
        slots: list[RawLclSlot] = []
        for idx in range(num_items):
            cid, hub, port = corridors[idx % len(corridors)]
            slots.append(
                RawLclSlot(
                    slot_id=f"SLOT-{idx:05d}", corridor_id=cid, rail_hub=hub, seaport_code=port,
                    sailing_epoch=100 + (idx % 12), transit_days=22.0 + rng.uniform(0.0, 9.5),
                    tariff_usd_per_cbm=145.0 + rng.uniform(0.0, 85.0), teu_capacity=0.25 + rng.uniform(0.1, 2.5),
                    booked_ratio=rng.uniform(0.15, 0.88), congestion_logit=rng.uniform(-3.0, 3.0),
                    base_rank_score=rng.uniform(0.35, 0.92), prior_version="v1",
                )
            )
        return slots

    def _run_partition_pipeline(
        self,
        batches: Sequence[Sequence[RawLclSlot]],
        cutoff_epoch: int,
        prior_version: str,
        tag: str,
    ) -> tuple[dict[str, MergedCorridorMetric], dict[str, float]]:
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=cutoff_epoch, allowed_prior_version=prior_version))
        reducer = CorridorShardReducer()
        stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version=prior_version))
        shard_summaries = []
        for idx, batch in enumerate(batches):
            ing = ingestor.ingest_batch(batch)
            if not ing.accepted_slots:
                continue
            shard_summaries.append(
                reducer.reduce_validated_slots(
                    ing.accepted_slots, f"{tag}-{idx}", ing.accepted_slots[0].seaport_code, prior_version, cutoff_epoch
                )
            )
        merged = reducer.merge_shards(shard_summaries, merged_shard_id=f"{tag}-merged")
        metrics = reducer.materialize_metrics(merged)
        outcome = stepper.apply_metrics(metrics, existing_priors={}, step_epoch=cutoff_epoch)
        return metrics, {cid: st.prior_score for cid, st in outcome.updated_states.items()}

    @staticmethod
    def _max_metric_diff(left: dict[str, MergedCorridorMetric], right: dict[str, MergedCorridorMetric]) -> float:
        if set(left) != set(right):
            return float("inf")
        max_diff = 0.0
        for cid in left:
            a, b = left[cid], right[cid]
            max_diff = max(
                max_diff,
                abs(a.total_teu_weight - b.total_teu_weight),
                abs(a.weighted_mean_score - b.weighted_mean_score),
                abs(a.score_variance - b.score_variance),
                abs(a.mean_tariff - b.mean_tariff),
                abs(a.std_tariff - b.std_tariff),
                abs(a.mean_transit_days - b.mean_transit_days),
                abs(a.std_transit_days - b.std_transit_days),
            )
        return max_diff

    @staticmethod
    def _max_prior_diff(left: dict[str, float], right: dict[str, float]) -> float:
        if set(left) != set(right):
            return float("inf")
        return max((abs(left[k] - right[k]) for k in left), default=0.0)

    def verify_order_and_padding_parity(
        self,
        slots: Sequence[RawLclSlot] | None = None,
        cutoff_epoch: int = 10_000,
        prior_version: str = "v1",
        seed: int = 42,
    ) -> ParityReport:
        """Verify strict equivalence across single, micro, full, shuffle, shard, and padded topologies."""
        base_slots = list(slots) if slots is not None else self.build_sample_slots(36, seed=seed)
        full_m, full_p = self._run_partition_pipeline([base_slots], cutoff_epoch, prior_version, "full")
        single_m, single_p = self._run_partition_pipeline([[s] for s in base_slots], cutoff_epoch, prior_version, "single")
        micro_m, micro_p = self._run_partition_pipeline(
            PortSlotIngestor.slice_micro_batches(base_slots, 3), cutoff_epoch, prior_version, "micro"
        )
        shuffled = list(base_slots)
        random.Random(seed + 11).shuffle(shuffled)
        shuf_m, shuf_p = self._run_partition_pipeline([shuffled], cutoff_epoch, prior_version, "shuf")

        by_port: dict[str, list[RawLclSlot]] = {}
        for s in shuffled:
            by_port.setdefault(s.seaport_code, []).append(s)
        shard_m, shard_p = self._run_partition_pipeline(
            [by_port[k] for k in sorted(by_port, reverse=True)], cutoff_epoch, prior_version, "port"
        )

        blank_injections = [
            RawLclSlot(
                f"PAD-{i}", "CQ-HAM", "CHONGQING", "NGB", 101,
                999.0 if i % 2 == 0 else -999.0, 99999.0, 50.0 if i == 0 else 0.0,
                0.5, 800.0, 0.99, is_blank_sailing=(i % 2 == 0), is_padding=(i % 2 == 1), prior_version=prior_version,
            )
            for i in range(6)
        ]
        padded_stream = list(shuffled) + blank_injections
        random.Random(seed + 29).shuffle(padded_stream)
        pad_m, pad_p = self._run_partition_pipeline([padded_stream], cutoff_epoch, prior_version, "pad")

        d_single = self._max_metric_diff(single_m, full_m)
        d_micro = self._max_metric_diff(micro_m, full_m)
        d_shuf = self._max_metric_diff(shuf_m, full_m)
        d_shard = self._max_metric_diff(shard_m, full_m)
        d_pad = self._max_metric_diff(pad_m, full_m)
        p_diff = max(
            self._max_prior_diff(single_p, full_p),
            self._max_prior_diff(micro_p, full_p),
            self._max_prior_diff(shuf_p, full_p),
            self._max_prior_diff(shard_p, full_p),
            self._max_prior_diff(pad_p, full_p),
        )
        max_all = max(d_single, d_micro, d_shuf, d_shard, d_pad, p_diff)
        return ParityReport(
            passed=max_all <= self._tolerance,
            item_count=len(base_slots),
            active_count=sum(m.active_count for m in full_m.values()),
            single_vs_full_diff=d_single,
            micro_vs_full_diff=d_micro,
            shuffle_vs_full_diff=d_shuf,
            shard_split_diff=d_shard,
            padded_vs_clean_diff=d_pad,
            max_prior_diff=p_diff,
            tolerance=self._tolerance,
            corridors_checked=len(full_m),
            details={"max_overall_diff": max_all},
        )

    def run_linear_bench(self, num_items: int = 800, batch_size: int = 32) -> BenchMetrics:
        """Measure O(N) streaming batch reduction throughput and tracemalloc peak memory."""
        slots = self.build_sample_slots(num_items=num_items, seed=99)
        batches = PortSlotIngestor.slice_micro_batches(slots, batch_size=batch_size)
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=10_000, allowed_prior_version="v1"))
        reducer = CorridorShardReducer()
        scaler = BlankTeuFeatureScaler()

        batch_latencies_ms: list[float] = []
        tracemalloc.start()
        t_start = time.perf_counter()
        running_summary = None
        for idx, batch in enumerate(batches):
            b0 = time.perf_counter()
            ing = ingestor.ingest_batch(batch)
            scaled = scaler.scale_slots(ing.all_slots)
            shard = reducer.reduce_validated_slots(
                ing.accepted_slots, f"bench-{idx}", "MULTI", "v1", 10_000,
                scaled_lookup={feat.slot_id: feat for feat in scaled.features},
            )
            running_summary = shard if running_summary is None else reducer.merge_shards([running_summary, shard], "bench-acc")
            batch_latencies_ms.append((time.perf_counter() - b0) * 1000.0)

        elapsed_ms = max(1e-6, (time.perf_counter() - t_start) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sorted_lat = sorted(batch_latencies_ms)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
        return BenchMetrics(
            items=num_items, batches=len(batches), batch_size=batch_size,
            elapsed_ms=round(elapsed_ms, 3), items_per_sec=round(num_items / (elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95_ms, 4), peak_memory_kb=round(peak_bytes / 1024.0, 2),
            memory_bytes_per_item=round(peak_bytes / max(1, num_items), 2),
        )

    def verify_large_scale_replay(
        self,
        num_items: int = 10_000,
        seed: int = 2026,
        cutoff_epoch: int = 10_000,
        prior_version: str = "v1",
        time_budget_s: float = 6.0,
        mem_budget_mb: float = 32.0,
    ) -> LargeScaleReplayReport:
        """Replay 10k out-of-order multi-port shards and require full-batch parity.

        After all shards arrive out of order, corridor priors, candidate scores,
        and the final rank order must equal the single full-batch result within
        tolerance, inside the wall-clock and peak-memory budgets.
        """
        slots = self.build_sample_slots(num_items=num_items, seed=seed)
        shuffled = list(slots)
        random.Random(seed + 101).shuffle(shuffled)

        by_port: dict[str, list[RawLclSlot]] = {}
        for slot in shuffled:
            by_port.setdefault(slot.seaport_code, []).append(slot)
        shard_batches: list[list[RawLclSlot]] = []
        for port in sorted(by_port):
            group = by_port[port]
            half = max(1, len(group) // 2)
            for part in (group[:half], group[half:]):
                if part:
                    shard_batches.append(part)
        random.Random(seed + 202).shuffle(shard_batches)

        def _pipeline(batches: Sequence[Sequence[RawLclSlot]], tag: str) -> dict[str, CorridorPriorState]:
            ingestor = PortSlotIngestor(
                IngestWindowPolicy(cutoff_epoch=cutoff_epoch, allowed_prior_version=prior_version)
            )
            reducer = CorridorShardReducer()
            stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version=prior_version))
            summaries = []
            for idx, batch in enumerate(batches):
                ing = ingestor.ingest_batch(batch)
                if not ing.accepted_slots:
                    continue
                summaries.append(
                    reducer.reduce_validated_slots(
                        ing.accepted_slots, f"{tag}-{idx}", batch[0].seaport_code, prior_version, cutoff_epoch
                    )
                )
            merged = reducer.merge_shards(summaries, f"{tag}-merged")
            metrics = reducer.materialize_metrics(merged)
            return stepper.apply_metrics(metrics, {}, cutoff_epoch).updated_states

        tracemalloc.start()
        t_start = time.perf_counter()

        full_states = _pipeline([slots], "lf-full")
        split_states = _pipeline(shard_batches, "lf-split")

        ingestor = PortSlotIngestor(
            IngestWindowPolicy(cutoff_epoch=cutoff_epoch, allowed_prior_version=prior_version)
        )
        scaler = BlankTeuFeatureScaler()
        scaled = scaler.scale_slots(ingestor.ingest_batch(slots).all_slots)
        scorer = ColdStartPriorStepper(PriorUpdateConfig(prior_version=prior_version))
        ranked_full = scorer.score_candidate_slots(scaled.features, full_states)
        ranked_split = scorer.score_candidate_slots(scaled.features, split_states)

        elapsed_s = time.perf_counter() - t_start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        corridor_ids = set(full_states) | set(split_states)
        max_prior_diff = max(
            (
                abs(full_states[c].prior_score - split_states[c].prior_score)
                for c in corridor_ids
                if c in full_states and c in split_states
            ),
            default=0.0,
        ) if corridor_ids else 0.0
        if len(full_states) != len(split_states):
            max_prior_diff = float("inf")
        max_score_diff = max(
            (abs(a.final_rank_score - b.final_rank_score) for a, b in zip(ranked_full, ranked_split)),
            default=0.0,
        )
        order_identical = [item.slot_id for item in ranked_full] == [item.slot_id for item in ranked_split]
        peak_mb = peak_bytes / (1024.0 * 1024.0)
        passed = (
            max_prior_diff <= self._tolerance
            and max_score_diff <= self._tolerance
            and order_identical
            and elapsed_s <= time_budget_s
            and peak_mb <= mem_budget_mb
        )
        return LargeScaleReplayReport(
            passed=passed,
            items=num_items,
            shards=len(shard_batches),
            max_prior_diff=max_prior_diff,
            max_score_diff=max_score_diff,
            rank_order_identical=order_identical,
            elapsed_s=round(elapsed_s, 4),
            peak_memory_mb=round(peak_mb, 3),
            time_budget_s=time_budget_s,
            mem_budget_mb=mem_budget_mb,
            tolerance=self._tolerance,
        )

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Execute adversarial fault scenarios covering offsets, logits, locks, and rollbacks."""
        parity = self.verify_order_and_padding_parity()
        scaler = BlankTeuFeatureScaler()
        ingestor = PortSlotIngestor(IngestWindowPolicy(cutoff_epoch=500, allowed_prior_version="v1"))

        offset_slots = [
            RawLclSlot(
                f"OFF-{i}", "CQ-HAM", "CHONGQING", "NGB", 100, 25.0,
                1_000_000_000.0 + float(i), 1.0, 0.4, 950.0 if i == 0 else -950.0, 0.6,
            )
            for i in range(3)
        ]
        scaled_off = scaler.scale_slots(ingestor.ingest_batch(offset_slots).all_slots)
        stats = scaled_off.corridor_stats["CQ-HAM"]
        offset_ok = math.isclose(stats.std_tariff, math.sqrt(2.0 / 3.0), rel_tol=1e-9, abs_tol=1e-9)
        attn_sum = sum(f.attention_weight for f in scaled_off.features)
        logit_ok = math.isclose(attn_sum, 1.0, rel_tol=1e-9) and all(math.isfinite(f.composite_signal) for f in scaled_off.features)

        fut = RawLclSlot("FUT-1", "CQ-HAM", "CHONGQING", "NGB", 999, 20.0, 120.0, 2.0, 0.3, 0.0, 0.9)
        ing_fut = ingestor.ingest_batch([fut])
        causal_ok = ing_fut.future_rejected_ids == ("FUT-1",) and len(ing_fut.accepted_slots) == 0

        store = FreightWalStore(db_path=db_path)
        reducer = CorridorShardReducer()
        stepper = ColdStartPriorStepper(PriorUpdateConfig(prior_version="v1"))
        gate = BookingDriftGate(DriftGatePolicy(active_prior_version="v1", max_allowed_epoch=500))
        try:
            s_a = self.build_sample_slots(6, seed=3)
            s_b = [replace(s, slot_id=f"B-{s.slot_id}") for s in self.build_sample_slots(6, seed=4)]
            sum_a = reducer.reduce_validated_slots(ingestor.ingest_batch(s_a).accepted_slots, "sh-a", "NGB", "v1", 200)
            sum_b = reducer.reduce_validated_slots(ingestor.ingest_batch(s_b).accepted_slots, "sh-b", "QDG", "v1", 201)

            m_a = reducer.materialize_metrics(sum_a)
            v_a = gate.evaluate_shard(sum_a, m_a, {})
            out_a = stepper.apply_metrics(m_a, {}, 200, v_a.attenuation_by_corridor)
            r1 = store.commit_shard("key-a", sum_a, out_a.updated_states, v_a.attenuation_by_corridor, 0)
            r1_dup = store.commit_shard("key-a", sum_a, out_a.updated_states, v_a.attenuation_by_corridor, 0)
            idem_ok = (not r1.idempotent_replay) and r1_dup.idempotent_replay and r1_dup.new_lock_rev == r1.new_lock_rev

            lock_ok = False
            try:
                store.commit_shard("key-bad", sum_b, out_a.updated_states, {}, expected_lock_rev=0)
            except OptimisticLockError:
                lock_ok = True

            priors_a = store.load_corridor_priors("v1")
            m_b = reducer.materialize_metrics(sum_b)
            v_b = gate.evaluate_shard(sum_b, m_b, priors_a)
            out_b = stepper.apply_metrics(m_b, priors_a, 201, v_b.attenuation_by_corridor)
            r2 = store.commit_shard("key-b", sum_b, out_b.updated_states, v_b.attenuation_by_corridor, r1.new_lock_rev)
            ret = store.retract_committed_shard("sh-b", expected_lock_rev=r2.new_lock_rev)
            priors_ret = store.load_corridor_priors("v1")
            retract_ok = all(math.isclose(priors_ret[c].prior_score, priors_a[c].prior_score, abs_tol=1e-12) for c in priors_a)

            rev_v2 = store.publish_prior_version(PriorVersionRecord("v2", 0.60, 10.0, 0.20, 0.50, 0.02, True, 300), ret.new_lock_rev)
            stepper_v2 = stepper.with_config(PriorUpdateConfig(prior_version="v2"))
            gate.update_policy(DriftGatePolicy(active_prior_version="v2", max_allowed_epoch=500))
            first_m_v2 = replace(next(iter(m_a.values())), prior_version="v2")
            stepper_v2.buffer_corridor_observation(first_m_v2)
            store.rollback_to_version("v1", expected_lock_rev=rev_v2)
            cleared_acc = stepper_v2.reset_stale_accumulators("v1")
            cleared_gate = gate.on_version_rollback("v1", max_allowed_epoch=500)
            rollback_ok = (
                store.get_active_version().prior_version == "v1"
                and cleared_acc >= 1
                and "v2" not in stepper_v2.pending_versions
                and "v2" not in gate.tracked_baseline_versions
                and cleared_gate >= 0
            )
        finally:
            store.close()

        all_ok = all((parity.passed, offset_ok, logit_ok, causal_ok, rollback_ok, retract_ok, idem_ok, lock_ok))
        return FaultReplayReport(
            parity_passed=parity.passed, offset_stability_passed=offset_ok, extreme_logit_passed=logit_ok,
            causal_fence_passed=causal_ok, rollback_isolation_passed=rollback_ok, retraction_passed=retract_ok,
            idempotency_passed=idem_ok, optimistic_lock_passed=lock_ok, all_passed=all_ok,
            diagnostics={"parity_max_diff": parity.details.get("max_overall_diff", 0.0), "offset_std": stats.std_tariff, "logit_attn_sum": attn_sum},
        )
