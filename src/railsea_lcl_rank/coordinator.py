"""Cross-module orchestrator synchronizing ingestion, scaling, gating, and WAL persistence."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Iterable, Sequence

from railsea_lcl_rank.blank_teu_mask.contracts import FeatureScaleConfig
from railsea_lcl_rank.blank_teu_mask.service import BlankTeuFeatureScaler
from railsea_lcl_rank.booking_drift_gate.contracts import DriftGatePolicy, ShardGateVerdict
from railsea_lcl_rank.booking_drift_gate.service import BookingDriftGate
from railsea_lcl_rank.coldstart_prior_step.contracts import (
    CorridorPriorState,
    PriorUpdateConfig,
    RankedSlotScore,
)
from railsea_lcl_rank.coldstart_prior_step.service import ColdStartPriorStepper
from railsea_lcl_rank.corridor_shard_sum.service import CorridorShardReducer
from railsea_lcl_rank.freight_wal_store.contracts import (
    CommitShardReceipt,
    PriorVersionRecord,
    RetractShardReceipt,
    RollbackReceipt,
)
from railsea_lcl_rank.freight_wal_store.service import FreightWalStore
from railsea_lcl_rank.port_slot_ingest.contracts import IngestWindowPolicy, RawLclSlot
from railsea_lcl_rank.port_slot_ingest.service import PortSlotIngestor
from railsea_lcl_rank.rank_publish_gate.contracts import (
    OfficialRankBoard,
    RankPublishPolicy,
)
from railsea_lcl_rank.rank_publish_gate.service import RankPublishAdjudicator


def _load_defaults(config_path: Path | None = None) -> dict[str, object]:
    target = config_path or Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8"))
    return {}


class RailSeaRankingCoordinator:
    """Coordinates end-to-end rail-sea LCL batch reduction, prior stepping, and rollback."""

    def __init__(
        self,
        db_path: str = ":memory:",
        max_allowed_epoch: int = 10_000,
        config_path: Path | None = None,
    ) -> None:
        cfg = _load_defaults(config_path)
        self._store = FreightWalStore(db_path=db_path)
        active = self._store.get_active_version()
        self._max_allowed_epoch = max_allowed_epoch

        self._scaler = BlankTeuFeatureScaler(
            FeatureScaleConfig(
                min_variance_floor=float(cfg.get("min_variance_floor", 1e-12)),
                tariff_weight=float(cfg.get("tariff_weight", 0.55)),
                transit_weight=float(cfg.get("transit_weight", 0.45)),
            )
        )
        self._reducer = CorridorShardReducer(
            min_variance_floor=float(cfg.get("min_variance_floor", 1e-12))
        )
        self._stepper = ColdStartPriorStepper(self._config_from_record(active))
        self._gate = BookingDriftGate(
            DriftGatePolicy(
                active_prior_version=active.prior_version,
                max_allowed_epoch=max_allowed_epoch,
                z_outlier_threshold=float(cfg.get("z_outlier_threshold", 4.5)),
                attenuation_factor=float(cfg.get("attenuation_factor", 0.25)),
            )
        )
        self._rank_policy = RankPublishPolicy(
            max_shard_teu_weight=float(cfg.get("max_shard_teu_weight", 500.0)),
            safety_margin=float(cfg.get("rank_safety_margin", 1.0)),
        )

    @staticmethod
    def _config_from_record(record: PriorVersionRecord) -> PriorUpdateConfig:
        return PriorUpdateConfig(
            prior_version=record.prior_version,
            global_anchor_score=record.global_anchor_score,
            shrinkage_strength=record.shrinkage_strength,
            learning_rate=record.learning_rate,
            max_grad_norm=record.max_grad_norm,
            weight_decay=record.weight_decay,
        )

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self._store.close()

    @property
    def active_prior_version(self) -> str:
        """Return currently active prior version tag."""
        return self._store.get_active_version().prior_version

    @property
    def lock_rev(self) -> int:
        """Return current WAL optimistic lock revision."""
        return self._store.get_lock_rev()

    def publish_version(
        self,
        prior_version: str,
        global_anchor_score: float = 0.55,
        shrinkage_strength: float = 12.0,
        learning_rate: float = 0.15,
        max_grad_norm: float = 0.50,
        weight_decay: float = 0.02,
        created_epoch: int = 0,
        expected_lock_rev: int | None = None,
    ) -> int:
        """Publish a new prior version and propagate it to stepper and drift gate."""
        rev = self._store.get_lock_rev() if expected_lock_rev is None else expected_lock_rev
        rec = PriorVersionRecord(
            prior_version=prior_version,
            global_anchor_score=global_anchor_score,
            shrinkage_strength=shrinkage_strength,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            weight_decay=weight_decay,
            is_active=True,
            created_epoch=created_epoch,
        )
        new_rev = self._store.publish_prior_version(rec, expected_lock_rev=rev)
        self._stepper = self._stepper.with_config(self._config_from_record(rec))
        self._gate.update_policy(
            DriftGatePolicy(
                active_prior_version=prior_version,
                max_allowed_epoch=self._max_allowed_epoch,
                z_outlier_threshold=self._gate.policy.z_outlier_threshold,
                attenuation_factor=self._gate.policy.attenuation_factor,
            )
        )
        return new_rev

    def commit_port_batch(
        self,
        slots: Sequence[RawLclSlot],
        shard_id: str,
        seaport_code: str,
        cutoff_epoch: int,
        idempotency_key: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        """Ingest, mask, reduce, gate, step, and atomically commit a port LCL batch."""
        active = self._store.get_active_version()
        rev = self._store.get_lock_rev() if expected_lock_rev is None else expected_lock_rev

        ingestor = PortSlotIngestor(
            IngestWindowPolicy(
                cutoff_epoch=cutoff_epoch,
                allowed_prior_version=active.prior_version,
            )
        )
        ing = ingestor.ingest_batch(slots)
        scaled = self._scaler.scale_slots(ing.all_slots)
        lookup = {f.slot_id: f for f in scaled.features}

        summary = self._reducer.reduce_validated_slots(
            ing.accepted_slots,
            shard_id=shard_id,
            seaport_code=seaport_code,
            prior_version=active.prior_version,
            cutoff_epoch=cutoff_epoch,
            scaled_lookup=lookup,
        )
        metrics = self._reducer.materialize_metrics(summary)
        existing_priors = self._store.load_corridor_priors(active.prior_version)
        verdict: ShardGateVerdict = self._gate.evaluate_shard(summary, metrics, existing_priors)

        if not verdict.accepted:
            return {
                "committed": False,
                "gate_action": verdict.action,
                "reasons": list(verdict.reasons),
                "prior_version": active.prior_version,
                "lock_rev": rev,
            }

        step_outcome = self._stepper.apply_metrics(
            metrics,
            existing_priors,
            step_epoch=cutoff_epoch,
            attenuation_by_corridor=verdict.attenuation_by_corridor,
        )
        receipt: CommitShardReceipt = self._store.commit_shard(
            idempotency_key=idempotency_key,
            summary=summary,
            updated_priors=step_outcome.updated_states,
            attenuation_by_corridor=verdict.attenuation_by_corridor,
            expected_lock_rev=rev,
        )
        return {
            "committed": receipt.committed,
            "idempotent_replay": receipt.idempotent_replay,
            "shard_id": receipt.shard_id,
            "prior_version": receipt.prior_version,
            "new_lock_rev": receipt.new_lock_rev,
            "corridors_updated": receipt.corridors_updated,
            "gate_action": verdict.action,
            "attenuated_corridors": list(verdict.attenuated_corridors),
            "ingest_metadata": dict(ing.metadata),
            "future_rejected_ids": list(ing.future_rejected_ids),
            "version_mismatch_ids": list(ing.version_mismatch_ids),
        }

    def retract_shard(self, shard_id: str, expected_lock_rev: int | None = None) -> RetractShardReceipt:
        """Retract a committed shard from WAL and recompute active corridor priors."""
        rev = self._store.get_lock_rev() if expected_lock_rev is None else expected_lock_rev
        return self._store.retract_committed_shard(shard_id=shard_id, expected_lock_rev=rev)

    def rollback_version(
        self,
        target_version: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, object]:
        """Roll back WAL version and isolate stale accumulators and drift baselines."""
        rev = self._store.get_lock_rev() if expected_lock_rev is None else expected_lock_rev
        receipt: RollbackReceipt = self._store.rollback_to_version(
            target_version=target_version,
            expected_lock_rev=rev,
        )
        active = self._store.get_active_version()
        self._stepper = self._stepper.with_config(self._config_from_record(active))
        purged_acc = self._stepper.reset_stale_accumulators(target_version)
        purged_gate = self._gate.on_version_rollback(target_version, self._max_allowed_epoch)
        return {
            "target_version": receipt.target_version,
            "previous_version": receipt.previous_version,
            "new_lock_rev": receipt.new_lock_rev,
            "invalidated_journals": receipt.invalidated_journals,
            "restored_corridors": receipt.restored_corridors,
            "superseded_boards": receipt.superseded_boards,
            "purged_accumulators": purged_acc,
            "purged_gate_baselines": purged_gate,
        }

    def rank_candidates(
        self,
        slots: Iterable[RawLclSlot],
        cutoff_epoch: int,
    ) -> list[RankedSlotScore]:
        """Filter, scale, and rank candidate LCL slots against persisted corridor priors."""
        active = self._store.get_active_version()
        ingestor = PortSlotIngestor(
            IngestWindowPolicy(
                cutoff_epoch=cutoff_epoch,
                allowed_prior_version=active.prior_version,
            )
        )
        ing = ingestor.ingest_batch(slots)
        scaled = self._scaler.scale_slots(ing.all_slots)
        priors = self._store.load_corridor_priors(active.prior_version)
        return self._stepper.score_candidate_slots(scaled.features, priors)

    def publish_rank_board(
        self,
        slots: Iterable[RawLclSlot],
        cutoff_epoch: int,
        order_id: str,
        batch_id: str,
        missing_shard_count: int,
    ) -> dict[str, object]:
        """Adjudicate and idempotently publish the certified official rank board.

        Ranks whose order cannot flip under any content of the still-missing
        port reports are marked ``official`` and may be booked before cutoff;
        the rest stay ``provisional``. The board is pinned to the exact ledger
        basis (prior_version, lock_rev) it was computed from — a concurrent
        commit in between raises OptimisticLockError so callers retry — and
        retries of the same order batch replay the stored board unchanged.
        """
        if missing_shard_count < 0:
            raise ValueError("missing_shard_count must be >= 0")
        board_key = f"{order_id}:{batch_id}"

        active = self._store.get_active_version()
        basis_rev = self._store.get_lock_rev()
        ingestor = PortSlotIngestor(
            IngestWindowPolicy(
                cutoff_epoch=cutoff_epoch,
                allowed_prior_version=active.prior_version,
            )
        )
        ing = ingestor.ingest_batch(slots)
        scaled = self._scaler.scale_slots(ing.all_slots)
        priors = self._store.load_corridor_priors(active.prior_version)
        ranked = self._stepper.score_candidate_slots(scaled.features, priors)

        adjudicator = RankPublishAdjudicator(self._stepper.config, self._rank_policy)
        entries, certified_len = adjudicator.adjudicate(ranked, priors, missing_shard_count)
        digest = RankPublishAdjudicator.compute_board_digest(
            board_key, active.prior_version, basis_rev, entries
        )
        board = OfficialRankBoard(
            board_key=board_key,
            prior_version=active.prior_version,
            basis_lock_rev=basis_rev,
            missing_shard_count=missing_shard_count,
            certified_count=certified_len,
            entries=tuple(entries),
            board_digest=digest,
        )
        board_json = json.dumps(asdict(board), sort_keys=True)
        receipt = self._store.publish_official_board(
            board_key=board_key,
            prior_version=active.prior_version,
            basis_lock_rev=basis_rev,
            missing_shard_count=missing_shard_count,
            certified_count=certified_len,
            board_json=board_json,
        )
        stored = self._store.get_official_board(board_key)
        payload = json.loads(stored["board_json"]) if stored is not None else json.loads(board_json)
        return {
            "board_key": board_key,
            "published": receipt.published,
            "idempotent_replay": receipt.idempotent_replay,
            "prior_version": receipt.prior_version,
            "basis_lock_rev": receipt.basis_lock_rev,
            "missing_shard_count": missing_shard_count,
            "certified_count": receipt.certified_count,
            "total_ranked": len(entries),
            "board_digest": payload.get("board_digest", digest),
            "status": receipt.status,
            "entries": payload.get("entries", []),
        }

    def get_rank_board(self, board_key: str) -> dict[str, object] | None:
        """Return a persisted official board plus whether its ledger basis is current."""
        stored = self._store.get_official_board(board_key)
        if stored is None:
            return None
        active = self._store.get_active_version()
        payload = json.loads(str(stored["board_json"]))
        is_current = stored["status"] == "ACTIVE" and stored["prior_version"] == active.prior_version
        return {
            "board_key": stored["board_key"],
            "prior_version": stored["prior_version"],
            "basis_lock_rev": stored["basis_lock_rev"],
            "missing_shard_count": stored["missing_shard_count"],
            "certified_count": stored["certified_count"],
            "status": stored["status"],
            "is_current": is_current,
            "active_prior_version": active.prior_version,
            "active_lock_rev": self._store.get_lock_rev(),
            "board_digest": payload.get("board_digest", ""),
            "entries": payload.get("entries", []),
        }

    def status_snapshot(self) -> dict[str, object]:
        """Return current WAL state, active version, and all corridor priors."""
        active = self._store.get_active_version()
        priors: dict[str, CorridorPriorState] = self._store.load_corridor_priors(active.prior_version)
        return {
            "active_prior_version": active.prior_version,
            "lock_rev": self._store.get_lock_rev(),
            "journal_mode": self._store.journal_mode,
            "corridors": {cid: asdict(state) for cid, state in sorted(priors.items())},
        }
