"""SQLite WAL ledger with BEGIN IMMEDIATE locking, idempotency, retraction, and rollback."""

from __future__ import annotations

from dataclasses import asdict
import json
import sqlite3
import threading
from typing import Mapping

from railsea_lcl_rank.coldstart_prior_step.contracts import CorridorPriorState, PriorUpdateConfig
from railsea_lcl_rank.coldstart_prior_step.service import ColdStartPriorStepper
from railsea_lcl_rank.corridor_shard_sum.contracts import CorridorAccumulator, PortShardSummary
from railsea_lcl_rank.corridor_shard_sum.service import CorridorShardReducer

from .contracts import (
    CommitShardReceipt,
    OptimisticLockError,
    PriorVersionRecord,
    PublishBoardReceipt,
    RetractShardReceipt,
    RollbackReceipt,
    VersionMismatchError,
)


def _serialize_summary(summary: PortShardSummary) -> str:
    return json.dumps(asdict(summary), sort_keys=True, separators=(",", ":"))


def _deserialize_summary(raw_json: str) -> PortShardSummary:
    data = json.loads(raw_json)
    corridor_states = {cid: CorridorAccumulator(**acc) for cid, acc in data.get("corridor_states", {}).items()}
    return PortShardSummary(
        shard_id=data["shard_id"],
        seaport_code=data["seaport_code"],
        prior_version=data["prior_version"],
        cutoff_epoch=int(data["cutoff_epoch"]),
        slot_count=int(data["slot_count"]),
        active_count=int(data["active_count"]),
        corridor_states=corridor_states,
        merged_shard_ids=tuple(data.get("merged_shard_ids", ())),
        digest=data.get("digest", ""),
    )


class FreightWalStore:
    """Durable SQLite WAL ledger for versioned corridor priors and shard commits."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # Serializes BEGIN IMMEDIATE writers sharing this connection (the HTTP
        # server is multi-threaded); SQLite-level busy_timeout handles file peers.
        self._tx_lock = threading.RLock()
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
            self._conn.execute(f"PRAGMA {pragma}")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                active_prior_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS prior_versions (
                prior_version TEXT PRIMARY KEY,
                global_anchor_score REAL NOT NULL,
                shrinkage_strength REAL NOT NULL,
                learning_rate REAL NOT NULL,
                max_grad_norm REAL NOT NULL,
                weight_decay REAL NOT NULL,
                is_active INTEGER NOT NULL,
                created_epoch INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS corridor_priors (
                corridor_id TEXT NOT NULL,
                prior_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                effective_samples REAL NOT NULL,
                prior_score REAL NOT NULL,
                shrinkage_weight REAL NOT NULL,
                cumulative_grad REAL NOT NULL,
                last_step_epoch INTEGER NOT NULL,
                PRIMARY KEY (corridor_id, prior_version)
            );
            CREATE TABLE IF NOT EXISTS commit_journal (
                idempotency_key TEXT PRIMARY KEY,
                shard_id TEXT NOT NULL,
                prior_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                cutoff_epoch INTEGER NOT NULL,
                status TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                attenuation_json TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS version_accumulators (
                prior_version TEXT PRIMARY KEY,
                summary_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS official_boards (
                board_key TEXT PRIMARY KEY,
                prior_version TEXT NOT NULL,
                basis_lock_rev INTEGER NOT NULL,
                missing_shard_count INTEGER NOT NULL,
                certified_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                board_json TEXT NOT NULL
            );
            """
        )
        if self._conn.execute("SELECT id FROM ledger_meta WHERE id = 1").fetchone() is None:
            self._conn.execute(
                "INSERT INTO prior_versions VALUES ('v1', 0.55, 12.0, 0.15, 0.50, 0.02, 1, 0)"
            )
            self._conn.execute("INSERT INTO ledger_meta VALUES (1, 'v1', 0)")

    def close(self) -> None:
        """Close underlying SQLite connection."""
        self._conn.close()

    @property
    def journal_mode(self) -> str:
        """Return active SQLite journal mode."""
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else ""

    def get_lock_rev(self) -> int:
        """Return current monotonic optimistic lock revision."""
        row = self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone()
        return int(row["lock_rev"]) if row else 0

    def get_active_version(self) -> PriorVersionRecord:
        """Return the currently active prior version specification."""
        row = self._conn.execute(
            "SELECT pv.* FROM prior_versions pv JOIN ledger_meta lm ON lm.active_prior_version = pv.prior_version WHERE lm.id = 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("ledger_meta missing active prior version")
        return PriorVersionRecord(
            prior_version=row["prior_version"],
            global_anchor_score=float(row["global_anchor_score"]),
            shrinkage_strength=float(row["shrinkage_strength"]),
            learning_rate=float(row["learning_rate"]),
            max_grad_norm=float(row["max_grad_norm"]),
            weight_decay=float(row["weight_decay"]),
            is_active=bool(row["is_active"]),
            created_epoch=int(row["created_epoch"]),
        )

    def _upsert_priors(self, states: Mapping[str, CorridorPriorState], lock_rev: int, active_ver: str) -> int:
        updated = 0
        for cid in sorted(states):
            st = states[cid]
            if st.prior_version != active_ver:
                continue
            self._conn.execute(
                """
                INSERT INTO corridor_priors VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(corridor_id, prior_version) DO UPDATE SET
                    lock_rev=excluded.lock_rev, effective_samples=excluded.effective_samples,
                    prior_score=excluded.prior_score, shrinkage_weight=excluded.shrinkage_weight,
                    cumulative_grad=excluded.cumulative_grad, last_step_epoch=excluded.last_step_epoch
                """,
                (
                    st.corridor_id, st.prior_version, lock_rev, st.effective_samples,
                    st.prior_score, st.shrinkage_weight, st.cumulative_grad, st.last_step_epoch,
                ),
            )
            updated += 1
        return updated

    def _require_lock(self, expected_lock_rev: int) -> tuple[str, int]:
        meta = self._conn.execute("SELECT active_prior_version, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
        active_ver, current_rev = str(meta["active_prior_version"]), int(meta["lock_rev"])
        if current_rev != expected_lock_rev:
            raise OptimisticLockError(f"lock_rev mismatch: expected {expected_lock_rev}, actual {current_rev}")
        return active_ver, current_rev

    def publish_prior_version(self, record: PriorVersionRecord, expected_lock_rev: int) -> int:
        """Publish and activate a new prior version under optimistic lock protection."""
        with self._tx_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                _, current_rev = self._require_lock(expected_lock_rev)
                new_rev = current_rev + 1
                self._conn.execute("UPDATE prior_versions SET is_active = 0")
                self._conn.execute(
                    """
                    INSERT INTO prior_versions VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(prior_version) DO UPDATE SET
                        global_anchor_score=excluded.global_anchor_score, shrinkage_strength=excluded.shrinkage_strength,
                        learning_rate=excluded.learning_rate, max_grad_norm=excluded.max_grad_norm,
                        weight_decay=excluded.weight_decay, is_active=1, created_epoch=excluded.created_epoch
                    """,
                    (
                        record.prior_version, record.global_anchor_score, record.shrinkage_strength,
                        record.learning_rate, record.max_grad_norm, record.weight_decay, record.created_epoch,
                    ),
                )
                self._conn.execute("UPDATE ledger_meta SET active_prior_version = ?, lock_rev = ? WHERE id = 1", (record.prior_version, new_rev))
                self._conn.execute("COMMIT")
                return new_rev
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def load_corridor_priors(self, prior_version: str | None = None) -> dict[str, CorridorPriorState]:
        """Load persisted corridor prior states for the specified or active version."""
        ver = prior_version or self.get_active_version().prior_version
        rows = self._conn.execute("SELECT * FROM corridor_priors WHERE prior_version = ? ORDER BY corridor_id", (ver,)).fetchall()
        return {
            r["corridor_id"]: CorridorPriorState(
                corridor_id=r["corridor_id"], prior_version=r["prior_version"], lock_rev=int(r["lock_rev"]),
                effective_samples=float(r["effective_samples"]), prior_score=float(r["prior_score"]),
                shrinkage_weight=float(r["shrinkage_weight"]), cumulative_grad=float(r["cumulative_grad"]),
                last_step_epoch=int(r["last_step_epoch"]),
            )
            for r in rows
        }

    def load_version_accumulator(self, prior_version: str | None = None) -> PortShardSummary | None:
        """Load the cumulative merged shard summary for a prior version if present."""
        ver = prior_version or self.get_active_version().prior_version
        row = self._conn.execute("SELECT summary_json FROM version_accumulators WHERE prior_version = ?", (ver,)).fetchone()
        return _deserialize_summary(row["summary_json"]) if row else None

    def commit_shard(
        self,
        idempotency_key: str,
        summary: PortShardSummary,
        updated_priors: Mapping[str, CorridorPriorState],
        attenuation_by_corridor: Mapping[str, float],
        expected_lock_rev: int,
    ) -> CommitShardReceipt:
        """Atomically commit a shard summary and updated corridor priors in WAL mode."""
        with self._tx_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT receipt_json, status FROM commit_journal WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if existing is not None and existing["status"] == "COMMITTED":
                    saved = json.loads(existing["receipt_json"])
                    self._conn.execute("COMMIT")
                    return CommitShardReceipt(
                        committed=True, idempotent_replay=True, shard_id=saved["shard_id"],
                        prior_version=saved["prior_version"], new_lock_rev=int(saved["new_lock_rev"]),
                        corridors_updated=int(saved["corridors_updated"]), message="idempotent_replay",
                    )

                meta = self._conn.execute("SELECT active_prior_version, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
                active_ver, current_rev = str(meta["active_prior_version"]), int(meta["lock_rev"])
                if summary.prior_version != active_ver:
                    raise VersionMismatchError(f"shard prior_version={summary.prior_version} != active={active_ver}")
                if current_rev != expected_lock_rev:
                    raise OptimisticLockError(f"lock_rev mismatch: expected {expected_lock_rev}, actual {current_rev}")

                new_rev = current_rev + 1
                reducer = CorridorShardReducer()
                prev_row = self._conn.execute("SELECT summary_json FROM version_accumulators WHERE prior_version = ?", (active_ver,)).fetchone()
                merged = reducer.merge_shards([_deserialize_summary(prev_row["summary_json"]), summary], f"{active_ver}:cumulative") if prev_row else summary
                self._conn.execute(
                    "INSERT INTO version_accumulators VALUES (?, ?) ON CONFLICT(prior_version) DO UPDATE SET summary_json=excluded.summary_json",
                    (active_ver, _serialize_summary(merged)),
                )
                count_updated = self._upsert_priors(updated_priors, new_rev, active_ver)
                self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_rev,))
                receipt = CommitShardReceipt(True, False, summary.shard_id, active_ver, new_rev, count_updated, "committed")
                receipt_json = json.dumps(asdict(receipt), sort_keys=True)
                self._conn.execute(
                    "INSERT OR REPLACE INTO commit_journal VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                    (
                        idempotency_key, summary.shard_id, active_ver, new_rev, summary.cutoff_epoch,
                        _serialize_summary(summary), json.dumps(dict(attenuation_by_corridor), sort_keys=True), receipt_json,
                    ),
                )
                self._conn.execute("COMMIT")
                return receipt
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_committed_shard(self, shard_id: str, expected_lock_rev: int) -> RetractShardReceipt:
        """Retract a committed shard and recompute active version priors from remaining shards."""
        with self._tx_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_ver, current_rev = self._require_lock(expected_lock_rev)
                target = self._conn.execute(
                    "SELECT idempotency_key FROM commit_journal WHERE shard_id = ? AND prior_version = ? AND status = 'COMMITTED'",
                    (shard_id, active_ver),
                ).fetchone()
                if target is None:
                    raise ValueError(f"committed shard not found for {active_ver}: {shard_id}")

                self._conn.execute("UPDATE commit_journal SET status = 'RETRACTED' WHERE idempotency_key = ?", (target["idempotency_key"],))
                ver_row = self._conn.execute("SELECT * FROM prior_versions WHERE prior_version = ?", (active_ver,)).fetchone()
                stepper = ColdStartPriorStepper(
                    PriorUpdateConfig(
                        prior_version=active_ver, global_anchor_score=float(ver_row["global_anchor_score"]),
                        shrinkage_strength=float(ver_row["shrinkage_strength"]), learning_rate=float(ver_row["learning_rate"]),
                        max_grad_norm=float(ver_row["max_grad_norm"]), weight_decay=float(ver_row["weight_decay"]),
                    )
                )
                reducer = CorridorShardReducer()
                remaining = self._conn.execute(
                    "SELECT cutoff_epoch, summary_json, attenuation_json FROM commit_journal WHERE prior_version = ? AND status = 'COMMITTED' ORDER BY lock_rev ASC",
                    (active_ver,),
                ).fetchall()

                rebuilt: dict[str, CorridorPriorState] = {}
                rem_summaries: list[PortShardSummary] = []
                for row in remaining:
                    part = _deserialize_summary(row["summary_json"])
                    rem_summaries.append(part)
                    rebuilt = stepper.apply_metrics(
                        reducer.materialize_metrics(part), rebuilt, int(row["cutoff_epoch"]), json.loads(row["attenuation_json"])
                    ).updated_states

                new_rev = current_rev + 1
                self._conn.execute("DELETE FROM corridor_priors WHERE prior_version = ?", (active_ver,))
                self._upsert_priors(rebuilt, new_rev, active_ver)
                if rem_summaries:
                    merged = reducer.merge_shards(rem_summaries, f"{active_ver}:cumulative")
                    self._conn.execute(
                        "INSERT INTO version_accumulators VALUES (?, ?) ON CONFLICT(prior_version) DO UPDATE SET summary_json=excluded.summary_json",
                        (active_ver, _serialize_summary(merged)),
                    )
                else:
                    self._conn.execute("DELETE FROM version_accumulators WHERE prior_version = ?", (active_ver,))
                self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_rev,))
                self._conn.execute("COMMIT")
                return RetractShardReceipt(True, shard_id, active_ver, new_rev, len(rebuilt), "retracted")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: str, expected_lock_rev: int) -> RollbackReceipt:
        """Roll back active prior version and mark newer-version journals as invalidated."""
        with self._tx_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                prev_ver, current_rev = self._require_lock(expected_lock_rev)
                if self._conn.execute("SELECT 1 FROM prior_versions WHERE prior_version = ?", (target_version,)).fetchone() is None:
                    raise VersionMismatchError(f"unknown target rollback version: {target_version}")

                new_rev = current_rev + 1
                self._conn.execute("UPDATE prior_versions SET is_active = 0")
                self._conn.execute("UPDATE prior_versions SET is_active = 1 WHERE prior_version = ?", (target_version,))
                self._conn.execute("UPDATE ledger_meta SET active_prior_version = ?, lock_rev = ? WHERE id = 1", (target_version, new_rev))
                invalidated = self._conn.execute(
                    "UPDATE commit_journal SET status = 'ROLLED_BACK' WHERE prior_version != ? AND status = 'COMMITTED'",
                    (target_version,),
                ).rowcount
                self._conn.execute("DELETE FROM version_accumulators WHERE prior_version != ?", (target_version,))
                # Supersede boards of invalidated versions in the same transaction so a
                # published ranking can never be served against a crossed ledger basis.
                superseded = self._conn.execute(
                    "UPDATE official_boards SET status = 'SUPERSEDED' WHERE prior_version != ? AND status = 'ACTIVE'",
                    (target_version,),
                ).rowcount
                restored = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM corridor_priors WHERE prior_version = ?", (target_version,)
                ).fetchone()["cnt"]
                self._conn.execute("COMMIT")
                return RollbackReceipt(target_version, prev_ver, new_rev, int(invalidated), int(restored), "rolled_back", int(superseded))
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def publish_official_board(
        self,
        board_key: str,
        prior_version: str,
        basis_lock_rev: int,
        missing_shard_count: int,
        certified_count: int,
        board_json: str,
    ) -> PublishBoardReceipt:
        """Idempotently persist an official rank board pinned to its ledger basis.

        Concurrent retries of the same order batch (same ``board_key``) never
        insert a second board: the first committed payload is replayed as-is.
        A first publish requires the ledger basis (version, lock_rev) the board
        was computed from to still be current, so scores never cross versions.
        """
        with self._tx_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT prior_version, basis_lock_rev, certified_count, status FROM official_boards WHERE board_key = ?",
                    (board_key,),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return PublishBoardReceipt(
                        published=True, idempotent_replay=True, board_key=board_key,
                        prior_version=str(existing["prior_version"]),
                        basis_lock_rev=int(existing["basis_lock_rev"]),
                        certified_count=int(existing["certified_count"]),
                        status=str(existing["status"]), message="idempotent_replay",
                    )

                meta = self._conn.execute("SELECT active_prior_version, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
                active_ver, current_rev = str(meta["active_prior_version"]), int(meta["lock_rev"])
                if prior_version != active_ver:
                    raise VersionMismatchError(f"board prior_version={prior_version} != active={active_ver}")
                if current_rev != basis_lock_rev:
                    raise OptimisticLockError(
                        f"board basis lock_rev mismatch: basis {basis_lock_rev}, actual {current_rev}"
                    )

                self._conn.execute(
                    "INSERT INTO official_boards VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (board_key, prior_version, basis_lock_rev, int(missing_shard_count), int(certified_count), board_json),
                )
                self._conn.execute("COMMIT")
                return PublishBoardReceipt(
                    published=True, idempotent_replay=False, board_key=board_key,
                    prior_version=prior_version, basis_lock_rev=basis_lock_rev,
                    certified_count=int(certified_count), status="ACTIVE", message="published",
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_official_board(self, board_key: str) -> dict[str, object] | None:
        """Load a persisted official board row by key, or None if absent."""
        row = self._conn.execute(
            "SELECT * FROM official_boards WHERE board_key = ?", (board_key,)
        ).fetchone()
        if row is None:
            return None
        return {
            "board_key": str(row["board_key"]),
            "prior_version": str(row["prior_version"]),
            "basis_lock_rev": int(row["basis_lock_rev"]),
            "missing_shard_count": int(row["missing_shard_count"]),
            "certified_count": int(row["certified_count"]),
            "status": str(row["status"]),
            "board_json": str(row["board_json"]),
        }

    def count_official_boards(self) -> int:
        """Return the total number of persisted official boards (any status)."""
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM official_boards").fetchone()
        return int(row["cnt"]) if row else 0
