"""Validation, causal cutoff enforcement, and canonical micro-batch slicing."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from .contracts import (
    IngestBatchResult,
    IngestWindowPolicy,
    RawLclSlot,
    ValidatedSlot,
)


class PortSlotIngestor:
    """Validates raw intermodal LCL slots and isolates blank, padded, or future records."""

    def __init__(self, policy: IngestWindowPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> IngestWindowPolicy:
        """Return the active ingestion window policy."""
        return self._policy

    def with_policy(self, policy: IngestWindowPolicy) -> "PortSlotIngestor":
        """Create a new ingestor bound to an updated window or prior version policy."""
        return PortSlotIngestor(policy=policy)

    def _is_sentinel_or_nonfinite(self, value: float) -> bool:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return True
        if not math.isfinite(float(value)):
            return True
        fval = float(value)
        for sentinel in self._policy.sentinel_values:
            if math.isclose(fval, sentinel, rel_tol=0.0, abs_tol=1e-9):
                return True
        return False

    def _classify_mask_reason(self, raw: RawLclSlot) -> str | None:
        if raw.is_blank_sailing:
            return "blank_sailing"
        if raw.is_padding:
            return "padding_slot"
        numeric_fields = (
            raw.transit_days,
            raw.tariff_usd_per_cbm,
            raw.teu_capacity,
            raw.booked_ratio,
            raw.congestion_logit,
            raw.base_rank_score,
        )
        if any(self._is_sentinel_or_nonfinite(val) for val in numeric_fields):
            return "sentinel_or_nonfinite"
        if float(raw.teu_capacity) < self._policy.min_teu_weight:
            return "non_positive_teu"
        if float(raw.transit_days) <= 0.0 or float(raw.tariff_usd_per_cbm) < 0.0:
            return "invalid_route_metrics"
        if float(raw.booked_ratio) < 0.0 or float(raw.booked_ratio) > self._policy.max_booked_ratio:
            return "out_of_range_booked_ratio"
        return None

    def _to_validated(self, raw: RawLclSlot, is_active: bool, mask_reason: str) -> ValidatedSlot:
        return ValidatedSlot(
            slot_id=str(raw.slot_id),
            corridor_id=str(raw.corridor_id),
            rail_hub=str(raw.rail_hub),
            seaport_code=str(raw.seaport_code),
            sailing_epoch=int(raw.sailing_epoch),
            transit_days=float(raw.transit_days) if is_active else 0.0,
            tariff_usd_per_cbm=float(raw.tariff_usd_per_cbm) if is_active else 0.0,
            teu_capacity=float(raw.teu_capacity) if is_active else 0.0,
            booked_ratio=float(raw.booked_ratio) if is_active else 0.0,
            congestion_logit=float(raw.congestion_logit) if is_active else 0.0,
            base_rank_score=float(raw.base_rank_score) if is_active else 0.0,
            prior_version=str(raw.prior_version),
            is_active=is_active,
            mask_reason=mask_reason,
            canonical_key=raw.dedupe_key(),
        )

    def ingest_batch(
        self,
        raw_slots: Iterable[RawLclSlot],
        seen_keys: set[tuple[str, str, int, str]] | None = None,
    ) -> IngestBatchResult:
        """Validate, deduplicate, and causally fence an incoming sequence of LCL slots."""
        local_seen: set[tuple[str, str, int, str]] = set(seen_keys) if seen_keys else set()
        accepted: list[ValidatedSlot] = []
        masked: list[ValidatedSlot] = []
        future_rejected: list[str] = []
        duplicate_dropped: list[str] = []
        version_mismatched: list[str] = []

        sorted_inputs = sorted(raw_slots, key=lambda s: s.dedupe_key())
        for raw in sorted_inputs:
            if int(raw.sailing_epoch) > self._policy.cutoff_epoch:
                future_rejected.append(raw.slot_id)
                continue
            if str(raw.prior_version) != self._policy.allowed_prior_version:
                version_mismatched.append(raw.slot_id)
                continue
            key = raw.dedupe_key()
            if key in local_seen:
                duplicate_dropped.append(raw.slot_id)
                continue
            local_seen.add(key)

            mask_reason = self._classify_mask_reason(raw)
            if mask_reason is not None:
                masked.append(self._to_validated(raw, is_active=False, mask_reason=mask_reason))
            else:
                accepted.append(self._to_validated(raw, is_active=True, mask_reason="ok"))

        if seen_keys is not None:
            seen_keys.update(local_seen)

        accepted.sort(key=lambda s: s.canonical_key)
        masked.sort(key=lambda s: s.canonical_key)
        digest = self.compute_batch_digest(accepted)
        metadata = {
            "accepted_count": len(accepted),
            "masked_count": len(masked),
            "future_rejected_count": len(future_rejected),
            "duplicate_dropped_count": len(duplicate_dropped),
            "version_mismatch_count": len(version_mismatched),
        }
        return IngestBatchResult(
            accepted_slots=tuple(accepted),
            masked_slots=tuple(masked),
            future_rejected_ids=tuple(future_rejected),
            duplicate_dropped_ids=tuple(duplicate_dropped),
            version_mismatch_ids=tuple(version_mismatched),
            batch_digest=digest,
            cutoff_epoch=self._policy.cutoff_epoch,
            allowed_prior_version=self._policy.allowed_prior_version,
            metadata=metadata,
        )

    @staticmethod
    def compute_batch_digest(slots: Sequence[ValidatedSlot]) -> str:
        """Compute deterministic SHA-256 digest over canonical active slots."""
        payload = [
            {
                "k": list(slot.canonical_key),
                "v": slot.prior_version,
                "td": f"{slot.transit_days:.12g}",
                "tf": f"{slot.tariff_usd_per_cbm:.12g}",
                "teu": f"{slot.teu_capacity:.12g}",
                "br": f"{slot.booked_ratio:.12g}",
                "cl": f"{slot.congestion_logit:.12g}",
                "bs": f"{slot.base_rank_score:.12g}",
            }
            for slot in sorted(slots, key=lambda item: item.canonical_key)
            if slot.is_active
        ]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def slice_micro_batches(
        slots: Sequence[RawLclSlot] | Sequence[ValidatedSlot],
        batch_size: int,
    ) -> list[list[RawLclSlot | ValidatedSlot]]:
        """Partition a slot sequence into deterministic fixed-size micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        items = list(slots)
        return [items[idx : idx + batch_size] for idx in range(0, len(items), batch_size)]
