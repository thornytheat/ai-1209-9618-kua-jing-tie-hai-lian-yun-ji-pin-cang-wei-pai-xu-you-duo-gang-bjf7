"""Data contracts for cross-border rail-sea LCL slot intake and masking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RawLclSlot:
    """Inbound intermodal LCL slot telemetry record from a rail hub or seaport."""

    slot_id: str
    corridor_id: str
    rail_hub: str
    seaport_code: str
    sailing_epoch: int
    transit_days: float
    tariff_usd_per_cbm: float
    teu_capacity: float
    booked_ratio: float
    congestion_logit: float
    base_rank_score: float
    is_blank_sailing: bool = False
    is_padding: bool = False
    prior_version: str = "v1"

    def dedupe_key(self) -> tuple[str, str, int, str]:
        """Return canonical deduplication and sorting key for deterministic ordering."""
        return (self.corridor_id, self.seaport_code, int(self.sailing_epoch), self.slot_id)


@dataclass(frozen=True)
class ValidatedSlot:
    """Normalized LCL slot tagged with activation status and causal/masking metadata."""

    slot_id: str
    corridor_id: str
    rail_hub: str
    seaport_code: str
    sailing_epoch: int
    transit_days: float
    tariff_usd_per_cbm: float
    teu_capacity: float
    booked_ratio: float
    congestion_logit: float
    base_rank_score: float
    prior_version: str
    is_active: bool
    mask_reason: str
    canonical_key: tuple[str, str, int, str]


@dataclass(frozen=True)
class IngestWindowPolicy:
    """Validation, causal schedule cutoff, and sentinel policy for slot ingestion."""

    cutoff_epoch: int
    allowed_prior_version: str = "v1"
    min_teu_weight: float = 1e-6
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0)
    max_booked_ratio: float = 1.0


@dataclass(frozen=True)
class IngestBatchResult:
    """Structured result emitted after validating, masking, and sorting a slot batch."""

    accepted_slots: tuple[ValidatedSlot, ...]
    masked_slots: tuple[ValidatedSlot, ...]
    future_rejected_ids: tuple[str, ...]
    duplicate_dropped_ids: tuple[str, ...]
    version_mismatch_ids: tuple[str, ...]
    batch_digest: str
    cutoff_epoch: int
    allowed_prior_version: str
    metadata: dict[str, int] = field(default_factory=dict)

    @property
    def all_slots(self) -> tuple[ValidatedSlot, ...]:
        """Return active and masked slots combined in canonical order."""
        combined = list(self.accepted_slots) + list(self.masked_slots)
        combined.sort(key=lambda item: item.canonical_key)
        return tuple(combined)
