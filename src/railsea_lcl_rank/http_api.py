"""Standard-library ThreadingHTTPServer API for rail-sea LCL ranking and prior management."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from railsea_lcl_rank.freight_wal_store.contracts import (
    OptimisticLockError,
    VersionMismatchError,
)
from railsea_lcl_rank.port_slot_ingest.contracts import RawLclSlot

from .coordinator import RailSeaRankingCoordinator


def _parse_slots(raw_items: list[dict[str, Any]], default_version: str) -> list[RawLclSlot]:
    slots: list[RawLclSlot] = []
    for item in raw_items:
        slots.append(
            RawLclSlot(
                slot_id=str(item["slot_id"]),
                corridor_id=str(item["corridor_id"]),
                rail_hub=str(item.get("rail_hub", "UNKNOWN")),
                seaport_code=str(item.get("seaport_code", "NGB")),
                sailing_epoch=int(item["sailing_epoch"]),
                transit_days=float(item["transit_days"]),
                tariff_usd_per_cbm=float(item["tariff_usd_per_cbm"]),
                teu_capacity=float(item["teu_capacity"]),
                booked_ratio=float(item.get("booked_ratio", 0.5)),
                congestion_logit=float(item.get("congestion_logit", 0.0)),
                base_rank_score=float(item["base_rank_score"]),
                is_blank_sailing=bool(item.get("is_blank_sailing", False)),
                is_padding=bool(item.get("is_padding", False)),
                prior_version=str(item.get("prior_version", default_version)),
            )
        )
    return slots


class RailSeaApiRouter:
    """Stateless HTTP route dispatcher backed by RailSeaRankingCoordinator."""

    ROUTES = (
        {"method": "GET", "path": "/healthz"},
        {"method": "GET", "path": "/routes"},
        {"method": "GET", "path": "/api/v1/priors"},
        {"method": "POST", "path": "/api/v1/batches/commit"},
        {"method": "POST", "path": "/api/v1/priors/rollback"},
        {"method": "POST", "path": "/api/v1/shards/retract"},
        {"method": "POST", "path": "/api/v1/rank"},
        {"method": "POST", "path": "/api/v1/boards/publish"},
        {"method": "GET", "path": "/api/v1/boards"},
    )

    def __init__(self, coordinator: RailSeaRankingCoordinator) -> None:
        self._coord = coordinator

    def handle(self, method: str, raw_path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_body)."""
        path = urlparse(raw_path).path
        body = payload or {}

        if method == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "railsea_lcl_rank",
                "active_prior_version": self._coord.active_prior_version,
                "lock_rev": self._coord.lock_rev,
            }

        if method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(self.ROUTES)}

        if method == "GET" and path == "/api/v1/priors":
            return HTTPStatus.OK, self._coord.status_snapshot()

        if method == "POST" and path == "/api/v1/batches/commit":
            try:
                slots = _parse_slots(body.get("slots", []), self._coord.active_prior_version)
                result = self._coord.commit_port_batch(
                    slots=slots,
                    shard_id=str(body["shard_id"]),
                    seaport_code=str(body.get("seaport_code", "MULTI")),
                    cutoff_epoch=int(body["cutoff_epoch"]),
                    idempotency_key=str(body["idempotency_key"]),
                    expected_lock_rev=body.get("expected_lock_rev"),
                )
                return HTTPStatus.OK, result
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except (VersionMismatchError, KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "invalid_batch", "detail": str(exc)}

        if method == "POST" and path == "/api/v1/priors/rollback":
            try:
                res = self._coord.rollback_version(
                    target_version=str(body["target_version"]),
                    expected_lock_rev=body.get("expected_lock_rev"),
                )
                return HTTPStatus.OK, res
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except (VersionMismatchError, KeyError, ValueError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "rollback_failed", "detail": str(exc)}

        if method == "POST" and path == "/api/v1/shards/retract":
            try:
                rec = self._coord.retract_shard(
                    shard_id=str(body["shard_id"]),
                    expected_lock_rev=body.get("expected_lock_rev"),
                )
                return HTTPStatus.OK, asdict(rec)
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except (KeyError, ValueError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "retract_failed", "detail": str(exc)}

        if method == "POST" and path == "/api/v1/rank":
            try:
                slots = _parse_slots(body.get("slots", []), self._coord.active_prior_version)
                cutoff = int(body.get("cutoff_epoch", 10_000))
                ranked = self._coord.rank_candidates(slots, cutoff_epoch=cutoff)
                return HTTPStatus.OK, {
                    "prior_version": self._coord.active_prior_version,
                    "ranked": [asdict(item) for item in ranked],
                }
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "rank_failed", "detail": str(exc)}

        if method == "POST" and path == "/api/v1/boards/publish":
            try:
                slots = _parse_slots(body.get("slots", []), self._coord.active_prior_version)
                result = self._coord.publish_rank_board(
                    slots=slots,
                    cutoff_epoch=int(body.get("cutoff_epoch", 10_000)),
                    order_id=str(body["order_id"]),
                    batch_id=str(body["batch_id"]),
                    missing_shard_count=int(body.get("missing_shard_count", 0)),
                )
                return HTTPStatus.OK, result
            except OptimisticLockError as exc:
                return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except (VersionMismatchError, KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "board_publish_failed", "detail": str(exc)}

        if method == "GET" and path == "/api/v1/boards":
            key = parse_qs(urlparse(raw_path).query).get("key", [""])[0]
            if not key:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "missing_board_key"}
            board = self._coord.get_rank_board(key)
            if board is None:
                return HTTPStatus.NOT_FOUND, {"error": "board_not_found", "board_key": key}
            return HTTPStatus.OK, board

        return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path, "method": method}


def create_http_server(
    coordinator: RailSeaRankingCoordinator,
    host: str = "0.0.0.0",
    port: int = 18377,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer wrapping RailSeaApiRouter."""
    router = RailSeaApiRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, body = router.handle("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                return
            status, body = router.handle("POST", self.path, payload)
            self._send_json(status, body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
