"""Pure stdlib ThreadingHTTPServer JSON API for concert tour ranking and quota control."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .cli import TourRankingCoordinator, _read_json, _repo_root
from .show_signal_builder import FanProfile, ShowCandidateInput
from .ticket_cvr_scorer import ShowCVRRequest

TOUR_API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "module": "core", "summary": "Liveness and WAL quota version"},
    {"method": "GET", "path": "/routes", "module": "core", "summary": "Registered HTTP JSON endpoints"},
    {"method": "GET", "path": "/api/quotas/plan", "module": "venue_quota_arbiter", "summary": "Inspect active Hamilton quota allocation"},
    {"method": "POST", "path": "/api/quotas/commit", "module": "venue_quota_arbiter", "summary": "Commit venue tier quotas with optimistic lock"},
    {"method": "POST", "path": "/api/fatigue/exposures", "module": "fan_fatigue_tracker", "summary": "Record fan exposure events with epoch check"},
    {"method": "POST", "path": "/api/cvr/score", "module": "ticket_cvr_scorer", "summary": "Score show signals with calibration and OOD gating"},
    {"method": "POST", "path": "/api/tour/rank", "module": "genre_window_mixer", "summary": "Execute full 7-module tour ranking and chronicle audit"},
    {"method": "GET", "path": "/api/chronicles", "module": "tour_rank_chronicle", "summary": "List recent persisted ranking chronicles"},
    {"method": "POST", "path": "/api/calibration/observations", "module": "ticket_cvr_scorer", "summary": "Ingest realized-order calibration observations with gating"},
    {"method": "POST", "path": "/api/calibration/publish", "module": "ticket_cvr_scorer", "summary": "Refit and publish shared or city-scoped calibration"},
    {"method": "GET", "path": "/api/calibration/heads", "module": "ticket_cvr_scorer", "summary": "List active calibration scope heads"},
    {"method": "GET", "path": "/api/calibration/decisions", "module": "ticket_cvr_scorer", "summary": "List shared-vs-independent arbitration decisions"},
    {"method": "GET", "path": "/api/calibration/verify", "module": "ticket_cvr_scorer", "summary": "Verify a calibration version checksum"},
    {"method": "POST", "path": "/api/calibration/retract", "module": "ticket_cvr_scorer", "summary": "Retroactively retract a withdrawn show's evidence"},
    {"method": "POST", "path": "/api/venues/leaderboard", "module": "tour_rank_chronicle", "summary": "Build venue leaderboard under the pinned calibration version"},
    {"method": "GET", "path": "/api/chronicles/verify", "module": "tour_rank_chronicle", "summary": "Recompute and verify a ranking chronicle checksum"},
)


class TourRankRouter:
    """Pure-Python HTTP route dispatcher decoupled from TCP server binding."""

    def __init__(self, coordinator: TourRankingCoordinator) -> None:
        self.coordinator = coordinator

    def handle(self, method: str, raw_path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request to the appropriate concert tour ranking module."""
        path = urlparse(raw_path).path
        body = payload or {}

        if method == "GET" and path == "/healthz":
            plan = self.coordinator.quota_arbiter.current_plan()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "concert_tour_rank",
                "quota_version": plan.quota_version,
                "total_slots": plan.total_slots,
            }

        if method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(TOUR_API_ROUTES)}

        if method == "GET" and path == "/api/quotas/plan":
            return HTTPStatus.OK, asdict(self.coordinator.quota_arbiter.current_plan())

        if method == "POST" and path == "/api/quotas/commit":
            if "expected_version" not in body or "total_slots" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_EXPECTED_VERSION_OR_TOTAL_SLOTS"}
            res = self.coordinator.commit_quotas(
                expected_version=int(body["expected_version"]),
                total_slots=int(body["total_slots"]),
                tier_weights=body.get("tier_weights"),
            )
            return (HTTPStatus.OK if res["accepted"] else HTTPStatus.CONFLICT), res

        if method == "POST" and path == "/api/fatigue/exposures":
            if "fan_id" not in body or "expected_epoch" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_FAN_ID_OR_EXPECTED_EPOCH"}
            res = self.coordinator.log_exposures(
                fan_id=str(body["fan_id"]),
                expected_epoch=int(body["expected_epoch"]),
                exposures=list(body.get("exposures", [])),
            )
            return (HTTPStatus.OK if res["accepted"] else HTTPStatus.CONFLICT), res

        if method == "POST" and path == "/api/cvr/score":
            fan = FanProfile.from_dict(body.get("fan_profile", {}))
            cands = tuple(ShowCandidateInput.from_dict(c) for c in body.get("candidates", []))
            signals = self.coordinator.signal_builder.build_for_session(fan, cands)
            # Pin the calibration snapshot resolved for the fan's home city for this request.
            response, snapshot = self.coordinator.calibration_registry.score_request_by_city(
                city=fan.home_city,
                request=ShowCVRRequest(fan_id=fan.fan_id, signals=signals),
                chunk_size=self.coordinator.streaming_chunk_size,
            )
            data = asdict(response)
            data["calibration_version"] = snapshot.calibration_version
            data["calibration_scope"] = snapshot.scope_type
            data["calibration_checksum"] = snapshot.checksum
            return HTTPStatus.OK, data

        if method == "POST" and path == "/api/tour/rank":
            if "fan_profile" not in body or "candidates" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_FAN_PROFILE_OR_CANDIDATES"}
            res = self.coordinator.rank_tour_feed(
                fan_raw=dict(body["fan_profile"]),
                candidates_raw=list(body["candidates"]),
                request_ts=int(body.get("request_ts", 1775500000)),
                total_slots_override=body.get("total_slots"),
                calibration_version_override=body.get("calibration_version"),
            )
            return HTTPStatus.OK, res

        if method == "GET" and path == "/api/chronicles":
            return HTTPStatus.OK, {"chronicles": self.coordinator.chronicle.recent_chronicles(limit=20)}

        if method == "GET" and path == "/api/chronicles/verify":
            from urllib.parse import parse_qs

            query = parse_qs(urlparse(raw_path).query)
            chronicle_id = (query.get("chronicle_id") or [""])[0]
            if not chronicle_id:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_CHRONICLE_ID"}
            return HTTPStatus.OK, self.coordinator.chronicle.verify_chronicle(chronicle_id)

        if method == "POST" and path == "/api/calibration/observations":
            records = body.get("observations", [])
            if not isinstance(records, list):
                return HTTPStatus.BAD_REQUEST, {"error": "OBSERVATIONS_ARRAY_REQUIRED"}
            result = self.coordinator.calibration_registry.ingest_observations(records)
            return HTTPStatus.OK, asdict(result)

        if method == "POST" and path == "/api/calibration/retract":
            show_id = body.get("show_id")
            if not show_id:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_SHOW_ID"}
            return HTTPStatus.OK, self.coordinator.calibration_registry.retract_show(str(show_id))

        if method == "POST" and path == "/api/calibration/publish":
            scope = str(body.get("scope", "shared")).lower()
            if scope == "shared":
                result = self.coordinator.calibration_registry.publish_shared_refit()
            elif scope == "city":
                city = body.get("city")
                if not city:
                    return HTTPStatus.BAD_REQUEST, {"error": "MISSING_CITY"}
                result = self.coordinator.calibration_registry.publish_city_refit(str(city))
            else:
                return HTTPStatus.BAD_REQUEST, {"error": "INVALID_SCOPE"}
            code = HTTPStatus.OK if result.accepted else HTTPStatus.CONFLICT
            return code, asdict(result)

        if method == "GET" and path == "/api/calibration/heads":
            return HTTPStatus.OK, {"heads": self.coordinator.calibration_registry.list_heads()}

        if method == "GET" and path == "/api/calibration/decisions":
            from urllib.parse import parse_qs

            query = parse_qs(urlparse(raw_path).query)
            city = (query.get("city") or [None])[0]
            return HTTPStatus.OK, {
                "decisions": self.coordinator.calibration_registry.list_decisions(city=city)
            }

        if method == "GET" and path == "/api/calibration/verify":
            from urllib.parse import parse_qs

            query = parse_qs(urlparse(raw_path).query)
            raw_version = (query.get("version") or [""])[0]
            if not raw_version.isdigit():
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_VERSION"}
            return HTTPStatus.OK, self.coordinator.calibration_registry.verify_version(int(raw_version))

        if method == "POST" and path == "/api/venues/leaderboard":
            if "fan_profile" not in body or "candidates" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_FAN_PROFILE_OR_CANDIDATES"}
            rank_res = self.coordinator.rank_tour_feed(
                fan_raw=dict(body["fan_profile"]),
                candidates_raw=list(body["candidates"]),
                request_ts=int(body.get("request_ts", 1775500000)),
            )
            return HTTPStatus.OK, {
                "calibration_version": rank_res["calibration_version"],
                "calibration_scope": rank_res["calibration_scope"],
                "venue_leaderboard": rank_res["venue_leaderboard"],
                "chronicle_id": rank_res["chronicle"]["chronicle_id"],
            }

        return HTTPStatus.NOT_FOUND, {"error": f"ROUTE_NOT_FOUND:{method} {path}"}


def create_tour_http_server(
    host: str,
    port: int,
    db_path: str | Path,
    policy_path: str | Path,
    seed_defaults: bool = True,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to (host, port) with optional initial quota seed."""
    coordinator = TourRankingCoordinator(db_path=db_path, policy_path=policy_path)
    if seed_defaults and coordinator.quota_arbiter.current_plan().quota_version == 0:
        coordinator.commit_quotas(expected_version=0)

    router = TourRankRouter(coordinator)

    class TourHandler(BaseHTTPRequestHandler):
        def _reply(self, code: HTTPStatus | int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            code, data = router.handle("GET", self.path)
            self._reply(code, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(parsed, dict):
                    self._reply(HTTPStatus.BAD_REQUEST, {"error": "JSON_OBJECT_REQUIRED"})
                    return
            except json.JSONDecodeError as exc:
                self._reply(HTTPStatus.BAD_REQUEST, {"error": f"MALFORMED_JSON:{exc}"})
                return
            code, data = router.handle("POST", self.path, parsed)
            self._reply(code, data)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), TourHandler)


def main(argv: list[str] | None = None) -> int:
    """Serve Concert Tour Rank HTTP API."""
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Concert Tour Rank HTTP API server")
    parser.add_argument("--host", default=os.environ.get("TOUR_RANK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TOUR_RANK_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("TOUR_RANK_DB", str(root / "tour_rank_state.db")))
    parser.add_argument("--policy", default=os.environ.get("TOUR_RANK_POLICY", str(root / "configs/rank_policy.json")))
    args = parser.parse_args(argv)

    server = create_tour_http_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
