"""Service facade auditing and persisting concert tour ranking chronicles."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from ..core.tour_state_db import TourStateDatabase, canonical_digest
from ..genre_window_mixer.contracts import RankedTourSlot
from ..ticket_cvr_scorer.contracts import ShowCVRScore
from .chronicle_verifier import audit_genre_window_and_ood, audit_quota_conservation
from .contracts import ChronicleAuditRecord, ChronicleBuildRequest
from .venue_leaderboard import VenueLeaderboard, build_venue_leaderboard


class TourRankChronicleService:
    """Audits quota conservation, genre window diversity, and OOD exclusion, persisting to WAL."""

    def __init__(self, db: TourStateDatabase) -> None:
        self._db = db

    def record_and_verify(self, request: ChronicleBuildRequest) -> ChronicleAuditRecord:
        """Audit ranked slots against upstream plans and persist signed chronicle into SQLite WAL."""
        eligible_supply = Counter(
            s.venue_tier for s in request.cvr_scores if s.is_valid and not s.is_ood and s.status_flag != "SOLD_OUT"
        )
        quota_ok, realized_tiers, quota_reason = audit_quota_conservation(
            quota_plan=request.quota_plan,
            ranked_slots=request.ranked_slots,
            eligible_tier_supply=eligible_supply,
        )
        window_ok, max_genre_win, ood_clean = audit_genre_window_and_ood(
            ranked_slots=request.ranked_slots,
            cvr_scores=request.cvr_scores,
            window_size=request.window_size,
            max_genre_in_window=request.max_genre_in_window,
        )

        payload = {
            "fan_id": request.fan_id,
            "request_ts": request.request_ts,
            "quota_version": request.quota_plan.quota_version,
            "fatigue_epoch": request.fatigue_epoch,
            "calibration_version": request.calibration_version,
            "calibration_scope": request.calibration_scope,
            "calibration_checksum": request.calibration_checksum,
            "allocated_slots": request.quota_plan.allocated_slots,
            "realized_tier_counts": realized_tiers,
            "quota_conserved": quota_ok,
            "quota_reason": quota_reason,
            "window_strictly_valid": window_ok,
            "max_genre_in_any_window": max_genre_win,
            "ood_excluded_verified": ood_clean,
            "ranked_show_ids": [s.show_id for s in request.ranked_slots],
        }
        checksum = canonical_digest(payload)
        chronicle_id = "CHR-" + checksum[:12]

        self._db.save_chronicle(
            chronicle_id=chronicle_id,
            fan_id=request.fan_id,
            quota_version=request.quota_plan.quota_version,
            fatigue_epoch=request.fatigue_epoch,
            total_slots=len(request.ranked_slots),
            quota_conserved=quota_ok,
            window_valid=window_ok,
            checksum=checksum,
            payload=payload,
        )

        status = "VERIFIED" if (quota_ok and ood_clean) else f"AUDIT_WARNING:{quota_reason}"
        return ChronicleAuditRecord(
            chronicle_id=chronicle_id,
            fan_id=request.fan_id,
            quota_version=request.quota_plan.quota_version,
            fatigue_epoch=request.fatigue_epoch,
            total_slots_planned=request.quota_plan.total_slots,
            realized_slots=len(request.ranked_slots),
            quota_conserved=quota_ok,
            realized_tier_counts=realized_tiers,
            window_strictly_valid=window_ok,
            max_genre_in_any_window=max_genre_win,
            ood_excluded_verified=ood_clean,
            checksum=checksum,
            status=status,
            calibration_version=request.calibration_version,
            calibration_scope=request.calibration_scope,
            calibration_checksum=request.calibration_checksum,
        )

    def build_leaderboard(
        self,
        cvr_scores: Sequence[ShowCVRScore],
        ranked_slots: Sequence[RankedTourSlot],
        calibration_version: int,
        remaining_seats_by_show: Mapping[str, int] | None = None,
        purchase_count_by_show: Mapping[str, int] | None = None,
    ) -> VenueLeaderboard:
        """Build the venue leaderboard under the same pinned calibration version as the feed."""
        return build_venue_leaderboard(
            cvr_scores=cvr_scores,
            ranked_slots=ranked_slots,
            calibration_version=calibration_version,
            remaining_seats_by_show=remaining_seats_by_show,
            purchase_count_by_show=purchase_count_by_show,
        )

    def recent_chronicles(self, limit: int = 20) -> list[dict[str, object]]:
        """Return recent ranking chronicles from SQLite WAL."""
        return self._db.list_chronicles(limit=limit)

    def verify_chronicle(self, chronicle_id: str) -> dict[str, object]:
        """Recompute a persisted chronicle checksum from its stored payload (auditable ledger)."""
        rows = self._db.list_chronicles(limit=10_000)
        match = next((row for row in rows if row["chronicle_id"] == chronicle_id), None)
        if match is None:
            return {
                "chronicle_id": chronicle_id,
                "exists": False,
                "checksum_valid": False,
            }
        # Re-read full payload via a dedicated DB lookup to avoid trusting summary columns.
        payload = self._db.fetch_chronicle_payload(chronicle_id)
        recomputed = canonical_digest(payload) if payload is not None else ""
        return {
            "chronicle_id": chronicle_id,
            "exists": True,
            "checksum_valid": recomputed == match["checksum"],
            "stored_checksum": match["checksum"],
            "recomputed_checksum": recomputed,
            "calibration_version": payload.get("calibration_version", 0) if payload else 0,
            "calibration_scope": payload.get("calibration_scope", "") if payload else "",
        }
