"""Venue leaderboard aggregation under a single frozen calibration snapshot.

The leaderboard consumes the exact calibrated scores and ranked slots of one request, so it
can never diverge from the精排 caliber even when calibration versions are swapped concurrently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..genre_window_mixer.contracts import RankedTourSlot
from ..ticket_cvr_scorer.contracts import ShowCVRScore


@dataclass(frozen=True)
class VenueLeaderboardEntry:
    """One venue-tier row aggregating calibrated pCVR, realized order evidence, and rank exposure."""

    venue_tier: str
    show_count: int
    valid_show_count: int
    ood_count: int
    mean_calibrated_pcvr: float
    mean_adjusted_score: float
    ranked_show_count: int
    top_ranked_position: int
    total_remaining_seats: int
    realized_purchase_count: int
    realized_order_rate: float
    calibration_version: int


@dataclass(frozen=True)
class VenueLeaderboard:
    """Deterministic venue-tier leaderboard with provenance of the calibration version used."""

    calibration_version: int
    entries: tuple[VenueLeaderboardEntry, ...]
    status: str


def build_venue_leaderboard(
    cvr_scores: Sequence[ShowCVRScore],
    ranked_slots: Sequence[RankedTourSlot],
    calibration_version: int,
    remaining_seats_by_show: Mapping[str, int] | None = None,
    purchase_count_by_show: Mapping[str, int] | None = None,
) -> VenueLeaderboard:
    """Aggregate per venue-tier metrics from scores and ranked slots of one pinned request."""
    remaining_seats_by_show = remaining_seats_by_show or {}
    purchase_count_by_show = purchase_count_by_show or {}

    position_by_show = {slot.show_id: int(slot.slot_index) for slot in ranked_slots}
    adjusted_by_show = {slot.show_id: float(slot.adjusted_score) for slot in ranked_slots}

    tiers: dict[str, dict[str, float]] = {}

    def _bucket(tier: str) -> dict[str, float]:
        return tiers.setdefault(
            str(tier).upper(),
            {
                "show_count": 0.0,
                "valid_show_count": 0.0,
                "ood_count": 0.0,
                "pcvr_sum": 0.0,
                "adjusted_sum": 0.0,
                "adjusted_n": 0.0,
                "ranked_show_count": 0.0,
                "top_position": 0.0,
                "remaining_seats": 0.0,
                "purchases": 0.0,
            },
        )

    for score in cvr_scores:
        bucket = _bucket(score.venue_tier)
        bucket["show_count"] += 1.0
        # OOD shows remain valid slots but their calibrated pCVR is forced to zero; they must
        # not dilute the in-distribution mean used by the venue leaderboard.
        if score.is_valid and not score.is_ood:
            bucket["valid_show_count"] += 1.0
            bucket["pcvr_sum"] += float(score.calibrated_pcvr)
        if score.is_ood:
            bucket["ood_count"] += 1.0
        if score.show_id in position_by_show:
            bucket["ranked_show_count"] += 1.0
            pos = position_by_show[score.show_id]
            bucket["top_position"] = float(pos) if bucket["top_position"] == 0.0 else min(bucket["top_position"], float(pos))
            bucket["adjusted_sum"] += adjusted_by_show.get(score.show_id, 0.0)
            bucket["adjusted_n"] += 1.0
        bucket["remaining_seats"] += max(0, int(remaining_seats_by_show.get(score.show_id, 0)))
        bucket["purchases"] += max(0, int(purchase_count_by_show.get(score.show_id, 0)))

    entries: list[VenueLeaderboardEntry] = []
    for tier in sorted(tiers):
        b = tiers[tier]
        valid_n = int(b["valid_show_count"])
        ranked_n = int(b["ranked_show_count"])
        entries.append(
            VenueLeaderboardEntry(
                venue_tier=tier,
                show_count=int(b["show_count"]),
                valid_show_count=valid_n,
                ood_count=int(b["ood_count"]),
                mean_calibrated_pcvr=round(b["pcvr_sum"] / valid_n, 8) if valid_n else 0.0,
                mean_adjusted_score=round(b["adjusted_sum"] / b["adjusted_n"], 8) if b["adjusted_n"] else 0.0,
                ranked_show_count=ranked_n,
                top_ranked_position=int(b["top_position"]),
                total_remaining_seats=int(b["remaining_seats"]),
                realized_purchase_count=int(b["purchases"]),
                realized_order_rate=round(b["purchases"] / valid_n, 8) if valid_n else 0.0,
                calibration_version=int(calibration_version),
            )
        )

    # Deterministic order: realized orders first, then mean pCVR, then tier name.
    entries.sort(
        key=lambda e: (
            -e.realized_purchase_count,
            -e.mean_calibrated_pcvr,
            e.venue_tier,
        )
    )
    return VenueLeaderboard(
        calibration_version=int(calibration_version),
        entries=tuple(entries),
        status="OK" if entries else "EMPTY_LEADERBOARD",
    )
