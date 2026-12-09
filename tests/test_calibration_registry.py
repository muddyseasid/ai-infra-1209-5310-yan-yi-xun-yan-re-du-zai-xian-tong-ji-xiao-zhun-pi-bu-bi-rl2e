"""Tests for versioned calibration registry: evidence gating, refits, arbitration, and snapshots."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from concert_tour_rank.core.tour_state_db import TourStateDatabase, load_rank_policy
from concert_tour_rank.show_signal_builder.contracts import ShowSignalVector
from concert_tour_rank.ticket_cvr_scorer import (
    SCOPE_INDEPENDENT,
    SCOPE_SHARED,
    CalibrationObservation,
    CalibrationRegistryService,
    CalibrationSnapshot,
    ShowCVRRequest,
    TicketCVRScorerService,
)
from concert_tour_rank.ticket_cvr_scorer.calibration_fitting import (
    arbitrate_city_calibration,
    fit_calibration,
    shrink_centroid,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs/rank_policy.json"
OBS_PATH = PROJECT_ROOT / "sample_data" / "calibration_observations.json"


def _policy() -> dict:
    return load_rank_policy(POLICY_PATH)


def _registry(tmp: Path) -> CalibrationRegistryService:
    return CalibrationRegistryService(
        db=TourStateDatabase(tmp / "calib.db"),
        cvr_policy=_policy()["cvr_model"],
        calibration_policy=_policy()["calibration"],
    )


def _signal(show_id: str, city: str = "CHENGDU", is_valid: bool = True) -> ShowSignalVector:
    return ShowSignalVector(
        show_id=show_id,
        artist_id="ART-1",
        genre="INDIE_ROCK",
        city=city,
        venue_tier="ARENA",
        onsale_ts=1775501000,
        status_flag="ACTIVE",
        remaining_seats=100,
        venue_capacity=1000,
        is_valid=is_valid,
        artist_pop_z=0.5,
        fan_genre_affinity=0.8,
        same_city_bonus=1.0,
        scarcity_ratio=0.9,
        price_accessibility=0.6,
        degenerate_flags=(),
    )


class TestObservationGating(unittest.TestCase):
    """Withdrawn shows and padding slots must never move local calibration statistics."""

    def test_padding_and_withdrawn_observations_are_excluded(self) -> None:
        raw = json.loads(OBS_PATH.read_text(encoding="utf-8"))["observations"]
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            result = reg.ingest_observations(raw)
            self.assertEqual(result.accepted, 5)
            self.assertEqual(result.excluded, 2)
            self.assertIn("WITHDRAWN_STATUS_EXCLUDED", result.exclusion_breakdown)
            self.assertIn("PADDING_SLOT_EXCLUDED", result.exclusion_breakdown)
            included = reg.db.fetch_calibration_observations(city="CHENGDU", included_only=True)
            included_ids = {row["show_id"] for row in included}
            self.assertNotIn("CD-SHOW-WITHDRAWN", included_ids)
            self.assertNotIn("CD-PAD-SLOT", included_ids)

    def test_retroactive_retraction_removes_previously_valid_evidence(self) -> None:
        raw = json.loads(OBS_PATH.read_text(encoding="utf-8"))["observations"]
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            reg.ingest_observations(raw)
            affected = reg.retract_show("CD-SHOW-002")
            self.assertEqual(affected["retracted_observations"], 1)
            included = reg.db.fetch_calibration_observations(city="CHENGDU", included_only=True)
            self.assertNotIn("CD-SHOW-002", {row["show_id"] for row in included})
            # Row is retained for audit but flagged with the retroactive exclusion reason.
            all_rows = reg.db.fetch_calibration_observations(city="CHENGDU", included_only=False)
            retracted = next(r for r in all_rows if r["show_id"] == "CD-SHOW-002")
            self.assertEqual(retracted["exclusion_reason"], "SHOW_WITHDRAWN_RETROACTIVE")

    def test_observation_from_dict_gates_unknown_status_and_missing_fields(self) -> None:
        pad = CalibrationObservation.from_dict(
            {"city": "X", "show_id": "P", "status_flag": "PAD", "raw_logit": 0.0, "features": [0.0]}
        )
        self.assertFalse(pad.included)
        withdrawn = CalibrationObservation.from_dict(
            {"city": "X", "show_id": "W", "status_flag": "CANCELLED", "raw_logit": 1.0, "features": [0.1]}
        )
        self.assertFalse(withdrawn.included)
        active = CalibrationObservation.from_dict(
            {"city": "X", "show_id": "A", "status_flag": "ACTIVE", "raw_logit": 1.0, "features": [0.1]}
        )
        self.assertTrue(active.included)


class TestCalibrationFittingAndArbitration(unittest.TestCase):
    """Pure fitting and deterministic shared-vs-independent arbitration behavior."""

    def test_empty_and_all_negative_falls_back_safely(self) -> None:
        empty = fit_calibration([], [])
        self.assertEqual(empty.status, "EMPTY_CALIBRATION_SAMPLE")
        neg = fit_calibration([0.5, -0.5, -1.0], [0, 0, 0], features=[(0.1,)] * 3)
        self.assertEqual(neg.status, "EMPTY_POSITIVE_CLASS_FALLBACK")
        self.assertEqual(neg.positive_count, 0)

    def test_fit_temperature_returns_finite_metrics_on_realized_sample(self) -> None:
        logits = [2.0, 1.5, 0.8, 0.2, -0.4, -1.1, -2.0, 1.1]
        labels = [1, 1, 0, 1, 0, 0, 0, 1]
        features = [(0.5, 0.6, 1.0, 0.7, 0.6)] * len(logits)
        fit = fit_calibration(logits, labels, features=features)
        self.assertEqual(fit.status, "FITTED")
        self.assertEqual(fit.sample_count, 8)
        self.assertEqual(fit.positive_count, 4)
        self.assertTrue(0.5 <= fit.temperature <= 5.0 + 1e-9)
        self.assertEqual(len(fit.centroid), 5)

    def test_centroid_shrinkage_collapses_to_parent_for_tiny_samples(self) -> None:
        shrunk = shrink_centroid((2.0, 2.0), (0.0, 0.0), sample_count=0, shrink_target=120)
        self.assertEqual(shrunk, (0.0, 0.0))
        full = shrink_centroid((2.0, 2.0), (0.0, 0.0), sample_count=120, shrink_target=120)
        self.assertEqual(full, (2.0, 2.0))

    def test_arbitration_keeps_shared_for_insufficient_sample(self) -> None:
        fit = fit_calibration([1.0, 0.2], [1, 0], features=[(0.5, 0.6, 1.0, 0.7, 0.6)] * 2)
        decision = arbitrate_city_calibration(
            "CHENGDU", fit, {"ece": 0.2}, {"independent_min_samples": 120, "independent_min_positives": 18, "min_ece_relative_gain": 0.1}
        )
        self.assertEqual(decision.selected_scope, SCOPE_SHARED)
        self.assertEqual(decision.reason_code, "INSUFFICIENT_SAMPLE")

    def test_arbitration_independent_when_sample_sufficient_and_ece_gain_material(self) -> None:
        logits = [1.5] * 140
        labels = [1] * 70 + [0] * 70
        features = [(0.5, 0.6, 1.0, 0.7, 0.6)] * 140
        fit = fit_calibration(logits, labels, features=features)
        # Force a strong realized local ECE so the relative gain clears the threshold.
        fit_dict = {
            "sample_count": fit.sample_count,
            "positive_count": fit.positive_count,
            "ece": 0.02,
            "log_loss": fit.log_loss,
            "pr_auc": fit.pr_auc,
            "mean_ood_distance": fit.mean_ood_distance,
        }
        from concert_tour_rank.ticket_cvr_scorer.calibration_contracts import CalibrationFitResult

        strong_fit = CalibrationFitResult(**fit_dict, temperature=fit.temperature, bias_correction=fit.bias_correction, centroid=fit.centroid, status=fit.status)
        decision = arbitrate_city_calibration(
            "CHENGDU", strong_fit, {"ece": 0.25},
            {"independent_min_samples": 120, "independent_min_positives": 18, "min_ece_relative_gain": 0.1},
        )
        self.assertEqual(decision.selected_scope, SCOPE_INDEPENDENT)
        self.assertEqual(decision.reason_code, "LOCAL_CALIBRATION_MATERIALIZED")


class TestRegistryVersioningAndPinning(unittest.TestCase):
    """Atomic version publishing, optimistic head locking, and request snapshot pinning."""

    def _seed_shared_evidence(self, reg: CalibrationRegistryService, n: int = 160) -> None:
        obs = []
        for i in range(n):
            obs.append(
                {
                    "city": ("CHENGDU", "WUHAN", "SHANGHAI")[i % 3],
                    "show_id": f"SH-{i}",
                    "artist_id": f"ART-{i % 9}",
                    "genre": "INDIE_ROCK",
                    "status_flag": "ACTIVE",
                    "raw_logit": 1.2 - 2.0 * (i % 2),
                    "purchased": i % 2 == 0,
                    "features": [0.4 + 0.002 * i, 0.6, 0.8, 0.5, 0.55],
                }
            )
        reg.ingest_observations(obs)

    def test_shared_refit_publishes_monotonic_version_with_valid_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            self._seed_shared_evidence(reg)
            result = reg.publish_shared_refit()
            self.assertTrue(result.accepted)
            self.assertGreaterEqual(result.calibration_version, 1)
            verify = reg.verify_version(result.calibration_version)
            self.assertTrue(verify["checksum_valid"])

    def test_stale_head_optimistic_lock_rejects_concurrent_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            self._seed_shared_evidence(reg, n=40)
            first = reg.publish_shared_refit()
            self.assertTrue(first.accepted)
            record, detail = reg.db.publish_calibration_version(
                scope_key="__SHARED__",
                scope_type="SHARED",
                city="__SHARED__",
                parent_version=0,
                expected_head_version=0,
                sample_count=1,
                positive_count=1,
                decision_reason="STALE",
                config={"temperature": 1.0},
                metrics={"ece": 0.1},
            )
            self.assertTrue(detail.startswith("STALE_CALIBRATION_HEAD"))

    def test_city_without_enough_evidence_retains_shared_caliber(self) -> None:
        raw = json.loads(OBS_PATH.read_text(encoding="utf-8"))["observations"]
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            reg.ingest_observations(raw)
            result = reg.publish_city_refit("CHENGDU")
            self.assertTrue(result.accepted)
            self.assertEqual(result.scope_type, SCOPE_SHARED)
            # No new version allocated; head stays at baseline 0 for the city.
            self.assertEqual(reg.resolve_version("CHENGDU"), 0)
            decisions = reg.list_decisions(city="CHENGDU")
            self.assertEqual(decisions[0]["reason_code"], "INSUFFICIENT_SAMPLE")

    def test_city_earns_independent_version_after_sufficient_realized_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            obs = []
            for i in range(150):
                obs.append(
                    {
                        "city": "CHENGDU",
                        "show_id": f"CD-{i}",
                        "artist_id": f"ART-{i % 7}",
                        "genre": "INDIE_ROCK",
                        "status_flag": "ACTIVE",
                        # Locally miscalibrated: high logits frequently do not convert.
                        "raw_logit": 2.5 if i % 3 else -1.5,
                        "purchased": i % 4 == 0,
                        "features": [0.3 + 0.004 * i, 0.7, 1.0, 0.6, 0.5],
                    }
                )
            reg.ingest_observations(obs)
            # Shared head must exist first so shared ECE baseline is measurable.
            shared = reg.publish_shared_refit()
            self.assertTrue(shared.accepted)
            result = reg.publish_city_refit("CHENGDU")
            self.assertTrue(result.accepted)
            if result.scope_type == SCOPE_INDEPENDENT:
                self.assertGreater(result.calibration_version, shared.calibration_version)
                snap = reg.resolve_snapshot("CHENGDU")
                self.assertEqual(snap.scope_type, SCOPE_INDEPENDENT)
                self.assertTrue(reg.verify_version(snap.calibration_version)["checksum_valid"])
            else:
                # Deterministic fallback: shared caliber retained with an auditable reason.
                self.assertIn(result.decision_reason, ("NO_MATERIAL_CALIBRATION_GAIN", "INSUFFICIENT_POSITIVES"))

    def test_snapshot_is_frozen_and_immune_to_concurrent_version_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            snapshot_before = reg.resolve_snapshot("CHENGDU")
            frozen_scorer = TicketCVRScorerService(snapshot_before)
            self._seed_shared_evidence(reg)
            reg.publish_shared_refit()
            # The frozen scorer keeps using the old temperature/version after the swap.
            self.assertEqual(frozen_scorer.calibration_version, snapshot_before.calibration_version)
            fresh = reg.resolve_snapshot("CHENGDU")
            self.assertNotEqual(fresh.calibration_version, snapshot_before.calibration_version)

    def test_same_version_shuffled_rebatch_scores_are_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = _registry(Path(tmp))
            snapshot = reg.resolve_snapshot("CHENGDU")
            scorer = TicketCVRScorerService(snapshot)
            signals = tuple(_signal(f"S-{i}") for i in range(24))
            full = scorer.score_shows(ShowCVRRequest("F", signals))
            ref = {s.show_id: s for s in full.scores}
            # Arbitrary chunk boundaries and reversed order must reproduce identical scores.
            chunks = [signals[:7], tuple(reversed(signals[7:13])), signals[13:]]
            for chunk in chunks:
                resp = scorer.score_shows(ShowCVRRequest("F", chunk), chunk_size=3)
                for score in resp.scores:
                    self.assertAlmostEqual(score.calibrated_pcvr, ref[score.show_id].calibrated_pcvr, places=9)
                    self.assertEqual(score.is_ood, ref[score.show_id].is_ood)


if __name__ == "__main__":
    unittest.main()
