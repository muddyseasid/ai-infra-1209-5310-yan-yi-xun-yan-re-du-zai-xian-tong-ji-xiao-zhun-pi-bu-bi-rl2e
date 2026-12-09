"""Tests for streaming chunked scoring, venue leaderboard caliber, and concurrent version pinning."""

from __future__ import annotations

import tempfile
import threading
import unittest
from dataclasses import asdict
from pathlib import Path

from concert_tour_rank.cli import TourRankingCoordinator, run_benchmark, run_fuzz, run_fault_replay
from concert_tour_rank.genre_window_mixer.contracts import RankedTourSlot
from concert_tour_rank.show_signal_builder.contracts import ShowSignalVector
from concert_tour_rank.ticket_cvr_scorer import ShowCVRRequest, TicketCVRScorerService
from concert_tour_rank.tour_rank_chronicle import build_venue_leaderboard
from concert_tour_rank.tour_rank_chronicle.venue_leaderboard import VenueLeaderboardEntry
from concert_tour_rank.ticket_cvr_scorer.contracts import ShowCVRScore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs/rank_policy.json"
CANDIDATES_PATH = PROJECT_ROOT / "sample_data" / "tour_candidates.json"
DEGRADED_PATH = PROJECT_ROOT / "sample_data" / "degraded_tour_cases.json"


def _signal(show_id: str, is_valid: bool = True) -> ShowSignalVector:
    return ShowSignalVector(
        show_id=show_id,
        artist_id=f"ART-{show_id}",
        genre="INDIE_ROCK",
        city="SHANGHAI",
        venue_tier=("ARENA", "STADIUM", "LIVEHOUSE")[hash(show_id) % 3],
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


class TestStreamingScoring(unittest.TestCase):
    """Chunked streaming must bound memory without altering any per-item score."""

    def test_chunked_streaming_matches_full_batch_exactly(self) -> None:
        scorer = TicketCVRScorerService()
        signals = tuple(_signal(f"S-{i}") for i in range(50)) + (_signal("PAD", is_valid=False),)
        full = scorer.score_shows(ShowCVRRequest("F", signals))
        for chunk_size in (1, 7, 16, 64):
            chunked = list(scorer.iter_scores(ShowCVRRequest("F", signals), chunk_size=chunk_size))
            self.assertEqual(len(chunked), len(full.scores))
            for a, b in zip(chunked, full.scores):
                self.assertEqual(a.show_id, b.show_id)
                self.assertAlmostEqual(a.calibrated_pcvr, b.calibrated_pcvr, places=12)
                self.assertEqual(a.confidence_status, b.confidence_status)

    def test_iter_scores_is_lazy_and_preserves_padding_mask(self) -> None:
        scorer = TicketCVRScorerService()
        signals = (_signal("OK"), _signal("PAD", is_valid=False))
        iterator = scorer.iter_scores(ShowCVRRequest("F", signals), chunk_size=1)
        first = next(iterator)
        self.assertTrue(first.is_valid)
        second = next(iterator)
        self.assertFalse(second.is_valid)
        self.assertEqual(second.confidence_status, "MASKED_PAD")

    def test_benchmark_and_fuzz_cli_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coord = TourRankingCoordinator(Path(tmp) / "bench.db", POLICY_PATH)
            bench = run_benchmark(coord, shows=512, chunk_size=64, repeat=2)
            self.assertEqual(bench["valid_shows"] + bench["masked_pad_shows"], 512)
            self.assertIn("latency_seconds_avg", bench["streaming_chunked"])
            fuzz = run_fuzz(coord, rounds=50, seed=7)
            self.assertEqual(fuzz["status"], "INVARIANT_HOLD")
            self.assertLessEqual(fuzz["max_abs_delta"], 1e-9)

    def test_fault_replay_excludes_pad_and_retracts_withdrawn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coord = TourRankingCoordinator(Path(tmp) / "fault.db", POLICY_PATH)
            report = run_fault_replay(coord, DEGRADED_PATH)
            self.assertGreaterEqual(report["ingest"]["excluded"], 1)
            self.assertIn("SHOW-PAD-REPLAY", report["excluded_show_ids_present"])
            self.assertTrue(report["stale_publish_rejected"])


class TestVenueLeaderboard(unittest.TestCase):
    """Leaderboard aggregates under one calibration version and stays deterministic."""

    def _cvr(self, sid: str, tier: str, pcvr: float, is_ood: bool = False) -> ShowCVRScore:
        return ShowCVRScore(
            sid, f"ART-{sid}", "INDIE_ROCK", tier, 1775501000, "ACTIVE",
            0.5, 0.6, 0.0 if is_ood else pcvr, 5.0 if is_ood else 1.0,
            is_ood, True, "OOD_REJECTED" if is_ood else "CALIBRATED_OK",
        )

    def _slot(self, idx: int, sid: str, tier: str, score: float) -> RankedTourSlot:
        return RankedTourSlot(idx, sid, f"ART-{sid}", "INDIE_ROCK", tier, score, "STANDARD", "STRICT")

    def test_leaderboard_aggregates_tiers_and_carries_calibration_version(self) -> None:
        cvrs = (
            self._cvr("S1", "ARENA", 0.80),
            self._cvr("S2", "ARENA", 0.60),
            self._cvr("S3", "STADIUM", 0.55),
            self._cvr("S4", "LIVEHOUSE", 0.40),
            self._cvr("SOOD", "ARENA", 0.99, is_ood=True),
        )
        slots = (
            self._slot(1, "S1", "ARENA", 0.8),
            self._slot(2, "S3", "STADIUM", 0.55),
            self._slot(3, "S2", "ARENA", 0.6),
        )
        board = build_venue_leaderboard(
            cvrs, slots, calibration_version=7,
            remaining_seats_by_show={"S1": 100, "S2": 50, "S3": 200, "S4": 10, "SOOD": 0},
            purchase_count_by_show={"S1": 12, "S2": 3, "S3": 5},
        )
        self.assertEqual(board.calibration_version, 7)
        by_tier = {e.venue_tier: e for e in board.entries}
        self.assertEqual(by_tier["ARENA"].show_count, 3)
        self.assertEqual(by_tier["ARENA"].ood_count, 1)
        # Mean is over valid (non-OOD) calibrated scores only: (0.80 + 0.60) / 2.
        self.assertAlmostEqual(by_tier["ARENA"].mean_calibrated_pcvr, 0.70, places=6)
        self.assertEqual(by_tier["ARENA"].realized_purchase_count, 15)
        self.assertEqual(by_tier["ARENA"].ranked_show_count, 2)
        # Deterministic ordering: realized orders desc.
        self.assertEqual(board.entries[0].venue_tier, "ARENA")
        self.assertTrue(all(isinstance(e, VenueLeaderboardEntry) for e in board.entries))

    def test_leaderboard_is_deterministic_across_repeated_builds(self) -> None:
        cvrs = (self._cvr("S1", "ARENA", 0.7), self._cvr("S2", "STADIUM", 0.7))
        slots = (self._slot(1, "S1", "ARENA", 0.7), self._slot(2, "S2", "STADIUM", 0.7))
        b1 = asdict(build_venue_leaderboard(cvrs, slots, calibration_version=3))
        b2 = asdict(build_venue_leaderboard(cvrs, slots, calibration_version=3))
        self.assertEqual(b1, b2)


class TestConcurrentVersionSwapCaliber(unittest.TestCase):
    """Concurrent calibration publish must not mix versions inside one rank request."""

    def test_rank_request_uses_one_calibration_version_end_to_end(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            coord = TourRankingCoordinator(Path(tmp) / "conc.db", POLICY_PATH)
            cand = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8"))
            result = coord.rank_tour_feed(
                cand["fan_profile"], cand["candidates"], int(cand["request_ts"])
            )
            version = result["calibration_version"]
            # Scoring response, mixer feed, venue leaderboard, and chronicle share one caliber.
            self.assertEqual(result["ranked_feed"]["quota_version"], result["quota_plan"]["quota_version"])
            self.assertEqual(result["venue_leaderboard"]["calibration_version"], version)
            self.assertEqual(result["chronicle"]["calibration_version"], version)
            self.assertEqual(result["chronicle"]["calibration_checksum"], result["calibration_checksum"])
            self.assertEqual(result["chronicle"]["status"], "VERIFIED")

    def test_concurrent_publishers_preserve_request_internal_consistency(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            coord = TourRankingCoordinator(Path(tmp) / "conc2.db", POLICY_PATH)
            cand = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8"))
            # Seed enough evidence for shared refits.
            obs = [
                {
                    "city": ("SHANGHAI", "CHENGDU", "WUHAN")[i % 3],
                    "show_id": f"OBS-{i}",
                    "artist_id": f"ART-{i % 5}",
                    "genre": "INDIE_ROCK",
                    "status_flag": "ACTIVE",
                    "raw_logit": 1.0 - 2.0 * (i % 2),
                    "purchased": i % 2 == 0,
                    "features": [0.4, 0.6, 0.8, 0.5, 0.55],
                }
                for i in range(160)
            ]
            coord.calibration_registry.ingest_observations(obs)
            errors: list[AssertionError] = []

            def publish_loop() -> None:
                for _ in range(5):
                    try:
                        coord.calibration_registry.publish_shared_refit()
                    except Exception as exc:  # pragma: no cover - defensive
                        errors.append(exc)

            def rank_loop() -> None:
                for _ in range(10):
                    res = coord.rank_tour_feed(
                        cand["fan_profile"], cand["candidates"], int(cand["request_ts"])
                    )
                    v = res["calibration_version"]
                    assert res["venue_leaderboard"]["calibration_version"] == v
                    assert res["chronicle"]["calibration_version"] == v
                    assert res["chronicle"]["calibration_checksum"] == res["calibration_checksum"]

            t1 = threading.Thread(target=publish_loop)
            t2 = threading.Thread(target=rank_loop)
            t1.start()
            t2.start()
            t1.join(timeout=20)
            t2.join(timeout=20)
            self.assertFalse(errors)
            # Chronicle checksum remains independently verifiable after concurrent writes.
            latest = coord.chronicle.recent_chronicles(limit=1)[0]
            verification = coord.chronicle.verify_chronicle(latest["chronicle_id"])
            self.assertTrue(verification["checksum_valid"])


if __name__ == "__main__":
    unittest.main()
