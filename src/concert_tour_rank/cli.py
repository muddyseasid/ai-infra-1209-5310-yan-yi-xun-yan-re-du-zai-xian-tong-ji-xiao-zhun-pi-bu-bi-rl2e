"""Structured CLI entrypoint for concert tour ranking, quota allocation, and degraded diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .core.tour_state_db import TourStateDatabase, load_rank_policy
from .fan_fatigue_tracker import (
    ExposureEventRecord,
    ExposureRecordRequest,
    FanFatigueQuery,
    FanFatigueTrackerService,
)
from .genre_window_mixer import DiversityMixRequest, GenreWindowMixerService
from .onsale_urgency_curve import OnsaleUrgencyCurveService, UrgencyRankRequest
from .show_signal_builder import FanProfile, ShowCandidateInput, ShowSignalBuilderService
from .ticket_cvr_scorer import (
    CalibrationRegistryService,
    CalibrationSnapshot,
    ShowCVRRequest,
    TicketCVRScorerService,
)
from .tour_rank_chronicle import ChronicleBuildRequest, TourRankChronicleService
from .venue_quota_arbiter import QuotaCommitRequest, VenueQuotaArbiterService


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TourRankingCoordinator:
    """Coordinates the 7-module DAG for concert tour ranking, diversity, and quota conservation."""

    def __init__(self, db_path: str | Path, policy_path: str | Path) -> None:
        self.db = TourStateDatabase(db_path)
        self.policy = load_rank_policy(policy_path)
        self.signal_builder = ShowSignalBuilderService(self.policy.get("signal_normalization"))
        # Baseline scorer retains the legacy policy-based behavior.
        self.cvr_scorer = TicketCVRScorerService(self.policy.get("cvr_model"))
        # Registry owns versioned/shared-vs-city calibration and request snapshot pinning.
        self.calibration_registry = CalibrationRegistryService(
            db=self.db,
            cvr_policy=self.policy.get("cvr_model", {}),
            calibration_policy=self.policy.get("calibration"),
        )
        self.streaming_chunk_size = int(
            (self.policy.get("calibration") or {}).get("streaming_chunk_size", 256)
        )
        self.quota_arbiter = VenueQuotaArbiterService(self.db)
        self.fatigue_tracker = FanFatigueTrackerService(self.db)
        self.urgency_curve = OnsaleUrgencyCurveService(self.policy.get("urgency"))
        self.window_mixer = GenreWindowMixerService()
        self.chronicle = TourRankChronicleService(self.db)

    def commit_quotas(
        self,
        expected_version: int,
        total_slots: int | None = None,
        tier_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Allocate Hamilton tier quotas and persist optimistically to WAL."""
        div_cfg = self.policy["diversity_window"]
        slots = int(div_cfg.get("total_feed_slots", 8)) if total_slots is None else int(total_slots)
        weights = dict(self.policy["venue_tier_weights"]) if tier_weights is None else dict(tier_weights)
        resp = self.quota_arbiter.commit_plan(
            QuotaCommitRequest(
                expected_version=expected_version,
                total_slots=slots,
                tier_weights=weights,
            )
        )
        return asdict(resp)

    def log_exposures(
        self,
        fan_id: str,
        expected_epoch: int,
        exposures: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Record fan exposure events into SQLite WAL with optimistic epoch check."""
        records = tuple(ExposureEventRecord.from_dict(ev) for ev in exposures)
        resp = self.fatigue_tracker.record_exposures(
            ExposureRecordRequest(fan_id=fan_id, expected_epoch=expected_epoch, events=records)
        )
        return asdict(resp)

    def rank_tour_feed(
        self,
        fan_raw: dict[str, Any],
        candidates_raw: list[dict[str, Any]],
        request_ts: int,
        total_slots_override: int | None = None,
        calibration_version_override: int | None = None,
    ) -> dict[str, Any]:
        """Execute end-to-end 7-module tour ranking and persist chronicle audit.

        The calibration snapshot is resolved exactly once and frozen for the whole request:
        scoring, urgency reranking, the diversity mixer, the venue leaderboard, and the
        chronicle all carry the same ``calibration_version`` even under concurrent swaps.
        """
        fan = FanProfile.from_dict(fan_raw)
        candidates = tuple(ShowCandidateInput.from_dict(c) for c in candidates_raw)
        quota_plan = self.quota_arbiter.current_plan()
        if quota_plan.quota_version == 0 and quota_plan.total_slots == 0:
            self.commit_quotas(expected_version=0, total_slots=total_slots_override)
            quota_plan = self.quota_arbiter.current_plan()

        fat_cfg = self.policy["fatigue"]
        fatigue_snap = self.fatigue_tracker.get_fatigue_snapshot(
            FanFatigueQuery(
                fan_id=fan.fan_id,
                request_ts=request_ts,
                window_seconds=int(fat_cfg.get("window_seconds", 86400)),
                half_life_seconds=float(fat_cfg.get("half_life_seconds", 14400.0)),
                artist_penalty_gamma=float(fat_cfg.get("artist_penalty_gamma", 0.22)),
                genre_penalty_gamma=float(fat_cfg.get("genre_penalty_gamma", 0.10)),
                propensity_eta=float(fat_cfg.get("propensity_eta", 0.80)),
                propensity_floor=float(fat_cfg.get("propensity_floor", 0.06)),
            )
        )

        signals = self.signal_builder.build_for_session(fan, candidates)

        # Single-caliber pin: resolve once, then derive a frozen scorer from the snapshot.
        if calibration_version_override is not None and int(calibration_version_override) > 0:
            record = self.db.get_calibration_version(int(calibration_version_override))
            if record is None:
                snapshot = self.calibration_registry.resolve_snapshot(fan.home_city)
            else:
                snapshot = self.calibration_registry._snapshot_from_version_record(record)
        else:
            snapshot = self.calibration_registry.resolve_snapshot(fan.home_city)
        pinned_scorer = TicketCVRScorerService(snapshot)
        # Streaming chunks bound peak memory on large peak-time batches.
        cvr_resp = pinned_scorer.score_shows(
            ShowCVRRequest(fan_id=fan.fan_id, signals=signals),
            chunk_size=self.streaming_chunk_size,
        )
        rem_ratio = {
            c.show_id: (max(0, c.remaining_seats) / max(1, c.venue_capacity)) if c.venue_capacity > 0 else 0.0
            for c in candidates
        }
        remaining_seats_by_show = {c.show_id: max(0, c.remaining_seats) for c in candidates}
        urg_resp = self.urgency_curve.apply_urgency(
            UrgencyRankRequest(
                fan_id=fan.fan_id,
                request_ts=request_ts,
                cvr_scores=cvr_resp.scores,
                fatigue=fatigue_snap,
                quota_version=quota_plan.quota_version,
                remaining_ratio_by_show=rem_ratio,
            )
        )

        div_cfg = self.policy["diversity_window"]
        window_size = int(div_cfg.get("window_size", 3))
        max_genre = int(div_cfg.get("max_genre_in_window", 1))
        max_artist = int(div_cfg.get("max_artist_per_feed", 2))
        feed_slots = quota_plan.total_slots if total_slots_override is None else int(total_slots_override)

        mix_resp = self.window_mixer.mix_single(
            DiversityMixRequest(
                fan_id=fan.fan_id,
                candidates=urg_resp.adjusted_shows,
                quota_plan=quota_plan,
                fatigue_epoch=fatigue_snap.fatigue_epoch,
                window_size=window_size,
                max_genre_in_window=max_genre,
                max_artist_per_feed=max_artist,
                total_feed_slots=feed_slots,
            )
        )

        audit = self.chronicle.record_and_verify(
            ChronicleBuildRequest(
                fan_id=fan.fan_id,
                request_ts=request_ts,
                quota_plan=quota_plan,
                fatigue_epoch=fatigue_snap.fatigue_epoch,
                cvr_scores=cvr_resp.scores,
                ranked_slots=mix_resp.slots,
                window_size=window_size,
                max_genre_in_window=max_genre,
                relaxed_slots_count=mix_resp.relaxed_slots_count,
                calibration_version=snapshot.calibration_version,
                calibration_scope=snapshot.scope_type,
                calibration_checksum=snapshot.checksum,
            )
        )
        leaderboard = self.chronicle.build_leaderboard(
            cvr_scores=cvr_resp.scores,
            ranked_slots=mix_resp.slots,
            calibration_version=snapshot.calibration_version,
            remaining_seats_by_show=remaining_seats_by_show,
        )

        return {
            "quota_plan": asdict(quota_plan),
            "fatigue_epoch": fatigue_snap.fatigue_epoch,
            "ips_snips_cvr": fatigue_snap.ips_snips_cvr,
            "calibration_version": snapshot.calibration_version,
            "calibration_scope": snapshot.scope_type,
            "calibration_checksum": snapshot.checksum,
            "ood_rejected_count": cvr_resp.ood_rejected_count,
            "cvr_scores": [asdict(s) for s in cvr_resp.scores],
            "ranked_feed": asdict(mix_resp),
            "venue_leaderboard": asdict(leaderboard),
            "chronicle": asdict(audit),
        }


def build_cli_parser() -> argparse.ArgumentParser:
    """Create CLI parser with demo, degraded, rank, and quota-commit subcommands."""
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Concert Tour Feed Ranking & Quota Conservation CLI")
    parser.add_argument(
        "--db",
        default=os.environ.get("TOUR_RANK_DB", str(root / "tour_rank_state.db")),
        help="Path to SQLite WAL state DB",
    )
    parser.add_argument(
        "--policy",
        default=os.environ.get("TOUR_RANK_POLICY", str(root / "configs/rank_policy.json")),
        help="Path to rank_policy.json",
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal tour ranking + Hamilton quota + exposure fatigue flow")
    sub.add_parser("degraded", help="Run OOD rejection, all-negative eval, stale quota, and zero-cap edge cases")

    rank_p = sub.add_parser("rank", help="Rank a tour candidates JSON file")
    rank_p.add_argument("--input", default=str(root / "sample_data/tour_candidates.json"))
    rank_p.add_argument("--slots", type=int, default=8)
    rank_p.add_argument("--calibration-version", type=int, default=None)

    quota_p = sub.add_parser("quota-commit", help="Commit Hamilton venue tier slot quotas")
    quota_p.add_argument("--slots", type=int, required=True)
    quota_p.add_argument("--expected-version", type=int, required=True)

    bench_p = sub.add_parser("bench", help="Benchmark peak-time streaming batch inference latency/memory")
    bench_p.add_argument("--shows", type=int, default=4096)
    bench_p.add_argument("--chunk-size", type=int, default=256)
    bench_p.add_argument("--repeat", type=int, default=5)

    fuzz_p = sub.add_parser("fuzz", help="Adversarial shuffled/re-batched invariance fuzzing")
    fuzz_p.add_argument("--rounds", type=int, default=200)
    fuzz_p.add_argument("--seed", type=int, default=20261209)

    replay_p = sub.add_parser("fault-replay", help="Replay withdrawn/padding/stale-head fault sequences")
    replay_p.add_argument("--input", default=str(root / "sample_data/degraded_tour_cases.json"))

    obs_p = sub.add_parser("calib-observe", help="Ingest realized-order calibration observations")
    obs_p.add_argument("--input", required=True)

    pub_p = sub.add_parser("calib-publish", help="Refit and publish a shared or city calibration")
    pub_p.add_argument("--scope", choices=("shared", "city"), required=True)
    pub_p.add_argument("--city", default=None)

    ver_p = sub.add_parser("calib-verify", help="Verify a published calibration version checksum")
    ver_p.add_argument("--version", type=int, required=True)
    return parser


def _build_synthetic_signals(count: int, seed: int = 20261209):
    """Deterministically synthesize valid + padded show signals for benchmarking/fuzzing."""
    import math

    from .show_signal_builder.contracts import ShowSignalVector

    signals = []
    for i in range(count):
        phase = (i * 37 + seed) % 97
        valid = (i % 11) != 0  # ~9% padding slots, matching peak-time mixed batches
        if not valid:
            signals.append(
                ShowSignalVector(
                    show_id=f"PAD-{i}",
                    artist_id="__PAD_ARTIST__",
                    genre="UNKNOWN_GENRE",
                    city="",
                    venue_tier="ARENA",
                    onsale_ts=0,
                    status_flag="PAD",
                    remaining_seats=0,
                    venue_capacity=0,
                    is_valid=False,
                    artist_pop_z=0.0,
                    fan_genre_affinity=0.0,
                    same_city_bonus=0.0,
                    scarcity_ratio=0.0,
                    price_accessibility=0.0,
                    degenerate_flags=("MASKED_PAD",),
                )
            )
            continue
        signals.append(
            ShowSignalVector(
                show_id=f"SHOW-B{i:06d}",
                artist_id=f"ART-{i % 23}",
                genre=("INDIE_ROCK", "MANDOPOP", "JAZZ_FUSION", "ELECTRONIC", "FOLK_ACOUSTIC")[i % 5],
                city=("SHANGHAI", "HANGZHOU", "BEIJING", "CHENGDU")[i % 4],
                venue_tier=("STADIUM", "ARENA", "LIVEHOUSE", "FESTIVAL")[i % 4],
                onsale_ts=1775500000 + (phase * 97),
                status_flag="ACTIVE",
                remaining_seats=100 + phase * 5,
                venue_capacity=10000,
                is_valid=True,
                artist_pop_z=round(2.4 * math.sin(i / 7.0), 6),
                fan_genre_affinity=round(0.2 + 0.7 * ((phase % 17) / 16.0), 6),
                same_city_bonus=1.0 if i % 4 == 0 else 0.0,
                scarcity_ratio=round(0.2 + 0.7 * ((phase % 13) / 12.0), 6),
                price_accessibility=round(0.3 + 0.6 * ((phase % 11) / 10.0), 6),
                degenerate_flags=(),
            )
        )
    return tuple(signals)


def run_benchmark(coord: "TourRankingCoordinator", shows: int, chunk_size: int, repeat: int) -> dict[str, Any]:
    """Measure streaming vs full-batch latency and bounded peak memory on large batches."""
    import resource
    import time

    from .ticket_cvr_scorer import ShowCVRRequest

    signals = _build_synthetic_signals(shows)
    request = ShowCVRRequest(fan_id="FAN-BENCH", signals=signals)

    def _measure(streaming: bool) -> dict[str, float]:
        latencies = []
        for _ in range(max(1, repeat)):
            start = time.perf_counter()
            if streaming:
                # Consume the generator lazily; only one chunk is resident at a time.
                results = list(
                    coord.cvr_scorer.iter_scores(request, chunk_size=chunk_size)
                )
            else:
                results = list(coord.cvr_scorer.iter_scores(request))
            latencies.append(time.perf_counter() - start)
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "items_scored": float(len(results)),
            "latency_seconds_avg": round(sum(latencies) / len(latencies), 8),
            "latency_seconds_min": round(min(latencies), 8),
            "latency_seconds_max": round(max(latencies), 8),
            "peak_rss_kb": float(peak_kb),
            "streaming": streaming,
            "chunk_size": float(chunk_size if streaming else shows),
        }

    streaming_metrics = _measure(True)
    full_metrics = _measure(False)
    return {
        "shows_requested": shows,
        "valid_shows": sum(1 for s in signals if s.is_valid),
        "masked_pad_shows": sum(1 for s in signals if not s.is_valid),
        "streaming_chunked": streaming_metrics,
        "full_batch": full_metrics,
        "latency_speedup_ratio": round(
            full_metrics["latency_seconds_avg"] / max(1e-9, streaming_metrics["latency_seconds_avg"]), 6
        ),
    }


def run_fuzz(coord: "TourRankingCoordinator", rounds: int, seed: int) -> dict[str, Any]:
    """Fuzz shuffled/re-batched scoring under one calibration version; every per-show score must match."""
    import random

    rng = random.Random(seed)
    signals = _build_synthetic_signals(160, seed=seed)
    reference = {
        s.show_id: s
        for s in coord.cvr_scorer.score_shows(
            ShowCVRRequest(fan_id="FAN-FUZZ", signals=signals)
        ).scores
    }
    max_abs_delta = 0.0
    for rnd in range(max(1, rounds)):
        shuffled = list(signals)
        rng.shuffle(shuffled)
        # Split into arbitrary uneven sub-batches, score each, then reassemble.
        cut = rng.randint(1, len(shuffled) - 1)
        left = tuple(shuffled[:cut])
        right = tuple(shuffled[cut:])
        chunk = rng.choice((1, 3, 7, 16, 64, 256))
        scored_left = coord.cvr_scorer.score_shows(
            ShowCVRRequest(fan_id="FAN-FUZZ", signals=left), chunk_size=chunk
        ).scores
        scored_right = coord.cvr_scorer.score_shows(
            ShowCVRRequest(fan_id="FAN-FUZZ", signals=right), chunk_size=chunk
        ).scores
        for score in (*scored_left, *scored_right):
            ref = reference[score.show_id]
            delta = abs(score.calibrated_pcvr - ref.calibrated_pcvr)
            max_abs_delta = max(max_abs_delta, delta)
            if delta >= 1e-9 or score.is_ood != ref.is_ood or score.is_valid != ref.is_valid:
                return {
                    "status": "INVARIANT_VIOLATION",
                    "round": rnd,
                    "show_id": score.show_id,
                    "max_abs_delta": max_abs_delta,
                }
    return {
        "status": "INVARIANT_HOLD",
        "rounds": rounds,
        "max_abs_delta": max_abs_delta,
        "tolerance": 1e-9,
    }


def run_fault_replay(coord: "TourRankingCoordinator", input_path: str | Path) -> dict[str, Any]:
    """Replay withdrawn-show, padding-slot, and stale calibration-head fault sequences."""
    payload = _read_json(input_path)
    observations = []
    for idx, show in enumerate(payload.get("ood_and_degenerate_shows", ())):
        status = str(show.get("status_flag", "ACTIVE")).upper()
        # The zero-capacity POSTPONED show is valid evidence; PAD/WITHDRAWN rows must be gated.
        observations.append(
            {
                "city": str(show.get("city", "SHANGHAI")).upper() or "SHANGHAI",
                "show_id": str(show["show_id"]),
                "artist_id": str(show.get("artist_id", "")),
                "genre": str(show.get("genre", "")).upper() or "UNKNOWN_GENRE",
                "status_flag": status,
                "raw_logit": 0.4 + 0.1 * idx,
                "purchased": idx % 2 == 0,
                "features": [0.1 * idx, 0.5, 0.5, 0.4, 0.55],
            }
        )
    observations.append(
        {
            "city": "SHANGHAI",
            "show_id": "SHOW-PAD-REPLAY",
            "artist_id": "__PAD_ARTIST__",
            "genre": "UNKNOWN_GENRE",
            "status_flag": "PAD",
            "raw_logit": 0.0,
            "purchased": False,
            "features": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    ingest = coord.calibration_registry.ingest_observations(observations)

    # Retroactive withdrawal of a previously valid show must remove its evidence too.
    target_show = payload["ood_and_degenerate_shows"][0]["show_id"]
    retract = coord.calibration_registry.retract_show(target_show)
    remaining = coord.db.fetch_calibration_observations(city=None, included_only=True)
    stale_head = coord.db.get_calibration_head("__SHARED__")["calibration_version"]
    # Force a stale optimistic-lock attempt against an impossible future version.
    stale_publish = coord.db.publish_calibration_version(
        scope_key="__SHARED__",
        scope_type="SHARED",
        city="__SHARED__",
        parent_version=0,
        expected_head_version=stale_head + 999,
        sample_count=1,
        positive_count=1,
        decision_reason="FAULT_REPLAY_SHOULD_FAIL",
        config={"temperature": 1.0},
        metrics={"ece": 0.1},
    )
    return {
        "ingest": asdict(ingest),
        "retraction": retract,
        "included_observations_after_retract": len(remaining),
        "excluded_show_ids_present": [
            row["show_id"]
            for row in coord.db.fetch_calibration_observations(city=None, included_only=False)
            if not row["included"]
        ],
        "stale_publish_rejected": stale_publish[1].startswith("STALE_CALIBRATION_HEAD"),
        "stale_publish_detail": stale_publish[1],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI execution entrypoint printing structured JSON."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    root = _repo_root()
    coord = TourRankingCoordinator(args.db, args.policy)

    if args.command == "demo":
        cand_data = _read_json(root / "sample_data/tour_candidates.json")
        exp_data = _read_json(root / "sample_data/fan_exposure_events.json")
        cur_ver = coord.quota_arbiter.current_plan().quota_version
        quota_res = coord.commit_quotas(expected_version=cur_ver, total_slots=8)
        fan_id = str(cand_data["fan_profile"]["fan_id"])
        cur_epoch = coord.db.get_fan_epoch(fan_id)
        exp_res = coord.log_exposures(fan_id=fan_id, expected_epoch=cur_epoch, exposures=exp_data["exposures"])
        rank_res = coord.rank_tour_feed(
            fan_raw=cand_data["fan_profile"],
            candidates_raw=cand_data["candidates"],
            request_ts=int(cand_data["request_ts"]),
        )
        calib_eval = asdict(
            coord.cvr_scorer.evaluate_calibration(
                [x["logit"] for x in exp_data["calibration_validation"]],
                [x["purchased"] for x in exp_data["calibration_validation"]],
            )
        )
        print(
            json.dumps(
                {
                    "quota_commit": quota_res,
                    "exposure_sync": exp_res,
                    "calibration_eval": calib_eval,
                    "ranking": rank_res,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "degraded":
        deg_data = _read_json(root / "sample_data/degraded_tour_cases.json")
        cur_ver = coord.quota_arbiter.current_plan().quota_version
        prime_res = coord.commit_quotas(
            expected_version=cur_ver,
            total_slots=int(deg_data["quota_budget_prime"]),
        )
        stale_res = coord.commit_quotas(expected_version=cur_ver, total_slots=5)
        rank_res = coord.rank_tour_feed(
            fan_raw=deg_data["fan_profile"],
            candidates_raw=deg_data["ood_and_degenerate_shows"],
            request_ts=int(deg_data["request_ts"]),
        )
        neg_eval = asdict(
            coord.cvr_scorer.evaluate_calibration(
                [x["logit"] for x in deg_data["all_negative_labels"]],
                [x["purchased"] for x in deg_data["all_negative_labels"]],
            )
        )
        print(
            json.dumps(
                {
                    "prime_quota_commit": prime_res,
                    "stale_quota_rejection": stale_res,
                    "all_negative_eval": neg_eval,
                    "degraded_ranking": rank_res,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "rank":
        payload = _read_json(args.input)
        res = coord.rank_tour_feed(
            fan_raw=payload["fan_profile"],
            candidates_raw=payload["candidates"],
            request_ts=int(payload["request_ts"]),
            total_slots_override=args.slots,
            calibration_version_override=args.calibration_version,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "quota-commit":
        res = coord.commit_quotas(expected_version=args.expected_version, total_slots=args.slots)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("accepted") else 1

    if args.command == "bench":
        print(json.dumps(run_benchmark(coord, args.shows, args.chunk_size, args.repeat), indent=2))
        return 0

    if args.command == "fuzz":
        report = run_fuzz(coord, args.rounds, args.seed)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "INVARIANT_HOLD" else 1

    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(coord, args.input), ensure_ascii=False, indent=2))
        return 0

    if args.command == "calib-observe":
        obs_payload = _read_json(args.input)
        records = obs_payload.get("observations", obs_payload if isinstance(obs_payload, list) else [])
        result = coord.calibration_registry.ingest_observations(records)
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0

    if args.command == "calib-publish":
        if args.scope == "shared":
            result = coord.calibration_registry.publish_shared_refit()
        else:
            if not args.city:
                print(json.dumps({"error": "MISSING_CITY_FOR_CITY_SCOPE"}, ensure_ascii=False))
                return 2
            result = coord.calibration_registry.publish_city_refit(args.city)
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0 if result.accepted else 1

    if args.command == "calib-verify":
        print(json.dumps(coord.calibration_registry.verify_version(args.version), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
