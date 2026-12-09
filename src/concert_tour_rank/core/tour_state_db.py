"""SQLite WAL state persistence for venue quota epochs, fan exposure fatigue, and rank chronicles."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class RankPolicyError(RuntimeError):
    """Raised when rank policy configuration is missing or malformed."""


def canonical_digest(obj: Any) -> str:
    """Compute SHA-256 hex digest over deterministic JSON encoding."""
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_rank_policy(policy_path: str | Path) -> dict[str, Any]:
    """Read and validate concert tour ranking policy JSON."""
    path = Path(policy_path)
    if not path.is_file():
        raise RankPolicyError(f"Rank policy not found: {path}")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RankPolicyError(f"Failed parsing rank policy {path}: {exc}") from exc
    for key in ("cvr_model", "urgency", "diversity_window", "venue_tier_weights", "fatigue"):
        if key not in cfg:
            raise RankPolicyError(f"Rank policy missing section '{key}'")
    return cfg


class TourStateDatabase:
    """SQLite WAL database storing optimistic-locked quota plans, fatigue epochs, and rank chronicles."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._bootstrap_tables()

    @contextmanager
    def _open_conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
        finally:
            conn.close()

    def _bootstrap_tables(self) -> None:
        with self._open_conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS quota_policy_head (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    quota_version INTEGER NOT NULL,
                    total_slots INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    weights_json TEXT NOT NULL,
                    allocated_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fatigue_epoch_head (
                    fan_id TEXT PRIMARY KEY,
                    epoch INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fan_exposure_events (
                    event_id TEXT PRIMARY KEY,
                    fan_id TEXT NOT NULL,
                    show_id TEXT NOT NULL,
                    artist_id TEXT NOT NULL,
                    genre TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    exposed_ts INTEGER NOT NULL,
                    clicked INTEGER NOT NULL,
                    purchased INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_fan_exposures_lookup
                    ON fan_exposure_events (fan_id, exposed_ts);

                CREATE TABLE IF NOT EXISTS rank_chronicles (
                    chronicle_id TEXT PRIMARY KEY,
                    fan_id TEXT NOT NULL,
                    quota_version INTEGER NOT NULL,
                    fatigue_epoch INTEGER NOT NULL,
                    total_slots INTEGER NOT NULL,
                    quota_conserved INTEGER NOT NULL,
                    window_valid INTEGER NOT NULL,
                    checksum TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calibration_observations (
                    observation_id TEXT PRIMARY KEY,
                    city TEXT NOT NULL,
                    show_id TEXT NOT NULL,
                    artist_id TEXT NOT NULL,
                    genre TEXT NOT NULL,
                    status_flag TEXT NOT NULL,
                    raw_logit REAL NOT NULL,
                    purchased INTEGER NOT NULL,
                    feature_json TEXT NOT NULL,
                    included INTEGER NOT NULL,
                    exclusion_reason TEXT NOT NULL,
                    ingested_ts INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_calib_obs_lookup
                    ON calibration_observations (city, included, status_flag);

                CREATE TABLE IF NOT EXISTS calibration_versions (
                    calibration_version INTEGER PRIMARY KEY,
                    scope_type TEXT NOT NULL,
                    city TEXT NOT NULL,
                    parent_version INTEGER NOT NULL,
                    sample_count INTEGER NOT NULL,
                    positive_count INTEGER NOT NULL,
                    decision_reason TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    published_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calibration_head (
                    scope_key TEXT PRIMARY KEY,
                    calibration_version INTEGER NOT NULL,
                    updated_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS calibration_decisions (
                    decision_id TEXT PRIMARY KEY,
                    city TEXT NOT NULL,
                    calibration_version INTEGER NOT NULL,
                    scope_type TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    shared_metrics_json TEXT NOT NULL,
                    city_metrics_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    decided_ts INTEGER NOT NULL
                );
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO quota_policy_head (
                        id, quota_version, total_slots, updated_at, weights_json, allocated_json
                    ) VALUES (1, 0, 0, ?, '{}', '{}')
                    """,
                    (int(time.time()),),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO calibration_head (scope_key, calibration_version, updated_ts)
                    VALUES ('__SHARED__', 0, ?)
                    """,
                    (int(time.time()),),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def read_quota_state(self) -> dict[str, Any]:
        """Fetch current persisted venue quota version and allocation dictionary."""
        with self._open_conn() as conn:
            row = conn.execute(
                "SELECT quota_version, total_slots, updated_at, weights_json, allocated_json "
                "FROM quota_policy_head WHERE id = 1"
            ).fetchone()
            if row is None:
                return {"quota_version": 0, "total_slots": 0, "weights": {}, "allocated": {}}
            return {
                "quota_version": int(row["quota_version"]),
                "total_slots": int(row["total_slots"]),
                "updated_at": int(row["updated_at"]),
                "weights": json.loads(row["weights_json"]),
                "allocated": json.loads(row["allocated_json"]),
            }

    def commit_quota_allocation(
        self,
        expected_version: int,
        total_slots: int,
        weights: dict[str, float],
        allocated: dict[str, int],
        updated_at: int | None = None,
    ) -> tuple[bool, int, str]:
        """Optimistically commit Hamilton-allocated tier quotas into WAL."""
        ts = int(time.time()) if updated_at is None else int(updated_at)
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT quota_version FROM quota_policy_head WHERE id = 1"
                ).fetchone()
                cur_ver = int(row["quota_version"]) if row else 0
                if expected_version != cur_ver:
                    conn.execute("ROLLBACK")
                    return False, cur_ver, f"STALE_QUOTA_VERSION:expected={expected_version},actual={cur_ver}"
                next_ver = cur_ver + 1
                conn.execute(
                    """
                    UPDATE quota_policy_head
                    SET quota_version = ?, total_slots = ?, updated_at = ?, weights_json = ?, allocated_json = ?
                    WHERE id = 1
                    """,
                    (
                        next_ver,
                        int(total_slots),
                        ts,
                        json.dumps(weights, sort_keys=True),
                        json.dumps(allocated, sort_keys=True),
                    ),
                )
                conn.execute("COMMIT")
                return True, next_ver, "COMMITTED"
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_fan_epoch(self, fan_id: str) -> int:
        """Read current persisted exposure fatigue epoch for a fan."""
        with self._open_conn() as conn:
            row = conn.execute(
                "SELECT epoch FROM fatigue_epoch_head WHERE fan_id = ?",
                (fan_id,),
            ).fetchone()
            return int(row["epoch"]) if row else 0

    def record_fan_exposures(
        self,
        fan_id: str,
        expected_epoch: int,
        events: list[dict[str, Any]],
    ) -> tuple[bool, int, str]:
        """Append fan exposure logs with optimistic epoch check."""
        now_ts = int(time.time())
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT epoch FROM fatigue_epoch_head WHERE fan_id = ?",
                    (fan_id,),
                ).fetchone()
                cur_epoch = int(row["epoch"]) if row else 0
                if expected_epoch != cur_epoch:
                    conn.execute("ROLLBACK")
                    return False, cur_epoch, f"STALE_FATIGUE_EPOCH:expected={expected_epoch},actual={cur_epoch}"
                next_epoch = cur_epoch + 1
                for idx, ev in enumerate(events):
                    ev_id = str(
                        ev.get("event_id")
                        or canonical_digest({"fan": fan_id, "epoch": next_epoch, "idx": idx, "ev": ev})[:20]
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO fan_exposure_events (
                            event_id, fan_id, show_id, artist_id, genre, position, exposed_ts, clicked, purchased
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ev_id,
                            fan_id,
                            str(ev["show_id"]),
                            str(ev["artist_id"]),
                            str(ev["genre"]),
                            max(1, int(ev.get("position", 1))),
                            int(ev.get("exposed_ts", now_ts)),
                            1 if ev.get("clicked") else 0,
                            1 if ev.get("purchased") else 0,
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO fatigue_epoch_head (fan_id, epoch, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(fan_id) DO UPDATE SET epoch = excluded.epoch, updated_at = excluded.updated_at
                    """,
                    (fan_id, next_epoch, now_ts),
                )
                conn.execute("COMMIT")
                return True, next_epoch, "RECORDED"
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def fetch_fan_exposures(self, fan_id: str, since_ts: int) -> tuple[int, list[dict[str, Any]]]:
        """Fetch current fatigue epoch and recent exposure events >= since_ts."""
        with self._open_conn() as conn:
            row = conn.execute(
                "SELECT epoch FROM fatigue_epoch_head WHERE fan_id = ?",
                (fan_id,),
            ).fetchone()
            epoch = int(row["epoch"]) if row else 0
            rows = conn.execute(
                """
                SELECT event_id, fan_id, show_id, artist_id, genre, position, exposed_ts, clicked, purchased
                FROM fan_exposure_events
                WHERE fan_id = ? AND exposed_ts >= ?
                ORDER BY exposed_ts DESC, event_id ASC
                """,
                (fan_id, int(since_ts)),
            ).fetchall()
            return epoch, [dict(r) for r in rows]

    def save_chronicle(
        self,
        chronicle_id: str,
        fan_id: str,
        quota_version: int,
        fatigue_epoch: int,
        total_slots: int,
        quota_conserved: bool,
        window_valid: bool,
        checksum: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist final ranking chronicle and conservation audit result."""
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rank_chronicles (
                        chronicle_id, fan_id, quota_version, fatigue_epoch, total_slots,
                        quota_conserved, window_valid, checksum, payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chronicle_id,
                        fan_id,
                        int(quota_version),
                        int(fatigue_epoch),
                        int(total_slots),
                        1 if quota_conserved else 0,
                        1 if window_valid else 0,
                        checksum,
                        json.dumps(payload, sort_keys=True, ensure_ascii=False),
                        int(time.time()),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_chronicles(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent persisted ranking chronicles."""
        with self._open_conn() as conn:
            rows = conn.execute(
                """
                SELECT chronicle_id, fan_id, quota_version, fatigue_epoch, total_slots,
                       quota_conserved, window_valid, checksum, created_at
                FROM rank_chronicles
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Calibration observations: valid shows feed refits; withdrawn / pad
    # events are persisted but excluded and never alter local statistics.
    # ------------------------------------------------------------------
    def insert_calibration_observations(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        """Persist calibration observations idempotently, returning include/exclude counters."""
        included = 0
        excluded = 0
        now_ts = int(time.time())
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for idx, row in enumerate(rows):
                    obs_id = str(
                        row.get("observation_id")
                        or canonical_digest(
                            {
                                "city": row.get("city", ""),
                                "show_id": row.get("show_id", ""),
                                "idx": idx,
                                "logit": row.get("raw_logit", 0.0),
                            }
                        )[:24]
                    )
                    is_included = 1 if row.get("included") else 0
                    if is_included:
                        included += 1
                    else:
                        excluded += 1
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO calibration_observations (
                            observation_id, city, show_id, artist_id, genre, status_flag,
                            raw_logit, purchased, feature_json, included, exclusion_reason, ingested_ts
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            obs_id,
                            str(row["city"]).upper(),
                            str(row["show_id"]),
                            str(row.get("artist_id", "")),
                            str(row.get("genre", "")).upper(),
                            str(row.get("status_flag", "")).upper(),
                            float(row.get("raw_logit", 0.0)),
                            1 if row.get("purchased") else 0,
                            json.dumps(list(row.get("features", ())), sort_keys=True),
                            is_included,
                            str(row.get("exclusion_reason", "")),
                            int(row.get("ingested_ts", now_ts)),
                        ),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {"included": included, "excluded": excluded}

    def retract_show_observations(self, show_id: str) -> int:
        """Mark every observation for a withdrawn show excluded so it cannot affect refits."""
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE calibration_observations
                    SET included = 0, exclusion_reason = 'SHOW_WITHDRAWN_RETROACTIVE'
                    WHERE show_id = ? AND included = 1
                    """,
                    (str(show_id),),
                )
                affected = cur.rowcount
                conn.execute("COMMIT")
                return int(affected)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def fetch_calibration_observations(
        self,
        city: str | None = None,
        included_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch persisted calibration observations, optionally restricted to one city."""
        sql = (
            "SELECT observation_id, city, show_id, artist_id, genre, status_flag, raw_logit, "
            "purchased, feature_json, included, exclusion_reason, ingested_ts "
            "FROM calibration_observations WHERE 1=1"
        )
        params: list[Any] = []
        if city is not None:
            sql += " AND city = ?"
            params.append(str(city).upper())
        if included_only:
            sql += " AND included = 1"
        sql += " ORDER BY ingested_ts ASC, observation_id ASC"
        with self._open_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["features"] = tuple(json.loads(item.pop("feature_json")))
                out.append(item)
            return out

    # ------------------------------------------------------------------
    # Immutable calibration versions, per-scope heads, and decision ledger.
    # ------------------------------------------------------------------
    def get_calibration_head(self, scope_key: str) -> dict[str, Any]:
        """Read the active calibration version for a scope ('__SHARED__' or a city)."""
        with self._open_conn() as conn:
            row = conn.execute(
                "SELECT scope_key, calibration_version, updated_ts FROM calibration_head WHERE scope_key = ?",
                (str(scope_key),),
            ).fetchone()
            if row is None:
                return {"scope_key": str(scope_key), "calibration_version": 0, "updated_ts": 0}
            return dict(row)

    def list_calibration_heads(self) -> list[dict[str, Any]]:
        """List all active calibration scope heads."""
        with self._open_conn() as conn:
            rows = conn.execute(
                "SELECT scope_key, calibration_version, updated_ts FROM calibration_head ORDER BY scope_key ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_calibration_version(self, version: int) -> dict[str, Any] | None:
        """Fetch one immutable published calibration version record."""
        with self._open_conn() as conn:
            row = conn.execute(
                """
                SELECT calibration_version, scope_type, city, parent_version, sample_count,
                       positive_count, decision_reason, config_json, metrics_json, checksum, published_ts
                FROM calibration_versions WHERE calibration_version = ?
                """,
                (int(version),),
            ).fetchone()
            if row is None:
                return None
            record = dict(row)
            record["config"] = json.loads(record.pop("config_json"))
            record["metrics"] = json.loads(record.pop("metrics_json"))
            return record

    def publish_calibration_version(
        self,
        scope_key: str,
        scope_type: str,
        city: str,
        parent_version: int,
        expected_head_version: int,
        sample_count: int,
        positive_count: int,
        decision_reason: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """Atomically allocate a globally monotonic version and advance one scope head."""
        now_ts = int(time.time())
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                head = conn.execute(
                    "SELECT calibration_version FROM calibration_head WHERE scope_key = ?",
                    (str(scope_key),),
                ).fetchone()
                current_head = int(head["calibration_version"]) if head else 0
                if int(expected_head_version) != current_head:
                    conn.execute("ROLLBACK")
                    return (
                        {
                            "scope_key": str(scope_key),
                            "expected_head_version": int(expected_head_version),
                            "actual_head_version": current_head,
                        },
                        f"STALE_CALIBRATION_HEAD:expected={expected_head_version},actual={current_head}",
                    )
                last = conn.execute(
                    "SELECT COALESCE(MAX(calibration_version), 0) AS v FROM calibration_versions"
                ).fetchone()
                next_version = int(last["v"]) + 1
                config_json = json.dumps(config, sort_keys=True, ensure_ascii=False)
                metrics_json = json.dumps(metrics, sort_keys=True, ensure_ascii=False)
                checksum = canonical_digest(
                    {
                        "calibration_version": next_version,
                        "scope_type": scope_type,
                        "city": city,
                        "parent_version": int(parent_version),
                        "sample_count": int(sample_count),
                        "positive_count": int(positive_count),
                        "decision_reason": decision_reason,
                        "config": config,
                        "metrics": metrics,
                    }
                )
                conn.execute(
                    """
                    INSERT INTO calibration_versions (
                        calibration_version, scope_type, city, parent_version, sample_count,
                        positive_count, decision_reason, config_json, metrics_json, checksum, published_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        next_version,
                        str(scope_type),
                        str(city).upper(),
                        int(parent_version),
                        int(sample_count),
                        int(positive_count),
                        str(decision_reason),
                        config_json,
                        metrics_json,
                        checksum,
                        now_ts,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO calibration_head (scope_key, calibration_version, updated_ts)
                    VALUES (?, ?, ?)
                    ON CONFLICT(scope_key) DO UPDATE SET
                        calibration_version = excluded.calibration_version,
                        updated_ts = excluded.updated_ts
                    """,
                    (str(scope_key), next_version, now_ts),
                )
                conn.execute("COMMIT")
                record = {
                    "calibration_version": next_version,
                    "scope_key": str(scope_key),
                    "scope_type": str(scope_type),
                    "city": str(city).upper(),
                    "parent_version": int(parent_version),
                    "sample_count": int(sample_count),
                    "positive_count": int(positive_count),
                    "decision_reason": str(decision_reason),
                    "config": config,
                    "metrics": metrics,
                    "checksum": checksum,
                    "published_ts": now_ts,
                }
                return record, "PUBLISHED"
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def save_calibration_decision(
        self,
        city: str,
        calibration_version: int,
        scope_type: str,
        reason_code: str,
        shared_metrics: dict[str, Any],
        city_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist the shared-vs-independent arbitration decision with a signed checksum."""
        now_ts = int(time.time())
        payload = {
            "city": str(city).upper(),
            "calibration_version": int(calibration_version),
            "scope_type": str(scope_type),
            "reason_code": str(reason_code),
            "shared_metrics": shared_metrics,
            "city_metrics": city_metrics,
        }
        checksum = canonical_digest(payload)
        decision_id = "CALD-" + checksum[:14]
        with self._open_conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO calibration_decisions (
                        decision_id, city, calibration_version, scope_type, reason_code,
                        shared_metrics_json, city_metrics_json, checksum, decided_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        str(city).upper(),
                        int(calibration_version),
                        str(scope_type),
                        str(reason_code),
                        json.dumps(shared_metrics, sort_keys=True, ensure_ascii=False),
                        json.dumps(city_metrics, sort_keys=True, ensure_ascii=False),
                        checksum,
                        now_ts,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {"decision_id": decision_id, "checksum": checksum, **payload, "decided_ts": now_ts}

    def list_calibration_decisions(self, city: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List calibration arbitration decisions, newest first, optionally filtered by city."""
        sql = (
            "SELECT decision_id, city, calibration_version, scope_type, reason_code, "
            "shared_metrics_json, city_metrics_json, checksum, decided_ts "
            "FROM calibration_decisions"
        )
        params: list[Any] = []
        if city is not None:
            sql += " WHERE city = ?"
            params.append(str(city).upper())
        sql += " ORDER BY decided_ts DESC, rowid DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._open_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["shared_metrics"] = json.loads(item.pop("shared_metrics_json"))
                item["city_metrics"] = json.loads(item.pop("city_metrics_json"))
                out.append(item)
            return out

    def verify_calibration_version_checksum(self, version: int) -> bool:
        """Recompute and compare the checksum of a persisted calibration version."""
        record = self.get_calibration_version(version)
        if record is None:
            return False
        recomputed = canonical_digest(
            {
                "calibration_version": record["calibration_version"],
                "scope_type": record["scope_type"],
                "city": record["city"],
                "parent_version": record["parent_version"],
                "sample_count": record["sample_count"],
                "positive_count": record["positive_count"],
                "decision_reason": record["decision_reason"],
                "config": record["config"],
                "metrics": record["metrics"],
            }
        )
        return recomputed == record["checksum"]

    def fetch_chronicle_payload(self, chronicle_id: str) -> dict[str, Any] | None:
        """Read and decode the full signed payload of one ranking chronicle."""
        with self._open_conn() as conn:
            row = conn.execute(
                "SELECT payload_json FROM rank_chronicles WHERE chronicle_id = ?",
                (str(chronicle_id),),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["payload_json"])
