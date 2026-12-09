"""Contracts for versioned city/shared calibration registries and observation intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# Status flags whose realized order outcomes are statistically valid calibration evidence.
CALIBRATION_ALLOWED_STATUS: frozenset[str] = frozenset({"ACTIVE", "SOLD_OUT", "POSTPONED"})
# Padding slots and withdrawn/cancelled shows must never move local calibration statistics.
CALIBRATION_PAD_STATUS: frozenset[str] = frozenset({"PAD", "MASKED_PAD"})
CALIBRATION_WITHDRAWN_STATUS: frozenset[str] = frozenset({"WITHDRAWN", "CANCELLED", "RETRACTED"})

SCOPE_SHARED = "SHARED"
SCOPE_INDEPENDENT = "INDEPENDENT"
SCOPE_POLICY_BASELINE = "POLICY_BASELINE"
SHARED_SCOPE_KEY = "__SHARED__"


@dataclass(frozen=True)
class CalibrationObservation:
    """A realized order outcome (fan-independent raw logit + label) used for calibration refits."""

    city: str
    show_id: str
    artist_id: str
    genre: str
    status_flag: str
    raw_logit: float
    purchased: bool
    features: tuple[float, ...]
    included: bool
    exclusion_reason: str = ""
    observation_id: str = ""
    ingested_ts: int = 0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CalibrationObservation":
        """Parse and gate one raw observation record without raising on bad evidence."""
        status = str(raw.get("status_flag", "")).strip().upper()
        features = tuple(float(x) for x in raw.get("features", ()))
        city = str(raw.get("city", "")).strip().upper()
        show_id = str(raw.get("show_id", ""))
        included = True
        reason = ""
        if status in CALIBRATION_PAD_STATUS or not raw.get("is_valid", True):
            included, reason = False, "PADDING_SLOT_EXCLUDED"
        elif status in CALIBRATION_WITHDRAWN_STATUS:
            included, reason = False, "WITHDRAWN_STATUS_EXCLUDED"
        elif status not in CALIBRATION_ALLOWED_STATUS:
            included, reason = False, f"STATUS_NOT_CALIBRATABLE:{status or 'EMPTY'}"
        elif not city or not show_id:
            included, reason = False, "MISSING_CITY_OR_SHOW_ID"
        elif any(not isinstance(x, (int, float)) for x in features) or not features:
            included, reason = False, "MISSING_FEATURE_VECTOR"
        return cls(
            city=city,
            show_id=show_id,
            artist_id=str(raw.get("artist_id", "")),
            genre=str(raw.get("genre", "")).strip().upper(),
            status_flag=status,
            raw_logit=float(raw.get("raw_logit", 0.0)),
            purchased=bool(raw.get("purchased", False)),
            features=features,
            included=included,
            exclusion_reason=reason,
            observation_id=str(raw.get("observation_id", "")),
            ingested_ts=int(raw.get("ingested_ts", 0)),
        )

    def to_row(self) -> dict[str, Any]:
        """Serialize to a TourStateDatabase calibration_observations row."""
        return {
            "observation_id": self.observation_id,
            "city": self.city,
            "show_id": self.show_id,
            "artist_id": self.artist_id,
            "genre": self.genre,
            "status_flag": self.status_flag,
            "raw_logit": self.raw_logit,
            "purchased": self.purchased,
            "features": self.features,
            "included": self.included,
            "exclusion_reason": self.exclusion_reason,
            "ingested_ts": self.ingested_ts,
        }


@dataclass(frozen=True)
class CalibrationSnapshot:
    """Immutable calibration parameters resolved for one scoring request.

    A frozen snapshot makes concurrent version swaps invisible to in-flight requests:
    scoring, urgency reranking, mixing, the venue leaderboard, and the chronicle all
    consume this exact object instead of re-reading mutable head pointers.
    """

    calibration_version: int
    scope_type: str
    city: str
    parent_version: int
    weights: dict[str, float]
    bias: float
    bias_correction: float
    temperature: float
    ood_distance_threshold: float
    centroid: tuple[float, ...]
    decision_reason: str
    sample_count: int
    checksum: str

    def scorer_config(self) -> dict[str, Any]:
        """Project snapshot fields onto the legacy cvr_model mapping used by the scorer."""
        return {
            "weights": dict(self.weights),
            "bias": self.bias,
            "bias_correction": self.bias_correction,
            "temperature": self.temperature,
            "ood_distance_threshold": self.ood_distance_threshold,
            "centroid": list(self.centroid),
        }

    @classmethod
    def baseline_from_policy(
        cls,
        city: str,
        cvr_config: Mapping[str, Any],
        checksum: str = "",
    ) -> "CalibrationSnapshot":
        """Wrap the rank_policy cvr_model block as version-0 policy baseline."""
        cfg = dict(cvr_config or {})
        return cls(
            calibration_version=0,
            scope_type=SCOPE_POLICY_BASELINE,
            city=city.upper(),
            parent_version=0,
            weights={str(k): float(v) for k, v in dict(cfg.get("weights", {})).items()},
            bias=float(cfg.get("bias", -0.65)),
            bias_correction=float(cfg.get("bias_correction", 0.0)),
            temperature=float(cfg.get("temperature", 1.45)),
            ood_distance_threshold=float(cfg.get("ood_distance_threshold", 4.2)),
            centroid=tuple(float(x) for x in cfg.get("centroid", (0.0, 0.55, 0.50, 0.40, 0.55))),
            decision_reason="POLICY_BASELINE_V0",
            sample_count=0,
            checksum=checksum,
        )


@dataclass(frozen=True)
class CalibrationFitResult:
    """Outcome of fitting temperature / bias correction / centroid on a labeled sample."""

    temperature: float
    bias_correction: float
    centroid: tuple[float, ...]
    sample_count: int
    positive_count: int
    log_loss: float
    ece: float
    pr_auc: float
    mean_ood_distance: float
    status: str


@dataclass(frozen=True)
class CalibrationArbitration:
    """System adjudication deciding whether a city earns an independent calibration."""

    city: str
    selected_scope: str
    selected_version: int
    reason_code: str
    shared_metrics: dict[str, float]
    city_metrics: dict[str, float]


@dataclass(frozen=True)
class CalibrationPublishResult:
    """Result of an atomic calibration publish with optimistic head locking."""

    accepted: bool
    scope_key: str
    calibration_version: int
    scope_type: str
    city: str
    decision_reason: str
    status: str
    snapshot: CalibrationSnapshot | None = None
    arbitration: CalibrationArbitration | None = None


@dataclass(frozen=True)
class ObservationIngestResult:
    """Intake counters proving withdrawn/padding evidence is excluded from statistics."""

    accepted: int
    excluded: int
    exclusion_breakdown: dict[str, int] = field(default_factory=dict)
    status: str = "INGESTED"
