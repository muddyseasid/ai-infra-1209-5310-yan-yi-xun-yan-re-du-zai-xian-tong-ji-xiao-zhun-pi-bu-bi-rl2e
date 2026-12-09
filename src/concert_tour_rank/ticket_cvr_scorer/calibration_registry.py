"""Versioned calibration registry: observation gating, evidence-driven refits, shared-vs-city
arbitration, atomic version publishing, and immutable snapshot resolution for request pinning."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..core.tour_state_db import TourStateDatabase, canonical_digest
from .calibration_contracts import (
    SCOPE_INDEPENDENT,
    SCOPE_POLICY_BASELINE,
    SCOPE_SHARED,
    SHARED_SCOPE_KEY,
    CalibrationArbitration,
    CalibrationObservation,
    CalibrationPublishResult,
    CalibrationSnapshot,
    ObservationIngestResult,
)
from .calibration_fitting import arbitrate_city_calibration, fit_calibration
from .contracts import ShowCVRRequest, ShowCVRResponse
from .service import TicketCVRScorerService


class CalibrationRegistryService:
    """Owns calibration evidence, immutable versions, per-scope heads, and arbitration."""

    def __init__(
        self,
        db: TourStateDatabase,
        cvr_policy: Mapping[str, Any],
        calibration_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self._db = db
        self._cvr_policy = dict(cvr_policy or {})
        cal = dict(calibration_policy or {})
        self.thresholds = {
            "independent_min_samples": int(cal.get("independent_min_samples", 120)),
            "independent_min_positives": int(cal.get("independent_min_positives", 18)),
            "min_ece_relative_gain": float(cal.get("min_ece_relative_gain", 0.10)),
            "centroid_shrink_target": int(cal.get("centroid_shrink_target", 120)),
        }
        self._baseline_snapshot = CalibrationSnapshot.baseline_from_policy(
            city=SHARED_SCOPE_KEY,
            cvr_config=self._cvr_policy,
            checksum=canonical_digest({"baseline": self._cvr_policy}),
        )

    @property
    def db(self) -> TourStateDatabase:
        """Read-only access to the WAL state database used by the registry."""
        return self._db

    # ------------------------------------------------------------------
    # Observation intake with withdrawn / padding exclusion gates.
    # ------------------------------------------------------------------
    def ingest_observations(
        self,
        raw_observations: Sequence[Mapping[str, Any]],
    ) -> ObservationIngestResult:
        """Gate and persist realized-order observations; excluded evidence never refits."""
        parsed = [CalibrationObservation.from_dict(raw) for raw in raw_observations]
        rows = [obs.to_row() for obs in parsed]
        counts = self._db.insert_calibration_observations(rows)
        breakdown: dict[str, int] = {}
        for obs in parsed:
            if not obs.included:
                breakdown[obs.exclusion_reason] = breakdown.get(obs.exclusion_reason, 0) + 1
        return ObservationIngestResult(
            accepted=counts["included"],
            excluded=counts["excluded"],
            exclusion_breakdown=breakdown,
        )

    def retract_show(self, show_id: str) -> dict[str, int]:
        """Retroactively withdraw a show: its evidence is removed from all future refits."""
        affected = self._db.retract_show_observations(show_id)
        return {"show_id": str(show_id), "retracted_observations": affected}

    # ------------------------------------------------------------------
    # Snapshot resolution and request pinning.
    # ------------------------------------------------------------------
    def _snapshot_from_version_record(self, record: Mapping[str, Any]) -> CalibrationSnapshot:
        cfg = record["config"]
        return CalibrationSnapshot(
            calibration_version=int(record["calibration_version"]),
            scope_type=str(record["scope_type"]),
            city=str(record["city"]),
            parent_version=int(record["parent_version"]),
            weights={str(k): float(v) for k, v in dict(cfg.get("weights", {})).items()},
            bias=float(cfg.get("bias", self._cvr_policy.get("bias", -0.65))),
            bias_correction=float(cfg.get("bias_correction", 0.0)),
            temperature=float(cfg.get("temperature", 1.45)),
            ood_distance_threshold=float(
                cfg.get("ood_distance_threshold", self._cvr_policy.get("ood_distance_threshold", 4.2))
            ),
            centroid=tuple(float(x) for x in cfg.get("centroid", ())),
            decision_reason=str(record["decision_reason"]),
            sample_count=int(record["sample_count"]),
            checksum=str(record["checksum"]),
        )

    def resolve_snapshot(self, city: str | None = None) -> CalibrationSnapshot:
        """Resolve the active calibration for a city, falling back to the shared head.

        Reads are point-in-time: the returned frozen snapshot stays valid even if another
        thread publishes a new version concurrently.
        """
        if city:
            head = self._db.get_calibration_head(str(city).upper())
            if int(head["calibration_version"]) > 0:
                record = self._db.get_calibration_version(int(head["calibration_version"]))
                if record is not None:
                    return self._snapshot_from_version_record(record)
        shared_head = self._db.get_calibration_head(SHARED_SCOPE_KEY)
        shared_version = int(shared_head["calibration_version"])
        if shared_version > 0:
            record = self._db.get_calibration_version(shared_version)
            if record is not None:
                return self._snapshot_from_version_record(record)
        return self._baseline_snapshot

    def resolve_version(self, city: str | None = None) -> int:
        """Return the calibration version that would be pinned for a city."""
        return self.resolve_snapshot(city).calibration_version

    def build_scorer(self, city: str | None = None) -> TicketCVRScorerService:
        """Build a frozen scorer bound to the snapshot resolved for one city."""
        return TicketCVRScorerService(self.resolve_snapshot(city))

    def score_request_by_city(
        self,
        city: str | None,
        request: ShowCVRRequest,
        chunk_size: int | None = None,
    ) -> tuple[ShowCVRResponse, CalibrationSnapshot]:
        """Score one fan request under a single frozen snapshot returned alongside for audit."""
        snapshot = self.resolve_snapshot(city)
        scorer = TicketCVRScorerService(snapshot)
        response = scorer.score_shows(request, chunk_size=chunk_size)
        return response, snapshot

    # ------------------------------------------------------------------
    # Evidence-driven refit, arbitration, and atomic publishing.
    # ------------------------------------------------------------------
    def _fit_from_evidence(
        self,
        observations: Sequence[Mapping[str, Any]],
        parent: CalibrationSnapshot,
    ):
        logits = [float(o["raw_logit"]) for o in observations]
        labels = [1 if o["purchased"] else 0 for o in observations]
        features = [tuple(float(x) for x in o["features"]) for o in observations]
        return fit_calibration(
            raw_logits=logits,
            labels=labels,
            features=features,
            parent_centroid=parent.centroid,
            centroid_shrink_target=self.thresholds["centroid_shrink_target"],
        )

    def _build_config(
        self,
        parent: CalibrationSnapshot,
        fit: Any,
    ) -> dict[str, Any]:
        return {
            "weights": dict(parent.weights),
            "bias": parent.bias,
            "bias_correction": fit.bias_correction,
            "temperature": fit.temperature,
            "ood_distance_threshold": parent.ood_distance_threshold,
            "centroid": list(fit.centroid),
        }

    def _fit_metrics(self, fit: Any) -> dict[str, float]:
        return {
            "sample_count": float(fit.sample_count),
            "positive_count": float(fit.positive_count),
            "ece": float(fit.ece),
            "log_loss": float(fit.log_loss),
            "pr_auc": float(fit.pr_auc),
            "mean_ood_distance": float(fit.mean_ood_distance),
        }

    def publish_shared_refit(self) -> CalibrationPublishResult:
        """Refit the global shared calibration on pooled valid evidence from every city."""
        evidence = self._db.fetch_calibration_observations(city=None, included_only=True)
        parent = self.resolve_snapshot(None)
        head = self._db.get_calibration_head(SHARED_SCOPE_KEY)
        if not evidence:
            return CalibrationPublishResult(
                accepted=False,
                scope_key=SHARED_SCOPE_KEY,
                calibration_version=int(head["calibration_version"]),
                scope_type=SCOPE_SHARED,
                city=SHARED_SCOPE_KEY,
                decision_reason="NO_VALID_EVIDENCE",
                status="REJECTED_NO_VALID_EVIDENCE",
            )
        fit = self._fit_from_evidence(evidence, parent)
        record, detail = self._db.publish_calibration_version(
            scope_key=SHARED_SCOPE_KEY,
            scope_type=SCOPE_SHARED,
            city=SHARED_SCOPE_KEY,
            parent_version=parent.calibration_version,
            expected_head_version=int(head["calibration_version"]),
            sample_count=fit.sample_count,
            positive_count=fit.positive_count,
            decision_reason="SHARED_REFIT_FROM_POOLED_EVIDENCE",
            config=self._build_config(parent, fit),
            metrics=self._fit_metrics(fit),
        )
        if detail != "PUBLISHED":
            return CalibrationPublishResult(
                accepted=False,
                scope_key=SHARED_SCOPE_KEY,
                calibration_version=record["actual_head_version"],
                scope_type=SCOPE_SHARED,
                city=SHARED_SCOPE_KEY,
                decision_reason=detail,
                status=detail,
            )
        snapshot = self._snapshot_from_version_record(record)
        return CalibrationPublishResult(
            accepted=True,
            scope_key=SHARED_SCOPE_KEY,
            calibration_version=snapshot.calibration_version,
            scope_type=SCOPE_SHARED,
            city=SHARED_SCOPE_KEY,
            decision_reason=snapshot.decision_reason,
            status="PUBLISHED",
            snapshot=snapshot,
        )

    def publish_city_refit(self, city: str) -> CalibrationPublishResult:
        """Refit a city on its own valid evidence and arbitrate SHARED vs INDEPENDENT."""
        norm_city = str(city).strip().upper()
        city_evidence = self._db.fetch_calibration_observations(norm_city, included_only=True)
        parent = self.resolve_snapshot(None)  # shared head (or policy baseline) is the parent
        city_head = self._db.get_calibration_head(norm_city)

        if not city_evidence:
            return CalibrationPublishResult(
                accepted=False,
                scope_key=norm_city,
                calibration_version=int(city_head["calibration_version"]),
                scope_type=SCOPE_SHARED,
                city=norm_city,
                decision_reason="NO_VALID_EVIDENCE",
                status="REJECTED_NO_VALID_EVIDENCE",
            )

        city_fit = self._fit_from_evidence(city_evidence, parent)
        shared_metrics = {
            "sample_count": float(parent.sample_count),
            "positive_count": 0.0,
            "ece": self._shared_realized_ece(parent),
            "log_loss": 0.0,
            "pr_auc": 0.0,
            "mean_ood_distance": 0.0,
        }
        arbitration = arbitrate_city_calibration(
            city=norm_city,
            city_fit=city_fit,
            shared_metrics=shared_metrics,
            policy_thresholds=self.thresholds,
        )

        if arbitration.selected_scope == SCOPE_SHARED:
            # The city stays on the shared caliber: record the decision but do not allocate a
            # new version, so scoring and ranking keep using the shared snapshot unchanged.
            decision = self._db.save_calibration_decision(
                city=norm_city,
                calibration_version=parent.calibration_version,
                scope_type=SCOPE_SHARED,
                reason_code=arbitration.reason_code,
                shared_metrics=arbitration.shared_metrics,
                city_metrics=arbitration.city_metrics,
            )
            return CalibrationPublishResult(
                accepted=True,
                scope_key=norm_city,
                calibration_version=parent.calibration_version,
                scope_type=SCOPE_SHARED,
                city=norm_city,
                decision_reason=arbitration.reason_code,
                status="SHARED_CALIBER_RETAINED",
                snapshot=parent,
                arbitration=CalibrationArbitration(
                    city=norm_city,
                    selected_scope=SCOPE_SHARED,
                    selected_version=parent.calibration_version,
                    reason_code=arbitration.reason_code,
                    shared_metrics=arbitration.shared_metrics,
                    city_metrics=arbitration.city_metrics,
                ),
            )

        record, detail = self._db.publish_calibration_version(
            scope_key=norm_city,
            scope_type=SCOPE_INDEPENDENT,
            city=norm_city,
            parent_version=parent.calibration_version,
            expected_head_version=int(city_head["calibration_version"]),
            sample_count=city_fit.sample_count,
            positive_count=city_fit.positive_count,
            decision_reason=arbitration.reason_code,
            config=self._build_config(parent, city_fit),
            metrics=self._fit_metrics(city_fit),
        )
        if detail != "PUBLISHED":
            return CalibrationPublishResult(
                accepted=False,
                scope_key=norm_city,
                calibration_version=record["actual_head_version"],
                scope_type=SCOPE_INDEPENDENT,
                city=norm_city,
                decision_reason=detail,
                status=detail,
            )
        snapshot = self._snapshot_from_version_record(record)
        final_arb = CalibrationArbitration(
            city=norm_city,
            selected_scope=SCOPE_INDEPENDENT,
            selected_version=snapshot.calibration_version,
            reason_code=arbitration.reason_code,
            shared_metrics=arbitration.shared_metrics,
            city_metrics=arbitration.city_metrics,
        )
        self._db.save_calibration_decision(
            city=norm_city,
            calibration_version=snapshot.calibration_version,
            scope_type=SCOPE_INDEPENDENT,
            reason_code=arbitration.reason_code,
            shared_metrics=arbitration.shared_metrics,
            city_metrics=arbitration.city_metrics,
        )
        return CalibrationPublishResult(
            accepted=True,
            scope_key=norm_city,
            calibration_version=snapshot.calibration_version,
            scope_type=SCOPE_INDEPENDENT,
            city=norm_city,
            decision_reason=arbitration.reason_code,
            status="PUBLISHED",
            snapshot=snapshot,
            arbitration=final_arb,
        )

    def _shared_realized_ece(self, parent: CalibrationSnapshot) -> float:
        """Evaluate the currently active shared snapshot against pooled realized evidence."""
        evidence = self._db.fetch_calibration_observations(city=None, included_only=True)
        if not evidence:
            return 0.0
        scorer = TicketCVRScorerService(parent)
        result = scorer.evaluate_calibration(
            logits=[float(o["raw_logit"]) for o in evidence],
            labels=[1 if o["purchased"] else 0 for o in evidence],
        )
        return float(result.ece)

    def list_decisions(self, city: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Expose the verifiable calibration decision chronicle."""
        return self._db.list_calibration_decisions(city=city, limit=limit)

    def list_heads(self) -> list[dict[str, Any]]:
        """Expose active per-scope calibration heads."""
        return self._db.list_calibration_heads()

    def verify_version(self, version: int) -> dict[str, Any]:
        """Recompute a published version checksum so the chronicle stays auditable."""
        ok = self._db.verify_calibration_version_checksum(int(version))
        record = self._db.get_calibration_version(int(version))
        return {
            "calibration_version": int(version),
            "checksum_valid": ok,
            "exists": record is not None,
            "checksum": record["checksum"] if record else "",
            "scope_type": record["scope_type"] if record else "",
        }
