"""Service facade scoring show signals with temperature calibration and OOD rejection."""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Sequence

from .calibration_contracts import CalibrationSnapshot
from .contracts import (
    CalibrationEvalResult,
    ShowCVRRequest,
    ShowCVRResponse,
    ShowCVRScore,
)
from .cvr_calibration import (
    euclidean_ood_distance,
    evaluate_calibration_and_pr_auc,
    stable_sigmoid,
)


class TicketCVRScorerService:
    """Computes calibrated pCVR and enforces OOD centroid distance rejection.

    Construction accepts either the legacy ``cvr_model`` policy mapping or an immutable
    :class:`CalibrationSnapshot`. Once built the parameters are frozen, so a concurrent
    calibration version swap never mutates an in-flight scorer (single-caliber guarantee).
    """

    def __init__(
        self,
        cvr_config: Mapping[str, Any] | CalibrationSnapshot | None = None,
    ) -> None:
        if isinstance(cvr_config, CalibrationSnapshot):
            cfg = cvr_config.scorer_config()
            self.snapshot = cvr_config
        else:
            cfg = dict(cvr_config or {})
            self.snapshot = None
        weights = dict(cfg.get("weights", {}))
        self.w_pop = float(weights.get("artist_pop_z", 0.95))
        self.w_aff = float(weights.get("fan_genre_affinity", 1.35))
        self.w_city = float(weights.get("same_city_bonus", 0.85))
        self.w_scar = float(weights.get("scarcity_ratio", 0.70))
        self.w_price = float(weights.get("price_accessibility", 0.45))
        self.bias = float(cfg.get("bias", -0.65))
        # Additive correction learned from realized order outcomes during calibration refits.
        self.bias_correction = float(cfg.get("bias_correction", 0.0))
        self.temperature = max(1e-4, float(cfg.get("temperature", 1.45)))
        self.ood_threshold = float(cfg.get("ood_distance_threshold", 4.2))
        self.centroid = tuple(float(x) for x in cfg.get("centroid", (0.0, 0.55, 0.50, 0.40, 0.55)))

    @property
    def calibration_version(self) -> int:
        """Calibration version frozen on this scorer (0 when built from raw policy config)."""
        return self.snapshot.calibration_version if self.snapshot is not None else 0

    def score_single(self, sig: Any) -> ShowCVRScore:
        """Score exactly one signal vector with zero cross-item coupling (batch invariance)."""
        if not sig.is_valid:
            return ShowCVRScore(
                show_id=sig.show_id,
                artist_id=sig.artist_id,
                genre=sig.genre,
                venue_tier=sig.venue_tier,
                onsale_ts=sig.onsale_ts,
                status_flag=sig.status_flag,
                raw_logit=0.0,
                uncalibrated_prob=0.0,
                calibrated_pcvr=0.0,
                ood_distance=0.0,
                is_ood=False,
                is_valid=False,
                confidence_status="MASKED_PAD",
            )

        base_logit = (
            self.bias
            + self.w_pop * sig.artist_pop_z
            + self.w_aff * sig.fan_genre_affinity
            + self.w_city * sig.same_city_bonus
            + self.w_scar * sig.scarcity_ratio
            + self.w_price * sig.price_accessibility
        )
        # raw_logit stays the pre-correction model output for traceability; correction only
        # shifts the calibrated probability path so refits can move local calibration.
        logit = base_logit + self.bias_correction
        uncal_p = stable_sigmoid(base_logit)
        cal_p = stable_sigmoid(logit / self.temperature)
        dist = euclidean_ood_distance(sig.as_feature_tuple(), self.centroid)
        is_ood = dist > self.ood_threshold
        if is_ood:
            cal_p = 0.0
            conf_status = "OOD_REJECTED"
        else:
            conf_status = "CALIBRATED_OK"

        return ShowCVRScore(
            show_id=sig.show_id,
            artist_id=sig.artist_id,
            genre=sig.genre,
            venue_tier=sig.venue_tier,
            onsale_ts=sig.onsale_ts,
            status_flag=sig.status_flag,
            raw_logit=round(base_logit, 8),
            uncalibrated_prob=round(uncal_p, 8),
            calibrated_pcvr=round(cal_p, 8),
            ood_distance=round(dist, 8) if dist != float("inf") else 9999.0,
            is_ood=is_ood,
            is_valid=True,
            confidence_status=conf_status,
        )

    def iter_scores(
        self,
        request: ShowCVRRequest,
        chunk_size: int | None = None,
    ) -> Iterator[ShowCVRScore]:
        """Yield scores lazily in bounded chunks, avoiding full-batch materialization.

        Peak memory stays O(chunk_size) instead of O(batch); per-item math is identical to
        :meth:`score_shows`, so shuffled/re-batched requests reproduce the same scores.
        """
        signals = request.signals
        total = len(signals)
        step = total if not chunk_size or chunk_size <= 0 else int(chunk_size)
        for start in range(0, total, step):
            for sig in signals[start : start + step]:
                yield self.score_single(sig)

    def score_shows(
        self,
        request: ShowCVRRequest,
        chunk_size: int | None = None,
    ) -> ShowCVRResponse:
        """Score show signals strictly per-item (batch-invariant) with OOD confidence gating."""
        scored: list[ShowCVRScore] = []
        ood_count = 0
        for result in self.iter_scores(request, chunk_size=chunk_size):
            if result.is_ood:
                ood_count += 1
            scored.append(result)
        return ShowCVRResponse(
            fan_id=request.fan_id,
            scores=tuple(scored),
            ood_rejected_count=ood_count,
            status="OK" if any(s.is_valid for s in scored) else "NO_VALID_SHOWS",
        )

    def evaluate_calibration(
        self,
        logits: Sequence[float],
        labels: Sequence[int],
        temperature_override: float | None = None,
    ) -> CalibrationEvalResult:
        """Compute ECE, LogLoss, and PR-AUC under calibrated temperature."""
        temp = self.temperature if temperature_override is None else temperature_override
        shifted = [float(x) + self.bias_correction for x in logits]
        return evaluate_calibration_and_pr_auc(shifted, labels, temperature=temp)
