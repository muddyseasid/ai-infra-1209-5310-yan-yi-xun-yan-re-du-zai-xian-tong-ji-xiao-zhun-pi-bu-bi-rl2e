"""Pure-stdlib calibration refitting: grid temperature, bias correction, shrunk centroid, and
deterministic shared-vs-independent arbitration driven solely by realized order evidence."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .calibration_contracts import (
    SCOPE_INDEPENDENT,
    SCOPE_SHARED,
    CalibrationArbitration,
    CalibrationFitResult,
)
from .cvr_calibration import evaluate_calibration_and_pr_auc, stable_sigmoid

_TEMPERATURE_GRID: tuple[float, ...] = (
    0.60,
    0.75,
    0.90,
    1.05,
    1.20,
    1.45,
    1.75,
    2.10,
    2.60,
    3.20,
    4.00,
    5.00,
)
_BIAS_GRID: tuple[float, ...] = (-0.80, -0.50, -0.30, -0.15, 0.0, 0.15, 0.30, 0.50, 0.80)


def _features_dim(features: Sequence[tuple[float, ...]]) -> int:
    for vec in features:
        if vec:
            return len(vec)
    return 0


def average_feature_centroid(
    features: Sequence[tuple[float, ...]],
    fallback: Sequence[float],
) -> tuple[float, ...]:
    """Compute the empirical feature centroid, falling back when no usable vectors exist."""
    dim = _features_dim(features)
    if dim <= 0:
        return tuple(float(x) for x in fallback)
    sums = [0.0] * dim
    used = 0
    for vec in features:
        if len(vec) != dim or any(not math.isfinite(float(x)) for x in vec):
            continue
        for i, val in enumerate(vec):
            sums[i] += float(val)
        used += 1
    if used == 0:
        return tuple(float(x) for x in fallback)
    return tuple(sums[i] / used for i in range(dim))


def shrink_centroid(
    city_centroid: Sequence[float],
    parent_centroid: Sequence[float],
    sample_count: int,
    shrink_target: int,
) -> tuple[float, ...]:
    """Shrink a small-sample city centroid toward the shared parent centroid."""
    target = max(1, int(shrink_target))
    weight = min(1.0, max(0.0, sample_count / target))
    dim = max(len(city_centroid), len(parent_centroid))
    out: list[float] = []
    for i in range(dim):
        local = float(city_centroid[i]) if i < len(city_centroid) else 0.0
        parent = float(parent_centroid[i]) if i < len(parent_centroid) else local
        out.append(round(weight * local + (1.0 - weight) * parent, 8))
    return tuple(out)


def mean_euclidean_distance(
    features: Sequence[tuple[float, ...]],
    centroid: Sequence[float],
) -> float:
    """Average feature-to-centroid distance; used for OOD threshold sizing diagnostics."""
    total = 0.0
    used = 0
    for vec in features:
        if len(vec) != len(centroid) or not vec:
            continue
        sq = 0.0
        finite = True
        for a, b in zip(vec, centroid):
            if not math.isfinite(float(a)) or not math.isfinite(float(b)):
                finite = False
                break
            diff = float(a) - float(b)
            sq += diff * diff
        if finite:
            total += math.sqrt(sq)
            used += 1
    return round(total / used, 8) if used else 0.0


def fit_calibration(
    raw_logits: Sequence[float],
    labels: Sequence[int],
    features: Sequence[tuple[float, ...]] = (),
    parent_centroid: Sequence[float] = (0.0, 0.55, 0.50, 0.40, 0.55),
    centroid_shrink_target: int = 120,
) -> CalibrationFitResult:
    """Grid-fit temperature and bias correction on realized labels without any third-party deps.

    Search optimizes log-loss on the realized sample; an empty or all-negative sample falls
    back to neutral temperature=1.45 / bias_correction=0.0 and the parent centroid.
    """
    n = min(len(raw_logits), len(labels))
    ys = [1 if int(labels[i]) > 0 else 0 for i in range(n)]
    pos = sum(ys)
    if n == 0:
        return CalibrationFitResult(
            temperature=1.45,
            bias_correction=0.0,
            centroid=tuple(float(x) for x in parent_centroid),
            sample_count=0,
            positive_count=0,
            log_loss=0.0,
            ece=0.0,
            pr_auc=0.0,
            mean_ood_distance=0.0,
            status="EMPTY_CALIBRATION_SAMPLE",
        )

    eps = 1e-12
    best_loss = float("inf")
    best_temp = 1.45
    best_bias = 0.0
    # Coordinate grid: temperature outer loop, additive bias correction inner loop.
    for temp in _TEMPERATURE_GRID:
        for bias_corr in _BIAS_GRID:
            loss = 0.0
            for i in range(n):
                logit = float(raw_logits[i]) + bias_corr
                p = stable_sigmoid(logit / max(1e-4, temp))
                pc = min(1.0 - eps, max(eps, p))
                y = ys[i]
                loss += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
            loss /= n
            if loss < best_loss:
                best_loss = loss
                best_temp = temp
                best_bias = bias_corr

    eval_result = evaluate_calibration_and_pr_auc(
        [float(raw_logits[i]) + best_bias for i in range(n)],
        ys,
        temperature=best_temp,
    )
    empirical = average_feature_centroid(features[:n], fallback=parent_centroid)
    if pos == 0:
        centroid = tuple(float(x) for x in parent_centroid)
        status = "EMPTY_POSITIVE_CLASS_FALLBACK"
    else:
        centroid = shrink_centroid(empirical, parent_centroid, n, centroid_shrink_target)
        status = "FITTED"
    dist = mean_euclidean_distance(features[:n], centroid)
    return CalibrationFitResult(
        temperature=round(best_temp, 8),
        bias_correction=round(best_bias, 8),
        centroid=centroid,
        sample_count=n,
        positive_count=pos,
        log_loss=round(best_loss, 8),
        ece=eval_result.ece,
        pr_auc=eval_result.pr_auc,
        mean_ood_distance=dist,
        status=status,
    )


def arbitrate_city_calibration(
    city: str,
    city_fit: CalibrationFitResult,
    shared_metrics: Mapping[str, float],
    policy_thresholds: Mapping[str, float],
) -> CalibrationArbitration:
    """Decide INDEPENDENT vs SHARED from sample sufficiency and realized ECE improvement.

    Rules (evaluated in order, fully deterministic):
      * below ``independent_min_samples`` -> SHARED (INSUFFICIENT_SAMPLE)
      * below ``independent_min_positives`` -> SHARED (INSUFFICIENT_POSITIVES)
      * ECE gain below ``min_ece_relative_gain`` -> SHARED (NO_MATERIAL_CALIBRATION_GAIN)
      * otherwise -> INDEPENDENT (LOCAL_CALIBRATION_MATERIALIZED)
    """
    min_samples = int(policy_thresholds.get("independent_min_samples", 120))
    min_positives = int(policy_thresholds.get("independent_min_positives", 18))
    min_gain = float(policy_thresholds.get("min_ece_relative_gain", 0.10))

    city_metrics = {
        "sample_count": float(city_fit.sample_count),
        "positive_count": float(city_fit.positive_count),
        "ece": float(city_fit.ece),
        "log_loss": float(city_fit.log_loss),
        "pr_auc": float(city_fit.pr_auc),
        "mean_ood_distance": float(city_fit.mean_ood_distance),
    }
    shared = {k: float(v) for k, v in shared_metrics.items()}

    if city_fit.sample_count < min_samples:
        reason = "INSUFFICIENT_SAMPLE"
        scope = SCOPE_SHARED
    elif city_fit.positive_count < min_positives:
        reason = "INSUFFICIENT_POSITIVES"
        scope = SCOPE_SHARED
    else:
        shared_ece = max(0.0, float(shared.get("ece", 0.0)))
        relative_gain = (
            (shared_ece - float(city_fit.ece)) / shared_ece if shared_ece > 0.0 else 0.0
        )
        city_metrics["ece_relative_gain_vs_shared"] = round(relative_gain, 8)
        if relative_gain < min_gain:
            reason = "NO_MATERIAL_CALIBRATION_GAIN"
            scope = SCOPE_SHARED
        else:
            reason = "LOCAL_CALIBRATION_MATERIALIZED"
            scope = SCOPE_INDEPENDENT

    return CalibrationArbitration(
        city=city.upper(),
        selected_scope=scope,
        selected_version=0,
        reason_code=reason,
        shared_metrics=shared,
        city_metrics=city_metrics,
    )
