"""Compare a candidate model with a baseline using paired bootstrap checks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import GateConfig
from .evaluate import build_slice_masks


def score(metric, y, p):
    """Metric over the last axis. y and p are 0/1 int arrays, so this works on one
    sample (shape n) or on many bootstrap resamples at once (shape B x n)."""
    if metric == "accuracy":
        return (y == p).mean(axis=-1)
    if metric == "f1":
        tp = (y & p).sum(axis=-1)
        fp = ((1 - y) & p).sum(axis=-1)
        fn = (y & (1 - p)).sum(axis=-1)
        denom = 2 * tp + fp + fn
        return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    raise ValueError(f"Unsupported metric: {metric}")


def paired_bootstrap_diff(y, base_pred, cand_pred, metric, n_boot, confidence, rng):
    """Return (point_diff, ci_low, ci_high) for candidate minus baseline.

    'Paired' means both models are scored on the SAME resampled rows each time,
    so the noise from which rows happened to be drawn cancels out.
    """
    point = float(score(metric, y, cand_pred) - score(metric, y, base_pred))
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    yb = y[idx]
    diffs = score(metric, yb, cand_pred[idx]) - score(metric, yb, base_pred[idx])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(diffs, [alpha, 1 - alpha])
    return point, float(lo), float(hi)


def is_regression(diff, ci_high, tolerance):
    """Fail only if the drop is bigger than the tolerance AND the whole confidence
    interval is below zero (i.e. the drop is unlikely to be just noise)."""
    return diff < -tolerance and ci_high < 0


@dataclass
class CheckResult:
    scope: str        # "overall" or "slice"
    name: str         # e.g. "f1" or "workclass=Self-emp-inc"
    metric: str
    n: int
    baseline: float
    candidate: float
    diff: float
    ci_low: float
    ci_high: float
    tolerance: float
    failed: bool


@dataclass
class GateResult:
    checks: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)  # (column, value) -> n rows

    @property
    def failures(self):
        return [c for c in self.checks if c.failed]

    @property
    def passed(self):
        return not self.failures


def _as_binary(arr, name):
    a = np.asarray(arr)
    if not np.isin(a, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0/1 values (binary classification only)")
    return a.astype(np.int8)


def _check(scope, name, metric, y, base, cand, tolerance, cfg, rng):
    point, lo, hi = paired_bootstrap_diff(y, base, cand, metric, cfg.n_bootstrap, cfg.confidence, rng)
    return CheckResult(
        scope=scope, name=name, metric=metric, n=len(y),
        baseline=float(score(metric, y, base)), candidate=float(score(metric, y, cand)),
        diff=point, ci_low=lo, ci_high=hi, tolerance=tolerance,
        failed=is_regression(point, hi, tolerance),
    )


def compare_models(X, y, base_pred, cand_pred, cfg: GateConfig) -> GateResult:
    y = _as_binary(y, "labels")
    base = _as_binary(base_pred, "baseline predictions")
    cand = _as_binary(cand_pred, "candidate predictions")
    if not (len(y) == len(base) == len(cand) == len(X)):
        raise ValueError("X, y and both prediction arrays must have the same length")

    rng = np.random.default_rng(cfg.seed)
    result = GateResult()

    for metric in cfg.overall_metrics:
        result.checks.append(_check("overall", metric, metric, y, base, cand,
                                    cfg.overall_tolerance, cfg, rng))

    for (col, val), mask in build_slice_masks(X, cfg.slice_columns).items():
        n = int(mask.sum())
        if n < cfg.min_support:
            result.skipped[(col, val)] = n
            continue
        result.checks.append(_check("slice", f"{col}={val}", cfg.slice_metric,
                                    y[mask], base[mask], cand[mask],
                                    cfg.slice_tolerance, cfg, rng))
    return result

