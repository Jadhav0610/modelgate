"""Evaluate a model overall and on data slices."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

MISSING = "missing"


@dataclass(frozen=True)
class SliceMetrics:
    column: str
    value: str
    n: int
    accuracy: float
    f1: float


@dataclass
class EvalResult:
    overall: dict
    slices: dict = field(default_factory=dict)   # (column, value) -> SliceMetrics
    skipped: dict = field(default_factory=dict)  # (column, value) -> n rows (below min_support)
    preds: np.ndarray | None = None


def load_eval(path, target_col="target"):
    """Load an evaluation parquet file and split it into features X and labels y."""
    df = pd.read_parquet(path)
    y = df[target_col].to_numpy()
    X = df.drop(columns=[target_col])
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            # Keep text columns as plain objects with real NaN for missing values,
            # the same form the models saw during training.
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X, y


def build_slice_masks(X, slice_cols):
    """Boolean mask for every (column, value) slice. Missing values form their own slice."""
    masks = {}
    for col in slice_cols:
        values = X[col].fillna(MISSING).astype(str).to_numpy()
        for val in np.unique(values):
            masks[(col, str(val))] = values == val
    return masks


def compute_metrics(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def evaluate_model(model, X, y, slice_cols, min_support=100):
    """Score a model overall and per slice.

    Slices with fewer than `min_support` rows are not scored. They are listed in
    `skipped` so the report can say "insufficient data" instead of guessing.
    Predictions are kept so later steps can reuse them without re-running the model.
    """
    y = np.asarray(y)
    preds = np.asarray(model.predict(X))
    result = EvalResult(overall=compute_metrics(y, preds), preds=preds)
    for (col, val), mask in build_slice_masks(X, slice_cols).items():
        n = int(mask.sum())
        if n < min_support:
            result.skipped[(col, val)] = n
            continue
        m = compute_metrics(y[mask], preds[mask])
        result.slices[(col, val)] = SliceMetrics(col, val, n, m["accuracy"], m["f1"])
    return result