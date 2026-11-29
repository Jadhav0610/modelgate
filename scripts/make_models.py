"""Train a baseline and two candidate models on the Adult Income dataset.

Outputs:
  data/eval.parquet             held-out evaluation set (features + 'target')
  models/baseline.joblib        modest gradient boosting model
  models/candidate_good.joblib  same family, trained longer (should pass the gate)
  models/candidate_bad.joblib   trained with a simulated labeling bug in one
                                segment (should fail on that slice)
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]

SLICE_COLS = ["sex", "workclass", "occupation", "race"]
MIN_SUPPORT = 100
# Simulated labeling bug for the "bad" candidate
CORRUPT_COL, CORRUPT_VAL, FLIP_FRACTION = "workclass", "Self-emp-inc", 0.7


def build_pipeline(model, cat_cols, num_cols):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def slice_f1(pred, X_eval, y_eval):
    """F1 per (column, value) slice with at least MIN_SUPPORT rows."""
    y = y_eval.to_numpy()
    out = {}
    for col in SLICE_COLS:
        values = X_eval[col].fillna("missing").astype(str).to_numpy()
        for val in np.unique(values):
            mask = values == val
            if mask.sum() >= MIN_SUPPORT:
                out[(col, val)] = (f1_score(y[mask], pred[mask], zero_division=0), int(mask.sum()))
    return out


def main():
    X, y = fetch_openml("adult", version=2, as_frame=True, return_X_y=True)
    y = (y == ">50K").astype(int)

    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    X = X.astype({c: object for c in cat_cols})

    X_train, X_eval, y_train, y_eval = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    eval_df = X_eval.copy()
    eval_df["target"] = y_eval.to_numpy()
    eval_df.to_parquet(ROOT / "data" / "eval.parquet")

    baseline = build_pipeline(
        HistGradientBoostingClassifier(max_iter=60, max_depth=3, random_state=SEED), cat_cols, num_cols)
    good = build_pipeline(
        HistGradientBoostingClassifier(max_iter=300, random_state=SEED), cat_cols, num_cols)
    bad = build_pipeline(
        HistGradientBoostingClassifier(max_iter=300, random_state=SEED), cat_cols, num_cols)

    # Simulated labeling bug: flip some positive labels to 0 in one segment.
    rng = np.random.default_rng(SEED)
    y_bad = y_train.to_numpy().copy()
    in_slice = (X_train[CORRUPT_COL].fillna("missing").astype(str) == CORRUPT_VAL).to_numpy()
    flip = in_slice & (y_bad == 1) & (rng.random(len(y_bad)) < FLIP_FRACTION)
    y_bad[flip] = 0
    print(f"Flipped {flip.sum()} labels in slice {CORRUPT_COL}={CORRUPT_VAL}\n")

    baseline.fit(X_train, y_train)
    good.fit(X_train, y_train)
    bad.fit(X_train, y_bad)

    models = {"baseline": baseline, "candidate_good": good, "candidate_bad": bad}
    preds = {}
    print(f"{'model':16s} {'acc':>6s} {'f1':>6s}")
    for name, m in models.items():
        joblib.dump(m, ROOT / "models" / f"{name}.joblib")
        preds[name] = m.predict(X_eval)
        print(f"{name:16s} {accuracy_score(y_eval, preds[name]):6.3f} "
              f"{f1_score(y_eval, preds[name]):6.3f}")

    base_slices = slice_f1(preds["baseline"], X_eval, y_eval)
    for name in ["candidate_good", "candidate_bad"]:
        cand = slice_f1(preds[name], X_eval, y_eval)
        deltas = sorted(
            ((cand[k][0] - base_slices[k][0], k, cand[k][1]) for k in cand if k in base_slices)
        )
        print(f"\nWorst slice F1 changes vs baseline: {name}")
        for d, (col, val), n in deltas[:4]:
            print(f"  {col}={val:25s} {d:+.3f}  (n={n})")


if __name__ == "__main__":
    main()


       