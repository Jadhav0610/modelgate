import numpy as np
import pandas as pd
import pytest

from modelgate.evaluate import build_slice_masks, evaluate_model, load_eval


class FixedModel:
    """Stand-in model that returns predefined predictions."""

    def __init__(self, preds):
        self._preds = np.asarray(preds)

    def predict(self, X):
        return self._preds


@pytest.fixture
def data():
    X = pd.DataFrame({"group": ["a"] * 6 + ["b"] * 4, "x": range(10)})
    y = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 0])
    return X, y


def test_perfect_model_overall(data):
    X, y = data
    res = evaluate_model(FixedModel(y), X, y, ["group"], min_support=1)
    assert res.overall["accuracy"] == 1.0
    assert res.overall["f1"] == 1.0
    assert res.overall["n"] == 10


def test_slice_metrics_expose_regression_hidden_in_average(data):
    X, y = data
    preds = y.copy()
    preds[6:] = 1 - y[6:]  # wrong on every row of group b
    res = evaluate_model(FixedModel(preds), X, y, ["group"], min_support=1)
    assert res.overall["accuracy"] == pytest.approx(0.6)
    assert res.slices[("group", "a")].accuracy == 1.0
    assert res.slices[("group", "b")].accuracy == 0.0
    assert res.slices[("group", "b")].n == 4


def test_small_slices_are_skipped_not_scored(data):
    X, y = data
    res = evaluate_model(FixedModel(y), X, y, ["group"], min_support=5)
    assert ("group", "a") in res.slices
    assert ("group", "b") not in res.slices
    assert res.skipped[("group", "b")] == 4


def test_missing_values_form_their_own_slice():
    X = pd.DataFrame({"group": ["a", "a", None, None]})
    masks = build_slice_masks(X, ["group"])
    assert masks[("group", "missing")].sum() == 2
    assert masks[("group", "a")].sum() == 2


def test_load_eval_splits_target(tmp_path):
    df = pd.DataFrame({"g": ["a", None, "b"], "n": [1.0, 2.0, 3.0], "target": [0, 1, 1]})
    path = tmp_path / "eval.parquet"
    df.to_parquet(path)
    X, y = load_eval(path)
    assert "target" not in X.columns
    assert list(y) == [0, 1, 1]
    assert len(X) == 3