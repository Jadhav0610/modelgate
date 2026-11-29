import numpy as np
import pandas as pd
import pytest

from modelgate.compare import compare_models, is_regression, paired_bootstrap_diff
from modelgate.config import GateConfig, load_config


def make_cfg(**kw):
    base = dict(slice_columns=["g"], min_support=100, n_bootstrap=500,
                overall_metrics=["accuracy"], slice_metric="accuracy",
                overall_tolerance=0.01, slice_tolerance=0.02)
    base.update(kw)
    return GateConfig(**base)


def preds_with_errors(y, wrong_idx):
    p = y.copy()
    p[wrong_idx] = 1 - p[wrong_idx]
    return p


def test_identical_models_pass():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    X = pd.DataFrame({"g": ["a"] * 250 + ["b"] * 250})
    res = compare_models(X, y, y, y, make_cfg())
    assert res.passed
    assert all(c.diff == 0 for c in res.checks)


def test_slice_regression_caught_even_when_overall_improves():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    X = pd.DataFrame({"g": ["a"] * 1800 + ["b"] * 200})
    base = preds_with_errors(y, np.arange(0, 360))                       # a: 80% acc
    cand_wrong = np.concatenate([np.arange(0, 200), np.arange(1800, 1920)])
    cand = preds_with_errors(y, cand_wrong)                              # a: ~89%, b: 40%                              # a: 86%, b: 40%
    res = compare_models(X, y, base, cand, make_cfg())

    overall = [c for c in res.checks if c.scope == "overall"]
    assert overall[0].diff > 0 and not overall[0].failed   # average looks fine
    assert not res.passed
    assert [c.name for c in res.failures] == ["g=b"]       # slice check catches it


def test_noisy_drop_inside_confidence_interval_does_not_fail():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    X = pd.DataFrame({"g": ["b"] * 200})
    base = preds_with_errors(y, np.arange(0, 30))                        # 20 shared + 10 only-base
    cand = preds_with_errors(y, np.concatenate([np.arange(0, 20), np.arange(30, 46)]))  # 20 shared + 16 only-cand
    res = compare_models(X, y, base, cand, make_cfg())
    slice_check = [c for c in res.checks if c.scope == "slice"][0]
    assert slice_check.diff == pytest.approx(-0.03)
    assert slice_check.ci_high > 0      # interval includes zero, so this is plausibly noise
    assert not slice_check.failed


def test_small_slices_are_skipped_not_judged():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    X = pd.DataFrame({"g": ["a"] * 350 + ["b"] * 50})
    res = compare_models(X, y, y, y, make_cfg())
    assert res.skipped == {("g", "b"): 50}
    assert [c.name for c in res.checks if c.scope == "slice"] == ["g=a"]


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300).astype(np.int8)
    base = preds_with_errors(y, np.arange(0, 60)).astype(np.int8)
    cand = preds_with_errors(y, np.arange(0, 30)).astype(np.int8)
    point, lo, hi = paired_bootstrap_diff(y, base, cand, "accuracy", 500, 0.95, np.random.default_rng(0))
    assert lo <= point <= hi
    assert point == pytest.approx(0.1)


def test_is_regression_needs_both_size_and_significance():
    assert is_regression(-0.05, -0.01, 0.02)
    assert not is_regression(-0.05, 0.01, 0.02)    # CI includes zero
    assert not is_regression(-0.01, -0.005, 0.02)  # within tolerance


def test_non_binary_labels_rejected():
    X = pd.DataFrame({"g": ["a", "a", "b", "b"]})
    y = np.array([0, 1, 2, 1])
    with pytest.raises(ValueError):
        compare_models(X, y, y, y, make_cfg(min_support=1))


def test_config_rejects_typos_and_bad_values(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("slice_tolerence: 0.1\n")
    with pytest.raises(ValueError):
        load_config(p)
    with pytest.raises(ValueError):
        GateConfig(slice_metric="auc")



