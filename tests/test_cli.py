import joblib
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from modelgate.cli import app

runner = CliRunner()


class Threshold:
    """Tiny stand-in model: predicts 1 when x > 0, optionally flipped for one group."""

    def __init__(self, flip_group=None):
        self.flip_group = flip_group

    def predict(self, X):
        p = (X["x"].to_numpy() > 0).astype(int)
        if self.flip_group is not None:
            p = np.where(X["g"].to_numpy() == self.flip_group, 1 - p, p)
        return p


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    df = pd.DataFrame({"x": x, "g": ["a"] * 300 + ["b"] * 100, "target": (x > 0).astype(int)})
    data = tmp_path / "eval.parquet"
    df.to_parquet(data)

    cfg = tmp_path / "gate.yaml"
    cfg.write_text(
        "slice_columns: [g]\nmin_support: 50\nn_bootstrap: 200\n"
        "overall_metrics: [accuracy]\nslice_metric: accuracy\n"
    )
    base = tmp_path / "base.joblib"
    same = tmp_path / "same.joblib"
    bad = tmp_path / "bad.joblib"
    joblib.dump(Threshold(), base)
    joblib.dump(Threshold(), same)
    joblib.dump(Threshold(flip_group="b"), bad)
    return dict(data=data, cfg=cfg, base=base, same=same, bad=bad, tmp=tmp_path)


def run(f, candidate, *extra):
    return runner.invoke(app, ["check", "--baseline", str(f["base"]), "--candidate", str(f[candidate]),
                               "--data", str(f["data"]), "--config", str(f["cfg"]), *extra])


def test_identical_candidate_passes_with_exit_code_0(files):
    res = run(files, "same")
    assert res.exit_code == 0
    assert "ModelGate: PASS" in res.output


def test_regressed_candidate_fails_with_exit_code_1(files):
    res = run(files, "bad")
    assert res.exit_code == 1
    assert "ModelGate: FAIL" in res.output
    assert "g=b" in res.output


def test_report_file_and_github_summary_are_written(files, monkeypatch):
    summary = files["tmp"] / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    out = files["tmp"] / "report.md"
    run(files, "bad", "--report", str(out))
    assert "ModelGate: FAIL" in out.read_text()
    assert "ModelGate: FAIL" in summary.read_text()


def test_bad_config_gives_exit_code_2(files):
    files["cfg"].write_text("slice_tolerence: 0.5\n")
    res = run(files, "same")
    assert res.exit_code == 2