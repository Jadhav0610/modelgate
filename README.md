# ModelGate

[![Tests](https://github.com/Jadhav0610/modelgate/actions/workflows/tests.yml/badge.svg)](https://github.com/Jadhav0610/modelgate/actions/workflows/tests.yml)

**A CI gate that blocks ML model regressions hiding inside averages.**

A new model can improve overall accuracy while quietly breaking for one group of users. ModelGate compares a candidate model against the current baseline on a fixed evaluation set, checks every data slice, and fails the pull request when a regression is statistically clear.

## Demo

| Good candidate: passes | Bad candidate: fails |
|---|---|
| ![passing PR](docs/pr-pass.png) | ![failing PR](docs/pr-fail.png) |

The failing candidate **looks fine overall** (accuracy +0.003, F1 +0.014 vs baseline). A gate that checked only averages would have approved it. ModelGate caught it on slices:

![gate report](docs/fail-summary.png)

| Slice | n | Baseline F1 | Candidate F1 | Diff | 95% CI |
|---|---|---|---|---|---|
| workclass=Self-emp-inc | 400 | 0.771 | 0.060 | -0.711 | [-0.768, -0.653] |
| occupation=Exec-managerial | 1496 | 0.782 | 0.755 | -0.027 | [-0.048, -0.004] |

The second failure is a side effect: the label bug in one segment also degraded a related one. Results are identical on a Windows laptop and on GitHub's Linux runners (fixed seed, pinned scikit-learn).

## How it works

1. Both models predict on the same held-out evaluation set.
2. Metrics are computed overall and for every slice (a value of a chosen column, e.g. `workclass=Self-emp-inc`). Missing values form their own slice.
3. For each check, a **paired bootstrap** resamples rows with replacement (1,000 times), scoring both models on the same rows each time, to get a 95% confidence interval for `candidate - baseline`.
4. A check **fails only if** the drop exceeds the tolerance **and** the whole interval is below zero. A big drop on a tiny slice can be noise, and a significant but trivial drop may not matter.
5. Slices with fewer than `min_support` rows are listed as "not judged" instead of guessed at.
6. Exit code: `0` pass, `1` regression found, `2` configuration error.

The report is written to the GitHub Actions job summary.

## Quick start

```bash
pip install -e ".[dev]"
pytest

# optional: regenerate the demo models and data (downloads the Adult dataset)
python scripts/make_models.py

modelgate check --baseline models/baseline.joblib --candidate models/candidate_bad.joblib --data data/eval.parquet --config gate.yaml
```

## Configuration (`gate.yaml`)

| Key | Meaning |
|---|---|
| `slice_columns` | Columns to slice by |
| `min_support` | Minimum rows for a slice to be judged |
| `overall_tolerance`, `slice_tolerance` | Allowed drop before a check can fail |
| `n_bootstrap`, `confidence`, `seed` | Bootstrap settings |

Unknown keys raise an error, so a typo can't silently weaken the gate.

## CI setup

`.github/workflows/modelgate.yml` runs on pull requests that change `models/candidate.joblib` or `gate.yaml`. It uses read-only permissions and no secrets. See the open demo pull requests for both outcomes.

## How the demo models were made

- Data: Adult Income (OpenML), binary classification.
- Baseline: small gradient boosting model. Good candidate: the same family trained longer.
- Bad candidate: same as the good one, but 70% of positive training labels in `workclass=Self-emp-inc` were flipped to negative. **This is a simulated labeling bug**, not a real production incident.

## Limitations

- **The regression is synthetic.** It shows the gate works, not how often real regressions look like this.
- Binary classification only. Metrics supported: accuracy and F1.
- **Multiple comparisons:** checking many slices raises the chance of a false alarm. Thresholds need tuning per project.
- Small slices are not judged, so a regression there is invisible.
- Slicing by columns like sex or race is a quality check, not a fairness audit.
- **Security:** `joblib` files can execute code when loaded. The workflow has no secrets and read-only permissions, but untrusted model files from forks remain a real risk.
- Models are committed to the repo for simplicity. A real setup would pull them from a model registry.
- Latency and model-size checks are not implemented.
- If the check is marked as required, the path filter can leave pull requests that don't touch the candidate model pending.

## Project layout

```
src/modelgate/   config, evaluate, compare (bootstrap + gate rule), report, cli
scripts/         make_models.py (demo data and models)
tests/           pytest suite (17 tests)
```