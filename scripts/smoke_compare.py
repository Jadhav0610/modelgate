from pathlib import Path

import joblib

from modelgate.compare import compare_models
from modelgate.config import load_config
from modelgate.evaluate import evaluate_model, load_eval

ROOT = Path(__file__).resolve().parents[1]
cfg = load_config(ROOT / "gate.yaml")
X, y = load_eval(ROOT / "data" / "eval.parquet", cfg.target_col)

preds = {}
for name in ["baseline", "candidate_good", "candidate_bad"]:
    model = joblib.load(ROOT / "models" / f"{name}.joblib")
    preds[name] = evaluate_model(model, X, y, cfg.slice_columns, cfg.min_support).preds

for name in ["candidate_good", "candidate_bad"]:
    res = compare_models(X, y, preds["baseline"], preds[name], cfg)
    print(f"\n{name}: {'PASS' if res.passed else 'FAIL'}")
    for c in res.checks:
        if c.scope == "overall" or c.failed:
            print(f"  {c.name:28s} {c.diff:+.3f}  CI[{c.ci_low:+.3f}, {c.ci_high:+.3f}]  "
                  f"n={c.n}  {'FAILED' if c.failed else 'ok'}")