from pathlib import Path

import joblib

from modelgate.evaluate import evaluate_model, load_eval

ROOT = Path(__file__).resolve().parents[1]
X, y = load_eval(ROOT / "data" / "eval.parquet")
model = joblib.load(ROOT / "models" / "baseline.joblib")
res = evaluate_model(model, X, y, ["sex", "workclass", "occupation", "race"], min_support=200)

print(res.overall)
for (col, val), s in sorted(res.slices.items(), key=lambda kv: kv[1].f1)[:5]:
    print(col, val, s.n, round(s.f1, 3))
print("skipped:", res.skipped)