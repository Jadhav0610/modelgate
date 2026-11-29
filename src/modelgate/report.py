"""Render a GateResult as a markdown report."""
from __future__ import annotations

from .compare import CheckResult, GateResult
from .config import GateConfig

HEADER = (
    "| Check | n | Baseline | Candidate | Diff | CI | Status |\n"
    "|---|---|---|---|---|---|---|"
)


def _row(c: CheckResult) -> str:
    status = "FAIL" if c.failed else "ok"
    return (f"| {c.name} | {c.n} | {c.baseline:.3f} | {c.candidate:.3f} | "
            f"{c.diff:+.3f} | [{c.ci_low:+.3f}, {c.ci_high:+.3f}] | {status} |")


def _table(checks) -> str:
    return "\n".join([HEADER, *[_row(c) for c in checks]])


def render_markdown(result: GateResult, cfg: GateConfig, baseline_name: str, candidate_name: str) -> str:
    overall = [c for c in result.checks if c.scope == "overall"]
    slices = [c for c in result.checks if c.scope == "slice"]
    verdict = "PASS" if result.passed else "FAIL"

    lines = [f"# ModelGate: {verdict}", "",
             f"Candidate `{candidate_name}` vs baseline `{baseline_name}`", ""]
    if not result.passed:
        lines += [f"**{len(result.failures)} check(s) failed.**", ""]

    lines += ["## Overall", "", _table(overall), ""]

    failed = sorted((c for c in slices if c.failed), key=lambda c: c.diff)
    if failed:
        lines += ["## Failed slices", "", _table(failed), ""]

    closest = sorted((c for c in slices if not c.failed), key=lambda c: c.diff)[:5]
    if closest:
        lines += ["## Lowest-scoring slices that passed", "", _table(closest), ""]

    if result.skipped:
        skipped = ", ".join(f"{col}={val} (n={n})" for (col, val), n in sorted(result.skipped.items()))
        lines += [f"**Not judged (fewer than {cfg.min_support} rows):** {skipped}", ""]

    lines += [
        "---",
        f"{len(slices)} slices judged on `{cfg.slice_metric}`. "
        f"A check fails only if the drop exceeds its tolerance "
        f"(overall {cfg.overall_tolerance}, slice {cfg.slice_tolerance}) "
        f"and the {cfg.confidence:.0%} paired-bootstrap interval ({cfg.n_bootstrap} resamples) "
        f"is entirely below zero.",
    ]
    return "\n".join(lines) + "\n"