"""Command line interface."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import joblib
import typer

from .compare import compare_models
from .config import load_config
from .evaluate import load_eval
from .report import render_markdown

app = typer.Typer(
    help="Block ML model regressions in CI using per-slice checks.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """ModelGate command line tool."""


@app.command()
def check(
    baseline: Path = typer.Option(..., exists=True, dir_okay=False, help="Baseline model (.joblib)"),
    candidate: Path = typer.Option(..., exists=True, dir_okay=False, help="Candidate model (.joblib)"),
    data: Path = typer.Option(..., exists=True, dir_okay=False, help="Evaluation data (.parquet)"),
    config: Path = typer.Option("gate.yaml", exists=True, dir_okay=False, help="Gate config (YAML)"),
    report: Optional[Path] = typer.Option(None, help="Also write the markdown report to this file"),
) -> None:
    """Compare CANDIDATE against BASELINE. Exits with code 1 if the candidate regresses."""
    try:
        cfg = load_config(config)
        X, y = load_eval(data, cfg.target_col)
        # Only load models you trust: joblib files can execute code when loaded.
        base_pred = joblib.load(baseline).predict(X)
        cand_pred = joblib.load(candidate).predict(X)
        result = compare_models(X, y, base_pred, cand_pred, cfg)
    except (ValueError, KeyError) as err:
        typer.secho(f"ModelGate error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    markdown = render_markdown(result, cfg, baseline.name, candidate.name)
    typer.echo(markdown)

    if report is not None:
        report.write_text(markdown, encoding="utf-8")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")  # set automatically in GitHub Actions
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(markdown)

    raise typer.Exit(code=0 if result.passed else 1)