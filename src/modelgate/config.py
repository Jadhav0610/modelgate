"""Gate configuration loaded from YAML, with validation."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

SUPPORTED_METRICS = ("accuracy", "f1")


@dataclass
class GateConfig:
    target_col: str = "target"
    slice_columns: list = field(default_factory=list)
    min_support: int = 200
    n_bootstrap: int = 1000
    confidence: float = 0.95
    seed: int = 42
    overall_metrics: list = field(default_factory=lambda: ["accuracy", "f1"])
    overall_tolerance: float = 0.01
    slice_metric: str = "f1"
    slice_tolerance: float = 0.02

    def __post_init__(self):
        for m in [*self.overall_metrics, self.slice_metric]:
            if m not in SUPPORTED_METRICS:
                raise ValueError(f"Unsupported metric '{m}'. Choose from {SUPPORTED_METRICS}.")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.overall_tolerance < 0 or self.slice_tolerance < 0:
            raise ValueError("tolerances must be >= 0")
        if self.min_support < 1 or self.n_bootstrap < 1:
            raise ValueError("min_support and n_bootstrap must be >= 1")


def load_config(path) -> GateConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - {f.name for f in fields(GateConfig)}
    if unknown:
        # Catches typos like 'slice_tolerence' instead of silently ignoring them.
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return GateConfig(**raw)


    