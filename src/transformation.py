"""Inference-motivated match-state transformation for iteration 2.

Inference from iteration 1: the same six-over score can represent very different
chase difficulty depending on the target. The raw representation therefore omits
target context. This module is the feedback step: it derives target-relative
features that did not exist in the iteration-1 dataset.
"""

from __future__ import annotations

import pandas as pd


PRESSURE_FEATURES = ["legal_balls_remaining", "runs_remaining", "required_run_rate"]


def add_pressure_features(states: pd.DataFrame) -> pd.DataFrame:
    """Add target-relative state fields that are available at the six-over mark."""
    required = {"target_runs", "runs_after_six", "scheduled_legal_balls", "legal_balls_after_six"}
    missing = required - set(states.columns)
    if missing:
        raise ValueError(f"Cannot derive chase pressure; missing {sorted(missing)}")
    already = set(PRESSURE_FEATURES) & set(states.columns)
    if already:
        raise ValueError(f"Iteration-1 data already contains transformed fields: {sorted(already)}")

    transformed = states.copy()
    transformed["legal_balls_remaining"] = (
        transformed.scheduled_legal_balls - transformed.legal_balls_after_six.astype(int)
    )
    transformed["runs_remaining"] = transformed.target_runs - transformed.runs_after_six.astype(int)
    transformed["required_run_rate"] = (
        transformed.runs_remaining * 6.0 / transformed.legal_balls_remaining
    )
    if transformed.legal_balls_remaining.le(0).any():
        raise ValueError("Nonpositive legal balls remaining after transformation")
    if transformed["required_run_rate"].isna().any() or transformed["required_run_rate"].lt(0).any():
        raise ValueError("Invalid required-run-rate values after transformation")
    if len(transformed) != len(states):
        raise ValueError("Transformation changed the number of match rows")
    return transformed
