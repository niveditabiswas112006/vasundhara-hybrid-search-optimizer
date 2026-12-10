"""
Validation and overfitting analysis module (Task 90.4).

Uses scikit-learn's stratified `train_test_split` to demonstrate splitting the
300 labelled dealer queries (100 Exact, 100 Descriptive, 100 Mixed) into tuning
and unseen validation sets, and computes statistical confidence bounds to show
why small-sample tuning risks overfitting.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.calculations import (
    ALPHA_SWEEP_INPUTS,
    LABELLED_QUERY_COUNTS,
    TrafficWeights,
    compute_alpha_sweep,
)


def build_labelled_query_frame() -> pd.DataFrame:
    """
    Create a structured representation of the 300 labelled queries
    (100 Exact, 100 Descriptive, 100 Mixed) for split simulation.
    """
    rows: List[Dict[str, object]] = []
    idx = 1
    for qtype, count in LABELLED_QUERY_COUNTS.items():
        for i in range(1, count + 1):
            rows.append(
                {
                    "query_id": f"Q-{idx:03d}",
                    "query_type": qtype,
                    "type_index": i,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def simulate_stratified_split(
    validation_fraction: float = 0.30,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Perform a stratified train/validation split using scikit-learn on the 300
    labelled queries and return split counts for visualization.
    """
    df = build_labelled_query_frame()
    val_frac = float(np.clip(validation_fraction, 0.10, 0.50))

    tune_df, val_df = train_test_split(
        df,
        test_size=val_frac,
        stratify=df["query_type"],
        random_state=int(random_state),
    )

    counts_rows = []
    for qtype in ["Exact", "Descriptive", "Mixed"]:
        t_cnt = int((tune_df["query_type"] == qtype).sum())
        v_cnt = int((val_df["query_type"] == qtype).sum())
        counts_rows.append({"Query Type": qtype, "Split": "Tuning (Train)", "Query Count": t_cnt})
        counts_rows.append({"Query Type": qtype, "Split": "Validation (Holdout)", "Query Count": v_cnt})

    return {
        "total_queries": len(df),
        "tuning_count": len(tune_df),
        "validation_count": len(val_df),
        "validation_fraction": val_frac,
        "counts_df": pd.DataFrame(counts_rows),
    }


def compute_recall_confidence_interval(
    recall_proportion: float,
    n_queries: int,
    z: float = 1.96,
) -> Dict[str, float]:
    """
    Compute 95% Wilson score confidence interval for Recall@10 over `n_queries`.
    """
    if n_queries <= 0:
        return {"low": 0.0, "high": 0.0, "half_width": 0.0}
    p = float(np.clip(recall_proportion, 0.0, 1.0))
    denom = 1.0 + (z ** 2) / n_queries
    center = (p + (z ** 2) / (2.0 * n_queries)) / denom
    margin = (
        z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n_queries)) / n_queries) / denom
    )
    return {
        "low": float(max(0.0, center - margin)),
        "high": float(min(1.0, center + margin)),
        "half_width": float(margin),
    }


def simulate_tuning_vs_validation_curves(
    weights: TrafficWeights,
    validation_fraction: float = 0.30,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate an illustrative educational simulation showing how tuning alpha on
    a small subset can show slight optimistic variance compared to an unseen
    validation split. Clearly labelled as a simulation in the UI.
    """
    sweep = compute_alpha_sweep(weights)
    base_df = sweep["table"].copy()

    rng = np.random.default_rng(int(random_state))
    # Larger validation split reduces variance on validation estimate, while small
    # tuning split can over-optimistically favor one point by a few percentage points.
    tune_noise = rng.normal(loc=0.015, scale=0.012, size=len(base_df))
    val_noise = rng.normal(loc=-0.018, scale=0.015 * (0.3 / max(validation_fraction, 0.1)), size=len(base_df))

    base_df["Tuning Recall@10"] = np.clip(base_df["Weighted Recall@10"] + tune_noise, 0.0, 1.0)
    base_df["Validation Recall@10"] = np.clip(base_df["Weighted Recall@10"] + val_noise, 0.0, 1.0)
    return base_df[["Alpha", "Weighted Recall@10", "Tuning Recall@10", "Validation Recall@10"]]
