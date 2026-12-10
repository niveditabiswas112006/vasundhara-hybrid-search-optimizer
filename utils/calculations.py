"""
Core dynamic calculation functions for the Vasundhara Auto Parts case study.

All experimental metrics are defined as case-study inputs, and all weighted
totals, optimal alpha selections, routing gains, error simulations, and MRR
comparisons are computed dynamically in Python based on user-configured
production traffic weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Case-Study Constants (Inputs Only — No Precomputed Final Results)
# ---------------------------------------------------------------------------

TOTAL_DEALERS: int = 14_000

LABELLED_QUERY_COUNTS: Dict[str, int] = {
    "Exact": 100,
    "Descriptive": 100,
    "Mixed": 100,
}

TOTAL_LABELLED_QUERIES: int = sum(LABELLED_QUERY_COUNTS.values())

QUERY_TYPES: List[str] = ["Exact", "Descriptive", "Mixed"]

# Professor-supplied Table 90.1 – Recall@10 by α and query type
ALPHA_SWEEP_INPUTS: Dict[str, List[float]] = {
    "alpha": [0.0, 0.3, 0.5, 0.7, 1.0],
    "Exact": [0.97, 0.95, 0.90, 0.78, 0.41],
    "Descriptive": [0.48, 0.66, 0.75, 0.82, 0.85],
    "Mixed": [0.74, 0.84, 0.86, 0.83, 0.71],
}

# Professor-supplied production traffic mix (from case-study table)
PROFESSOR_PRODUCTION_MIX_PCT: Dict[str, float] = {
    "Exact": 45.0,
    "Descriptive": 25.0,
    "Mixed": 30.0,
}

# Professor-supplied Table 90.2 – MRR with and without a cross-encoder reranker on top 10 (α = 0.5)
RERANKER_MRR_INPUTS: Dict[str, Dict[str, float]] = {
    "Exact": {"without": 0.88, "with": 0.86, "latency_ms": 120.0},
    "Descriptive": {"without": 0.52, "with": 0.71, "latency_ms": 120.0},
    "Mixed": {"without": 0.61, "with": 0.74, "latency_ms": 120.0},
}


def compute_optimal_alpha_by_type() -> Dict[str, float]:
    """
    Dynamically determine the optimal alpha for each query type directly from
    the Table 90.1 experimental Recall@10 data.
    """
    alphas = ALPHA_SWEEP_INPUTS["alpha"]
    optimal: Dict[str, float] = {}
    for qtype in QUERY_TYPES:
        recalls = ALPHA_SWEEP_INPUTS[qtype]
        best_idx = int(np.argmax(recalls))
        optimal[qtype] = float(alphas[best_idx])
    return optimal


# Dynamically computed optimal alpha setting per query type
OPTIMAL_ALPHA_BY_TYPE: Dict[str, float] = compute_optimal_alpha_by_type()


def get_table_90_1_dataframe() -> pd.DataFrame:
    """Return Professor's Table 90.1 exactly as specified for UI display."""
    alpha_labels = {
        0.0: "0.0 (BM25 only)",
        0.3: "0.3",
        0.5: "0.5",
        0.7: "0.7",
        1.0: "1.0 (Dense only)",
    }
    return pd.DataFrame(
        {
            "α": [alpha_labels.get(a, f"{a:.1f}") for a in ALPHA_SWEEP_INPUTS["alpha"]],
            "Exact Part Number": ALPHA_SWEEP_INPUTS["Exact"],
            "Descriptive": ALPHA_SWEEP_INPUTS["Descriptive"],
            "Mixed": ALPHA_SWEEP_INPUTS["Mixed"],
        }
    )


def get_table_90_2_dataframe() -> pd.DataFrame:
    """Return Professor's Table 90.2 exactly as specified for UI display."""
    display_names = {
        "Exact": "Exact Part Number",
        "Descriptive": "Descriptive",
        "Mixed": "Mixed",
    }
    rows = []
    for qtype in QUERY_TYPES:
        entry = RERANKER_MRR_INPUTS[qtype]
        rows.append(
            {
                "Query Type": display_names[qtype],
                "MRR Without Reranker": entry["without"],
                "MRR With Reranker": entry["with"],
                "Added Latency": f"{int(entry['latency_ms'])} ms",
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class TrafficWeights:
    """Normalized production traffic weights (summing to 1.0)."""

    exact: float
    descriptive: float
    mixed: float
    is_default_equal: bool = False

    def as_dict(self) -> Dict[str, float]:
        return {
            "Exact": self.exact,
            "Descriptive": self.descriptive,
            "Mixed": self.mixed,
        }


def get_default_equal_weights() -> TrafficWeights:
    """Return exact 1/3 equal weights (33.33% per query type assumption)."""
    third = 1.0 / 3.0
    return TrafficWeights(
        exact=third,
        descriptive=third,
        mixed=third,
        is_default_equal=True,
    )


def get_professor_production_weights() -> TrafficWeights:
    """Return the professor-supplied production mix (45% Exact, 25% Descriptive, 30% Mixed)."""
    return TrafficWeights(
        exact=PROFESSOR_PRODUCTION_MIX_PCT["Exact"] / 100.0,
        descriptive=PROFESSOR_PRODUCTION_MIX_PCT["Descriptive"] / 100.0,
        mixed=PROFESSOR_PRODUCTION_MIX_PCT["Mixed"] / 100.0,
        is_default_equal=False,
    )


def validate_traffic_weights(
    exact_pct: float,
    descriptive_pct: float,
    mixed_pct: float,
    tolerance: float = 0.05,
) -> Tuple[bool, str, TrafficWeights | None]:
    """
    Validate user-supplied traffic percentages and normalize them to weights.

    Args:
        exact_pct: Percentage of Exact queries (0 to 100).
        descriptive_pct: Percentage of Descriptive queries (0 to 100).
        mixed_pct: Percentage of Mixed queries (0 to 100).
        tolerance: Allowed rounding deviation around 100.0%.

    Returns:
        Tuple of (is_valid, message, TrafficWeights or None).
    """
    for label, val in [
        ("Exact", exact_pct),
        ("Descriptive", descriptive_pct),
        ("Mixed", mixed_pct),
    ]:
        if val is None or np.isnan(val):
            return False, f"{label} weight cannot be empty or NaN.", None
        if val < 0.0 or val > 100.0:
            return False, f"{label} weight must be between 0% and 100%.", None

    total = float(exact_pct) + float(descriptive_pct) + float(mixed_pct)
    if abs(total - 100.0) > tolerance:
        return (
            False,
            f"Production traffic weights must add up to 100% (currently {total:.2f}%).",
            None,
        )

    if total <= 0:
        return False, "Total traffic weight must be greater than 0%.", None

    # Check if user entered 33.33 / 33.33 / 33.33 or 33.33 / 33.33 / 33.34
    is_equal_approx = (
        abs(exact_pct - 33.33) <= 0.02
        and abs(descriptive_pct - 33.33) <= 0.02
        and abs(mixed_pct - 33.33) <= 0.02
    )
    if is_equal_approx:
        return True, "Using equal 1/3 (33.33%) default traffic assumption.", get_default_equal_weights()

    return (
        True,
        "Custom production traffic weights applied.",
        TrafficWeights(
            exact=float(exact_pct) / total,
            descriptive=float(descriptive_pct) / total,
            mixed=float(mixed_pct) / total,
            is_default_equal=False,
        ),
    )


def compute_weighted_recall(
    exact_recall: float,
    descriptive_recall: float,
    mixed_recall: float,
    weights: TrafficWeights,
) -> float:
    """
    Compute Weighted Recall@10 using the formula:
    Weighted Recall = (Exact Weight * Exact Recall)
                    + (Descriptive Weight * Descriptive Recall)
                    + (Mixed Weight * Mixed Recall)
    """
    return (
        weights.exact * exact_recall
        + weights.descriptive * descriptive_recall
        + weights.mixed * mixed_recall
    )


def compute_alpha_sweep(weights: TrafficWeights) -> Dict[str, object]:
    """
    Perform Task 90.1 alpha sweep calculations dynamically.

    Returns a dictionary containing the full comparison DataFrame, best single
    alpha, and best single-alpha weighted Recall@10.
    """
    df = pd.DataFrame(
        {
            "Alpha": ALPHA_SWEEP_INPUTS["alpha"],
            "Exact Recall@10": ALPHA_SWEEP_INPUTS["Exact"],
            "Descriptive Recall@10": ALPHA_SWEEP_INPUTS["Descriptive"],
            "Mixed Recall@10": ALPHA_SWEEP_INPUTS["Mixed"],
        }
    )

    df["Weighted Recall@10"] = df.apply(
        lambda row: compute_weighted_recall(
            row["Exact Recall@10"],
            row["Descriptive Recall@10"],
            row["Mixed Recall@10"],
            weights,
        ),
        axis=1,
    )

    best_idx = int(df["Weighted Recall@10"].idxmax())
    best_row = df.loc[best_idx]
    df["Is Best Single Alpha"] = df.index == best_idx

    return {
        "table": df,
        "best_alpha": float(best_row["Alpha"]),
        "best_weighted_recall": float(best_row["Weighted Recall@10"]),
        "best_row": best_row.to_dict(),
    }


def lookup_recall_for_type_and_alpha(query_type: str, alpha: float) -> float:
    """Look up experimental Recall@10 for a given query type and alpha value."""
    if query_type not in QUERY_TYPES:
        raise ValueError(f"Unsupported query type: {query_type}")
    alphas = ALPHA_SWEEP_INPUTS["alpha"]
    if alpha not in alphas:
        raise ValueError(f"Alpha {alpha} not in experimental grid {alphas}")
    idx = alphas.index(alpha)
    return float(ALPHA_SWEEP_INPUTS[query_type][idx])


def compute_routing_analysis(
    weights: TrafficWeights,
    misroute_exact_pct: float = 5.0,
) -> Dict[str, object]:
    """
    Perform Task 90.2 Intelligent Query Routing calculations and misrouting
    error simulation dynamically.
    """
    sweep = compute_alpha_sweep(weights)
    best_single_alpha = sweep["best_alpha"]
    best_single_recall = sweep["best_weighted_recall"]

    # Optimal recall per query type at its dynamically calculated routed alpha
    optimal_alphas = compute_optimal_alpha_by_type()
    per_type_best = {}
    for qtype in QUERY_TYPES:
        opt_alpha = optimal_alphas[qtype]
        opt_recall = lookup_recall_for_type_and_alpha(qtype, opt_alpha)
        single_alpha_recall = lookup_recall_for_type_and_alpha(qtype, best_single_alpha)
        per_type_best[qtype] = {
            "optimal_alpha": opt_alpha,
            "routed_recall": opt_recall,
            "single_alpha_recall": single_alpha_recall,
            "delta_vs_single": opt_recall - single_alpha_recall,
        }

    routed_weighted_recall = compute_weighted_recall(
        per_type_best["Exact"]["routed_recall"],
        per_type_best["Descriptive"]["routed_recall"],
        per_type_best["Mixed"]["routed_recall"],
        weights,
    )

    absolute_gain = routed_weighted_recall - best_single_recall
    pct_improvement = (
        (absolute_gain / best_single_recall) * 100.0 if best_single_recall > 0 else 0.0
    )

    # Error simulator: misroute_exact_pct of Exact queries routed to Descriptive optimal alpha
    err = float(np.clip(misroute_exact_pct / 100.0, 0.0, 1.0))
    exact_correct_recall = lookup_recall_for_type_and_alpha("Exact", optimal_alphas["Exact"])
    exact_misrouted_recall = lookup_recall_for_type_and_alpha("Exact", optimal_alphas["Descriptive"])

    simulated_exact_recall = (1.0 - err) * exact_correct_recall + err * exact_misrouted_recall
    simulated_weighted_recall = compute_weighted_recall(
        simulated_exact_recall,
        per_type_best["Descriptive"]["routed_recall"],
        per_type_best["Mixed"]["routed_recall"],
        weights,
    )
    simulated_gain_vs_single = simulated_weighted_recall - best_single_recall
    simulated_pct_improvement = (
        (simulated_gain_vs_single / best_single_recall) * 100.0
        if best_single_recall > 0
        else 0.0
    )

    # Compute break-even misrouting error percentage where simulated recall == best_single_recall
    # routed_weighted_recall - err * weights.exact * (exact_correct - exact_misrouted) = best_single_recall
    exact_penalty_per_unit = weights.exact * (exact_correct_recall - exact_misrouted_recall)
    if exact_penalty_per_unit > 0:
        breakeven_err_pct = ((routed_weighted_recall - best_single_recall) / exact_penalty_per_unit) * 100.0
    else:
        breakeven_err_pct = 100.0

    # Sweep error rates 0% to 50% for curve visualization
    error_rates = list(range(0, 51, 5))
    error_curve_rows = []
    for rate_pct in error_rates:
        r = rate_pct / 100.0
        ex_rec = (1.0 - r) * exact_correct_recall + r * exact_misrouted_recall
        w_rec = compute_weighted_recall(
            ex_rec,
            per_type_best["Descriptive"]["routed_recall"],
            per_type_best["Mixed"]["routed_recall"],
            weights,
        )
        error_curve_rows.append(
            {
                "Misroute Error (%)": rate_pct,
                "Exact Recall@10": ex_rec,
                "Weighted Routed Recall@10": w_rec,
                "Best Single Alpha Recall@10": best_single_recall,
            }
        )

    return {
        "best_single_alpha": best_single_alpha,
        "best_single_recall": best_single_recall,
        "per_type": per_type_best,
        "routed_weighted_recall": routed_weighted_recall,
        "absolute_gain": absolute_gain,
        "pct_improvement": pct_improvement,
        "misroute_exact_pct": misroute_exact_pct,
        "exact_correct_recall": exact_correct_recall,
        "exact_misrouted_recall": exact_misrouted_recall,
        "simulated_exact_recall": simulated_exact_recall,
        "simulated_weighted_recall": simulated_weighted_recall,
        "simulated_gain_vs_single": simulated_gain_vs_single,
        "simulated_pct_improvement": simulated_pct_improvement,
        "breakeven_err_pct": breakeven_err_pct,
        "error_curve_df": pd.DataFrame(error_curve_rows),
    }


def compute_reranker_analysis(weights: TrafficWeights) -> Dict[str, object]:
    """
    Perform Task 90.3 Cross-Encoder Reranker MRR and latency calculations dynamically.
    """
    w_map = weights.as_dict()

    # Strategy 1: No reranker
    mrr_without = sum(
        w_map[q] * RERANKER_MRR_INPUTS[q]["without"] for q in QUERY_TYPES
    )
    latency_without = 0.0

    # Strategy 2: Rerank ALL query types
    mrr_all = sum(
        w_map[q] * RERANKER_MRR_INPUTS[q]["with"] for q in QUERY_TYPES
    )
    latency_all = sum(
        w_map[q] * RERANKER_MRR_INPUTS[q]["latency_ms"] for q in QUERY_TYPES
    )

    # Strategy 3: Selective reranking (Descriptive + Mixed only; Exact bypasses reranker)
    selective_mrr_by_type = {
        "Exact": RERANKER_MRR_INPUTS["Exact"]["without"],  # 0.88 preserved
        "Descriptive": RERANKER_MRR_INPUTS["Descriptive"]["with"],  # 0.71
        "Mixed": RERANKER_MRR_INPUTS["Mixed"]["with"],  # 0.74
    }
    selective_latency_by_type = {
        "Exact": 0.0,
        "Descriptive": RERANKER_MRR_INPUTS["Descriptive"]["latency_ms"],
        "Mixed": RERANKER_MRR_INPUTS["Mixed"]["latency_ms"],
    }

    mrr_selective = sum(
        w_map[q] * selective_mrr_by_type[q] for q in QUERY_TYPES
    )
    latency_selective = sum(
        w_map[q] * selective_latency_by_type[q] for q in QUERY_TYPES
    )

    mrr_gain_all_vs_none = mrr_all - mrr_without
    mrr_gain_selective_vs_none = mrr_selective - mrr_without
    mrr_gain_selective_vs_all = mrr_selective - mrr_all

    mrr_pct_gain_selective = (
        (mrr_gain_selective_vs_none / mrr_without) * 100.0 if mrr_without > 0 else 0.0
    )
    latency_saved_ms = latency_all - latency_selective
    latency_saved_pct = (latency_saved_ms / latency_all) * 100.0 if latency_all > 0 else 0.0

    per_type_rows = []
    for q in QUERY_TYPES:
        without_val = RERANKER_MRR_INPUTS[q]["without"]
        with_val = RERANKER_MRR_INPUTS[q]["with"]
        sel_val = selective_mrr_by_type[q]
        per_type_rows.append(
            {
                "Query Type": q,
                "Traffic Weight (%)": w_map[q] * 100.0,
                "Without Reranker (MRR)": without_val,
                "With Reranker (MRR)": with_val,
                "Selective Reranker (MRR)": sel_val,
                "Rerank Delta (With - Without)": with_val - without_val,
                "Selective Latency (ms)": selective_latency_by_type[q],
                "Reranked in Selective?": "No (Bypassed)" if q == "Exact" else "Yes",
            }
        )

    strategy_rows = [
        {
            "Strategy": "No Reranker",
            "Weighted MRR": mrr_without,
            "Average Added Latency (ms)": latency_without,
            "MRR Gain vs Baseline": 0.0,
        },
        {
            "Strategy": "Rerank All Queries",
            "Weighted MRR": mrr_all,
            "Average Added Latency (ms)": latency_all,
            "MRR Gain vs Baseline": mrr_gain_all_vs_none,
        },
        {
            "Strategy": "Selective Reranking (Descriptive + Mixed)",
            "Weighted MRR": mrr_selective,
            "Average Added Latency (ms)": latency_selective,
            "MRR Gain vs Baseline": mrr_gain_selective_vs_none,
        },
    ]

    return {
        "mrr_without": mrr_without,
        "mrr_all": mrr_all,
        "mrr_selective": mrr_selective,
        "latency_without": latency_without,
        "latency_all": latency_all,
        "latency_selective": latency_selective,
        "mrr_gain_all_vs_none": mrr_gain_all_vs_none,
        "mrr_gain_selective_vs_none": mrr_gain_selective_vs_none,
        "mrr_gain_selective_vs_all": mrr_gain_selective_vs_all,
        "mrr_pct_gain_selective": mrr_pct_gain_selective,
        "latency_saved_ms": latency_saved_ms,
        "latency_saved_pct": latency_saved_pct,
        "per_type_df": pd.DataFrame(per_type_rows),
        "strategy_df": pd.DataFrame(strategy_rows),
    }


def compute_hybrid_score(dense_score: float, bm25_score: float, alpha: float) -> float:
    """Compute Hybrid Score = alpha * Dense Score + (1 - alpha) * BM25 Score."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    return alpha_clamped * float(dense_score) + (1.0 - alpha_clamped) * float(bm25_score)
