"""
Evaluation utilities for Recall@10, MRR, and case-study task summaries.

Provides standard IR metric functions (used for live evaluation demos) as well
as high-level wrappers over the dynamic case-study calculations in
`utils/calculations.py`.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

from utils.calculations import (
    TrafficWeights,
    compute_alpha_sweep,
    compute_reranker_analysis,
    compute_routing_analysis,
)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int = 10) -> float:
    """Compute Recall@K for a single query."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = list(retrieved_ids)[:k]
    hits = sum(1 for item in top_k if item in rel_set)
    return hits / len(rel_set)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    """Compute Reciprocal Rank (1 / rank_of_first_relevant) for a single query."""
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in rel_set:
            return 1.0 / idx
    return 0.0


def mean_reciprocal_rank(
    ranked_lists: Sequence[Sequence[str]],
    relevant_lists: Sequence[Iterable[str]],
) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a set of queries."""
    if not ranked_lists:
        return 0.0
    rr_scores = [
        reciprocal_rank(retrieved, rel)
        for retrieved, rel in zip(ranked_lists, relevant_lists)
    ]
    return float(np.mean(rr_scores))


def generate_full_case_study_summary(
    weights: TrafficWeights,
    misroute_exact_pct: float = 5.0,
) -> Dict[str, object]:
    """
    Aggregate Task 90.1, 90.2, and 90.3 metrics dynamically from current
    production traffic weights.
    """
    sweep = compute_alpha_sweep(weights)
    routing = compute_routing_analysis(weights, misroute_exact_pct=misroute_exact_pct)
    reranker = compute_reranker_analysis(weights)

    return {
        "weights": weights,
        "sweep": sweep,
        "routing": routing,
        "reranker": reranker,
    }
