"""
Query-type routing module (Task 90.2 & selective reranking policy).

Classifies incoming dealer queries into Exact, Descriptive, or Mixed,
then maps them to optimal retrieval alpha and selective reranking rules:
- Exact:       alpha = 0.0 (Pure BM25),   rerank = False
- Descriptive: alpha = 1.0 (Pure Dense),  rerank = True
- Mixed:       alpha = 0.5 (Balanced),    rerank = True
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict

from utils.calculations import OPTIMAL_ALPHA_BY_TYPE


# Matches typical spare-part SKUs: VAP-BRK-4012, 0986AB1234, BOSCH-1234, etc.
PART_NUMBER_REGEX = re.compile(
    r"\b(?:[A-Za-z]{2,6}-\d{2,6}|[A-Za-z]{2,5}-[A-Za-z0-9]{2,6}-\d{2,6}|(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9-]{6,})\b"
)

VEHICLE_OR_SPEC_HINTS = {
    "swift", "dzire", "baleno", "creta", "i20", "nexon", "scorpio", "bolero",
    "city", "innova", "fortuner", "ertiga", "altroz", "harrier", "verna",
    "pulsar", "classic", "activa", "wagonr", "alto", "tiago", "punch", "thar",
    "maruti", "suzuki", "hyundai", "tata", "mahindra", "honda", "toyota", "bajaj",
}


@dataclass(frozen=True)
class RoutingDecision:
    """Routing decision for a dealer search query."""

    query_type: str
    optimal_alpha: float
    should_rerank: bool
    detected_part_numbers: list[str]
    reason: str


def classify_query_heuristic(query: str) -> RoutingDecision:
    """
    Lightweight deterministic query classifier for low-latency production routing.

    Rules:
    1. If query contains part number(s) and minimal extra words -> Exact (alpha=0.0).
    2. If query contains part number(s) OR vehicle model + symptom/part terms -> Mixed (alpha=0.5).
    3. Otherwise -> Descriptive (alpha=1.0).
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return RoutingDecision(
            query_type="Descriptive",
            optimal_alpha=OPTIMAL_ALPHA_BY_TYPE["Descriptive"],
            should_rerank=True,
            detected_part_numbers=[],
            reason="Empty query defaults to Descriptive.",
        )

    part_matches = PART_NUMBER_REGEX.findall(cleaned)
    tokens = re.findall(r"[a-zA-Z0-9-]+", cleaned.lower())

    # Remove detected part numbers from remaining tokens to inspect surrounding context
    lower_parts = {p.lower() for p in part_matches}
    non_part_tokens = [t for t in tokens if t not in lower_parts]

    has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", cleaned))
    has_vehicle_hint = any(tok in VEHICLE_OR_SPEC_HINTS for tok in non_part_tokens)

    if part_matches:
        if len(non_part_tokens) <= 1:
            qtype = "Exact"
            reason = (
                f"Detected exact part code ({', '.join(part_matches)}) with minimal context; "
                "route to Pure BM25 (alpha=0.0) and skip Cross-Encoder reranker."
            )
        else:
            qtype = "Mixed"
            reason = (
                f"Detected part code ({', '.join(part_matches)}) combined with descriptive/vehicle terms; "
                "route to balanced hybrid (alpha=0.5) with Cross-Encoder reranking."
            )
    elif has_vehicle_hint or has_year:
        qtype = "Mixed"
        reason = (
            "Detected vehicle model/year identifier combined with part description; "
            "route to balanced hybrid (alpha=0.5) with Cross-Encoder reranking."
        )
    else:
        qtype = "Descriptive"
        reason = (
            "Natural-language symptom/component query without exact SKU or vehicle code; "
            "route to Pure Dense (alpha=1.0) with Cross-Encoder reranking."
        )

    return RoutingDecision(
        query_type=qtype,
        optimal_alpha=OPTIMAL_ALPHA_BY_TYPE[qtype],
        should_rerank=(qtype != "Exact"),
        detected_part_numbers=part_matches,
        reason=reason,
    )


def get_routing_policy_table() -> Dict[str, Dict[str, object]]:
    """Return the structured routing policy summary for UI display."""
    return {
        "Exact": {
            "optimal_alpha": OPTIMAL_ALPHA_BY_TYPE["Exact"],
            "retrieval_mode": "Pure BM25 (Exact Keyword/SKU Matching)",
            "use_reranker": False,
            "rationale": "Preserves exact alphanumeric SKU matches without semantic drift or latency overhead.",
        },
        "Descriptive": {
            "optimal_alpha": OPTIMAL_ALPHA_BY_TYPE["Descriptive"],
            "retrieval_mode": "Pure Dense Embeddings",
            "use_reranker": True,
            "rationale": "Captures synonyms, symptoms, and natural-language dealer phrasing; reranker boosts MRR.",
        },
        "Mixed": {
            "optimal_alpha": OPTIMAL_ALPHA_BY_TYPE["Mixed"],
            "retrieval_mode": "Balanced Hybrid (50% Dense + 50% BM25)",
            "use_reranker": True,
            "rationale": "Combines vehicle/year exact tokens with semantic part descriptions; reranker refines ranking.",
        },
    }
