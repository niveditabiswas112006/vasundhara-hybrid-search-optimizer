"""
BM25 keyword retrieval module using rank_bm25.

Preserves exact alphanumeric part-number tokens (e.g., VAP-BRK-4012) while also
indexing individual sub-tokens so both SKU codes and component keywords match.
"""

from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


def tokenize_automotive_text(text: str) -> List[str]:
    """
    Tokenize spare-part text for BM25 while preserving full SKU codes.

    Example: "VAP-BRK-4012 Front Ceramic Brake Pad" ->
    ["vap-brk-4012", "vap", "brk", "4012", "front", "ceramic", "brake", "pad"]
    """
    if not text:
        return []
    lowered = str(text).lower()
    hyphen_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", lowered)
    alnum_tokens = re.findall(r"[a-z0-9]+", lowered)
    # Put full SKU tokens twice? No—keep exact once + split tokens so exact SKUs match strongly
    return hyphen_tokens + alnum_tokens


def min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize non-negative scores into [0.0, 1.0] safely."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return scores
    max_val = float(np.max(scores))
    min_val = float(np.min(scores))
    if max_val <= 0.0:
        return np.zeros_like(scores, dtype=float)
    if np.isclose(max_val, min_val):
        return np.ones_like(scores, dtype=float)
    return (scores - min_val) / (max_val - min_val)


class BM25Retriever:
    """BM25Okapi retriever over a spare-parts catalogue DataFrame."""

    def __init__(self, catalogue_df: pd.DataFrame) -> None:
        self.catalogue_df = catalogue_df.copy().reset_index(drop=True)
        self.documents = self._build_corpus(self.catalogue_df)
        self.tokenized_corpus = [tokenize_automotive_text(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    @staticmethod
    def _build_corpus(df: pd.DataFrame) -> List[str]:
        fields = [
            "part_number",
            "part_name",
            "category",
            "vehicle_brand",
            "vehicle_model",
            "model_years",
            "brand_oem",
            "description",
        ]
        docs: List[str] = []
        for _, row in df.iterrows():
            parts = [str(row.get(col, "")) for col in fields]
            docs.append(" ".join(parts))
        return docs

    def score(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Score all catalogue items for a query.

        Returns:
            Tuple of (normalized_scores in [0, 1], raw_bm25_scores).
        """
        tokens = tokenize_automotive_text(query)
        if not tokens:
            zeros = np.zeros(len(self.catalogue_df), dtype=float)
            return zeros, zeros
        raw_scores = np.asarray(self.bm25.get_scores(tokens), dtype=float)
        # Clip negative IDF artifacts if any, then min-max normalize to [0, 1]
        clipped = np.maximum(raw_scores, 0.0)
        norm_scores = min_max_normalize(clipped)
        return norm_scores, raw_scores
