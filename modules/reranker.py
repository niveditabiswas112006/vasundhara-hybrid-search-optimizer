"""
Optional Cross-Encoder reranking module using Sentence Transformers.

Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` for live demonstration reranking
of top-K candidate spare parts. If the model cannot be loaded, sets
`available = False` and exposes a clear warning message without fabricating
reranker scores.
"""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np
import pandas as pd


DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Cross-Encoder reranker for top-K hybrid retrieval candidates."""

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> None:
        self.model_name = model_name
        self.model = None
        self.available = False
        self.status_message = ""
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            try:
                self.model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                self.model = CrossEncoder(self.model_name)

            self.available = True
            self.status_message = f"Loaded Cross-Encoder ({self.model_name})."
        except Exception as exc:
            self.model = None
            self.available = False
            self.status_message = (
                f"Cross-Encoder '{self.model_name}' is unavailable ({exc}). "
                "Live reranking is disabled; analytical case-study MRR metrics remain active."
            )

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def rerank(
        self,
        query: str,
        candidates_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, float, bool, str]:
        """
        Rerank candidate rows using the Cross-Encoder model.

        Returns:
            (reranked_df, latency_ms, did_rerank, message)
        """
        if not self.available or self.model is None:
            return candidates_df.copy(), 0.0, False, self.status_message

        if candidates_df.empty:
            return candidates_df.copy(), 0.0, False, "No candidates to rerank."

        pairs = []
        for _, row in candidates_df.iterrows():
            doc_text = (
                f"{row.get('part_number', '')} | {row.get('part_name', '')} | "
                f"{row.get('vehicle_brand', '')} {row.get('vehicle_model', '')} "
                f"({row.get('model_years', '')}) | {row.get('description', '')}"
            )
            pairs.append((query, doc_text))

        start = time.perf_counter()
        raw_logits = np.asarray(self.model.predict(pairs), dtype=float)
        latency_ms = (time.perf_counter() - start) * 1000.0

        reranked = candidates_df.copy()
        reranked["reranker_raw_logit"] = raw_logits
        reranked["reranker_score"] = self._sigmoid(raw_logits)
        reranked = reranked.sort_values("reranker_score", ascending=False).reset_index(drop=True)
        reranked["rank"] = np.arange(1, len(reranked) + 1)

        return reranked, latency_ms, True, f"Reranked {len(reranked)} candidates in {latency_ms:.1f} ms."
