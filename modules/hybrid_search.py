"""
Hybrid search orchestrator combining Dense retrieval, BM25 keyword search,
and optional Cross-Encoder reranking.

Formula:
    Hybrid Score = alpha * Dense Score + (1 - alpha) * BM25 Score
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import pandas as pd

from modules.bm25_retrieval import BM25Retriever
from modules.dense_retrieval import DenseRetriever
from modules.reranker import CrossEncoderReranker


class HybridSearchEngine:
    """Orchestrates BM25, Dense, Hybrid scoring, and optional Cross-Encoder reranking."""

    def __init__(
        self,
        catalogue_df: pd.DataFrame,
        dense_retriever: DenseRetriever | None = None,
        bm25_retriever: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.catalogue_df = catalogue_df.copy().reset_index(drop=True)
        self.bm25_retriever = bm25_retriever or BM25Retriever(self.catalogue_df)
        self.dense_retriever = dense_retriever or DenseRetriever(self.catalogue_df)
        self.reranker = reranker

    def _build_ranked_frame(
        self,
        dense_norm: np.ndarray,
        dense_raw: np.ndarray,
        bm25_norm: np.ndarray,
        bm25_raw: np.ndarray,
        alpha: float,
        top_k: int,
    ) -> pd.DataFrame:
        alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
        hybrid_scores = alpha_clamped * dense_norm + (1.0 - alpha_clamped) * bm25_norm

        df = self.catalogue_df.copy()
        df["dense_score"] = np.round(dense_norm, 4)
        df["bm25_score"] = np.round(bm25_norm, 4)
        df["hybrid_score"] = np.round(hybrid_scores, 4)
        df["raw_dense_cosine"] = np.round(dense_raw, 4)
        df["raw_bm25_score"] = np.round(bm25_raw, 4)

        df = df.sort_values(
            by=["hybrid_score", "bm25_score", "dense_score"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        return df.head(top_k).reset_index(drop=True)

    def search(
        self,
        query: str,
        alpha: float = 0.5,
        top_k: int = 10,
        use_reranker: bool = False,
        rerank_pool: int = 15,
    ) -> Dict[str, object]:
        """
        Execute live hybrid search plus BM25-only and Dense-only comparisons.
        """
        if not query or not query.strip():
            raise ValueError("Please enter a non-empty search query.")

        t0 = time.perf_counter()
        bm25_norm, bm25_raw = self.bm25_retriever.score(query)
        dense_norm, dense_raw = self.dense_retriever.score(query)

        hybrid_full_pool = self._build_ranked_frame(
            dense_norm,
            dense_raw,
            bm25_norm,
            bm25_raw,
            alpha=alpha,
            top_k=max(top_k, rerank_pool),
        )
        hybrid_top_k = hybrid_full_pool.head(top_k).copy()
        bm25_only = self._build_ranked_frame(
            dense_norm, dense_raw, bm25_norm, bm25_raw, alpha=0.0, top_k=top_k
        )
        dense_only = self._build_ranked_frame(
            dense_norm, dense_raw, bm25_norm, bm25_raw, alpha=1.0, top_k=top_k
        )
        retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

        rerank_latency_ms = 0.0
        reranked_used = False
        rerank_message = "Cross-Encoder reranking not enabled for this search."
        final_results = hybrid_top_k

        if use_reranker:
            if self.reranker is None or not self.reranker.available:
                rerank_message = (
                    self.reranker.status_message
                    if self.reranker is not None
                    else "Cross-Encoder reranker not initialized."
                )
            else:
                reranked_pool_df, rerank_latency_ms, reranked_used, rerank_message = (
                    self.reranker.rerank(query, hybrid_full_pool)
                )
                final_results = reranked_pool_df.head(top_k).copy()

        return {
            "query": query.strip(),
            "alpha": float(np.clip(alpha, 0.0, 1.0)),
            "results": final_results,
            "hybrid_pre_rerank": hybrid_top_k,
            "bm25_only": bm25_only,
            "dense_only": dense_only,
            "retrieval_latency_ms": retrieval_latency_ms,
            "rerank_latency_ms": rerank_latency_ms,
            "total_latency_ms": retrieval_latency_ms + rerank_latency_ms,
            "reranked_used": reranked_used,
            "rerank_message": rerank_message,
        }
