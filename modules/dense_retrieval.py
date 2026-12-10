"""
Dense semantic retrieval module using Sentence Transformers.

Uses `all-MiniLM-L6-v2` to encode spare-part descriptions and dealer queries.
If the model cannot be loaded (e.g., offline environment without cached weights),
falls back gracefully to a TF-IDF dense vector baseline and surfaces a clear status
flag so the UI can warn the user.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.bm25_retrieval import min_max_normalize


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class DenseRetriever:
    """Dense embedding retriever with SentenceTransformer and safe fallback."""

    def __init__(
        self,
        catalogue_df: pd.DataFrame,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.catalogue_df = catalogue_df.copy().reset_index(drop=True)
        self.model_name = model_name
        self.documents = self._build_semantic_documents(self.catalogue_df)

        self.model = None
        self.backend_name = ""
        self.warning_message = ""
        self.doc_embeddings: np.ndarray | None = None
        self.tfidf_vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None

        self._initialize_backend()

    @staticmethod
    def _build_semantic_documents(df: pd.DataFrame) -> List[str]:
        docs: List[str] = []
        for _, row in df.iterrows():
            text = (
                f"Part Number {row.get('part_number', '')}. "
                f"{row.get('part_name', '')} ({row.get('category', '')}). "
                f"Fits {row.get('vehicle_brand', '')} {row.get('vehicle_model', '')} "
                f"years {row.get('model_years', '')}. "
                f"OEM manufacturer {row.get('brand_oem', '')}. "
                f"{row.get('description', '')}"
            )
            docs.append(text)
        return docs

    def _initialize_backend(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            try:
                # Prefer local cache first so sandboxed/offline runs stay fast
                self.model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(self.model_name)

            self.doc_embeddings = self.model.encode(
                self.documents,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self.backend_name = f"SentenceTransformer ({self.model_name})"
        except Exception as exc:
            # Fallback to character/word TF-IDF cosine similarity if model unavailable
            self.model = None
            self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.documents)
            self.backend_name = "TF-IDF Cosine Fallback (SentenceTransformer unavailable)"
            self.warning_message = (
                f"Could not load SentenceTransformer '{self.model_name}' ({exc}). "
                "Using TF-IDF cosine fallback for live demonstration only."
            )

    def score(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute dense similarity scores for all catalogue items.

        Returns:
            Tuple of (normalized_scores in [0, 1], raw_cosine_scores).
        """
        if not query or not query.strip():
            zeros = np.zeros(len(self.catalogue_df), dtype=float)
            return zeros, zeros

        if self.model is not None and self.doc_embeddings is not None:
            query_emb = self.model.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            raw_scores = np.dot(self.doc_embeddings, query_emb[0]).astype(float)
            clipped = np.clip(raw_scores, 0.0, 1.0)
            norm_scores = min_max_normalize(clipped)
            return norm_scores, raw_scores

        # TF-IDF fallback path
        q_vec = self.tfidf_vectorizer.transform([query])
        raw_scores = cosine_similarity(self.tfidf_matrix, q_vec).ravel().astype(float)
        norm_scores = min_max_normalize(np.maximum(raw_scores, 0.0))
        return norm_scores, raw_scores
