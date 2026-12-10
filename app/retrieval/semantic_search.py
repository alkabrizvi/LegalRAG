"""Semantic vector retrieval backed by ChromaDB and Sentence Transformers."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

from app.config import get_settings
from app.retrieval.metadata_filter import RetrievalFilter
from app.vectorstore.chroma_store import LegalChromaStore

logger = logging.getLogger(__name__)


class SemanticSearcher:
    """ChromaDB semantic similarity and MMR retriever."""

    def __init__(self, store: LegalChromaStore) -> None:
        self.store = store

    def search(
        self,
        query: str,
        top_k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
        use_mmr: bool | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve semantically similar chunks with relevance scores."""
        settings = get_settings()
        k = top_k or settings.top_k_semantic
        mmr = settings.use_mmr if use_mmr is None else use_mmr
        where = retrieval_filter.to_chroma_where() if retrieval_filter else None

        if self.store.count() == 0:
            return []

        kwargs: dict[str, Any] = {}
        if where:
            kwargs["filter"] = where

        try:
            scored = self.store.vectorstore.similarity_search_with_relevance_scores(
                query,
                k=k,
                **kwargs,
            )
            if mmr and len(scored) > 2:
                mmr_docs = self.store.vectorstore.max_marginal_relevance_search(
                    query,
                    k=k,
                    fetch_k=min(max(k * 3, 12), self.store.count()),
                    lambda_mult=settings.mmr_lambda,
                    **kwargs,
                )
                score_by_id = {
                    str(doc.metadata.get("chunk_id", "")): float(score)
                    for doc, score in scored
                }
                merged: list[tuple[Document, float]] = []
                seen: set[str] = set()
                # Prioritize top similarity hits, then blend MMR diverse hits
                for doc, score in scored:
                    cid = str(doc.metadata.get("chunk_id", ""))
                    if cid not in seen:
                        seen.add(cid)
                        merged.append((doc, float(score)))
                for doc in mmr_docs:
                    cid = str(doc.metadata.get("chunk_id", ""))
                    if cid not in seen:
                        seen.add(cid)
                        merged.append((doc, score_by_id.get(cid, 0.5)))
                return merged[:k]
            return [(doc, float(score)) for doc, score in scored]
        except Exception as exc:
            logger.exception("Semantic search failed (filter=%s): %s", where, exc)
            return []

    def as_retriever(self, k: int | None = None, retrieval_filter: RetrievalFilter | None = None):
        """Return a LangChain VectorStoreRetriever for EnsembleRetriever composition."""
        settings = get_settings()
        search_kwargs: dict[str, Any] = {"k": k or settings.top_k_semantic}
        if retrieval_filter and (where := retrieval_filter.to_chroma_where()):
            search_kwargs["filter"] = where
        return self.store.vectorstore.as_retriever(search_kwargs=search_kwargs)
