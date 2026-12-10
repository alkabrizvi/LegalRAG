"""Hybrid retrieval combining ChromaDB semantic search, BM25, EnsembleRetriever, and custom RRF."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document

from app.config import get_settings
from app.nlp.legal_patterns import LegalPatternResult, extract_legal_patterns
from app.retrieval.bm25_search import BM25Searcher
from app.retrieval.metadata_filter import RetrievalFilter, build_effective_filter
from app.retrieval.semantic_search import SemanticSearcher

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    """Child chunk paired with fused RRF score and component ranks."""

    document: Document
    rrf_score: float
    semantic_score: float | None = None
    bm25_rank: int | None = None
    semantic_rank: int | None = None
    exact_match_boost: float = 0.0


class HybridSearcher:
    """Hybrid retriever using EnsembleRetriever + custom RRF with exact legal reference boost."""

    def __init__(
        self,
        semantic_searcher: SemanticSearcher,
        bm25_searcher: BM25Searcher,
    ) -> None:
        self.semantic_searcher = semantic_searcher
        self.bm25_searcher = bm25_searcher

    def build_ensemble_retriever(
        self,
        k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> EnsembleRetriever | None:
        """Construct LangChain EnsembleRetriever combining Chroma and BM25 retrievers."""
        bm25_ret = self.bm25_searcher.as_retriever(k=k)
        if bm25_ret is None:
            return None
        sem_ret = self.semantic_searcher.as_retriever(k=k, retrieval_filter=retrieval_filter)
        return EnsembleRetriever(retrievers=[sem_ret, bm25_ret], weights=[0.55, 0.45])

    def search(
        self,
        query: str,
        top_k: int | None = None,
        explicit_filter: RetrievalFilter | None = None,
        patterns: LegalPatternResult | None = None,
    ) -> tuple[list[ScoredChunk], LegalPatternResult, RetrievalFilter]:
        """Run semantic + BM25 retrieval, fuse via RRF, and apply regex exact-reference boosts."""
        settings = get_settings()
        k_final = top_k or settings.top_k_final
        rrf_k = settings.rrf_k

        parsed = patterns or extract_legal_patterns(query)
        effective_filter = build_effective_filter(explicit_filter, parsed)
        search_query = parsed.expanded_query or query

        sem_results = self.semantic_searcher.search(
            query=search_query,
            top_k=settings.top_k_semantic,
            retrieval_filter=effective_filter,
        )
        bm25_results = self.bm25_searcher.search(
            query=search_query,
            top_k=settings.top_k_bm25,
            retrieval_filter=effective_filter,
        )

        # Fallback: if auto-inferred filter returned nothing, retry without auto-filter
        if not sem_results and not bm25_results and explicit_filter is None and effective_filter.document_id:
            logger.info("No hits under inferred document_id=%s; retrying across all documents", effective_filter.document_id)
            effective_filter = RetrievalFilter()
            sem_results = self.semantic_searcher.search(query=search_query, top_k=settings.top_k_semantic)
            bm25_results = self.bm25_searcher.search(query=search_query, top_k=settings.top_k_bm25)

        fused: dict[str, ScoredChunk] = {}

        for rank, (doc, sim_score) in enumerate(sem_results, start=1):
            cid = str(doc.metadata.get("chunk_id") or hash(doc.page_content))
            entry = fused.setdefault(cid, ScoredChunk(document=doc, rrf_score=0.0))
            entry.rrf_score += 1.0 / (rrf_k + rank)
            entry.semantic_score = sim_score
            entry.semantic_rank = rank

        for rank, doc in enumerate(bm25_results, start=1):
            cid = str(doc.metadata.get("chunk_id") or hash(doc.page_content))
            entry = fused.setdefault(cid, ScoredChunk(document=doc, rrf_score=0.0))
            entry.rrf_score += 1.0 / (rrf_k + rank)
            entry.bm25_rank = rank

        # Boost exact Section / Article matches detected via regex
        target_refs = {ref.upper() for ref in (parsed.sections + parsed.articles)}
        if target_refs:
            for entry in fused.values():
                sec = str(entry.document.metadata.get("section", "")).strip().upper()
                if sec in target_refs:
                    boost = 0.025
                    entry.exact_match_boost = boost
                    entry.rrf_score += boost

        ranked = sorted(fused.values(), key=lambda x: x.rrf_score, reverse=True)
        return ranked[: max(k_final * 2, k_final)], parsed, effective_filter
