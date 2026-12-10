"""BM25 keyword retrieval using LangChain's BM25Retriever."""

from __future__ import annotations

import logging
import re

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.config import get_settings
from app.retrieval.metadata_filter import RetrievalFilter

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\([a-z0-9]+\))*", re.IGNORECASE)


def legal_tokenize(text: str) -> list[str]:
    """Tokenize legal text preserving section numbers, subsections, and statutory terms."""
    return _TOKEN_RE.findall(text.lower())


class BM25Searcher:
    """Keyword-based retriever optimized for exact legal section/article/Act matching."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self._retriever = (
            BM25Retriever.from_documents(
                documents,
                preprocess_func=legal_tokenize,
            )
            if documents
            else None
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> list[Document]:
        """Run BM25 retrieval with optional metadata filtering."""
        if not self._retriever or not self.documents:
            return []
        settings = get_settings()
        k = top_k or settings.top_k_bm25

        # If metadata filter is active, build a fast scoped BM25 or over-fetch and filter
        if retrieval_filter and any(
            [
                retrieval_filter.document_id and retrieval_filter.document_id != "all",
                retrieval_filter.section,
                retrieval_filter.year,
                retrieval_filter.document_type,
                retrieval_filter.chapter,
            ]
        ):
            scoped_docs = [d for d in self.documents if retrieval_filter.matches_document(d)]
            if not scoped_docs:
                return []
            scoped_retriever = BM25Retriever.from_documents(
                scoped_docs,
                preprocess_func=legal_tokenize,
                k=min(k, len(scoped_docs)),
            )
            return scoped_retriever.invoke(query)

        self._retriever.k = min(k, len(self.documents))
        return self._retriever.invoke(query)

    def as_retriever(self, k: int | None = None) -> BM25Retriever | None:
        if self._retriever is None:
            return None
        settings = get_settings()
        self._retriever.k = min(k or settings.top_k_bm25, len(self.documents))
        return self._retriever
