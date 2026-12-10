"""Metadata filter construction and matching for ChromaDB and BM25."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from app.nlp.legal_patterns import LegalPatternResult


@dataclass
class RetrievalFilter:
    """User-specified and regex-assisted retrieval filters."""

    document_id: str | None = None
    section: str | None = None
    year: int | None = None
    document_type: str | None = None
    chapter: str | None = None

    def to_chroma_where(self) -> dict[str, Any] | None:
        """Convert active filter fields into a valid ChromaDB `where` dictionary."""
        clauses: list[dict[str, Any]] = []
        if self.document_id and self.document_id != "all":
            clauses.append({"document_id": {"$eq": self.document_id}})
        if self.section:
            clauses.append({"section": {"$eq": str(self.section).strip().upper()}})
        if self.year:
            clauses.append({"year": {"$eq": int(self.year)}})
        if self.document_type:
            clauses.append({"document_type": {"$eq": self.document_type}})
        if self.chapter:
            clauses.append({"chapter": {"$eq": self.chapter}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def matches_document(self, doc: Document) -> bool:
        """Evaluate the filter in Python against a Document (used for BM25 filtering)."""
        meta = doc.metadata or {}
        if self.document_id and self.document_id != "all":
            if str(meta.get("document_id", "")) != self.document_id:
                return False
        if self.section:
            target = str(self.section).strip().upper()
            actual = str(meta.get("section", "")).strip().upper()
            if actual != target:
                return False
        if self.year:
            if int(meta.get("year") or 0) != int(self.year):
                return False
        if self.document_type:
            if str(meta.get("document_type", "")) != self.document_type:
                return False
        if self.chapter:
            if self.chapter.lower() not in str(meta.get("chapter", "")).lower():
                return False
        return True


def build_effective_filter(
    explicit_filter: RetrievalFilter | None,
    patterns: LegalPatternResult,
) -> RetrievalFilter:
    """Combine explicit UI filters with unambiguous regex-detected document filters."""
    base = explicit_filter or RetrievalFilter()
    document_id = base.document_id
    # Only auto-scope by document_id when the user didn't pick one AND exactly 1 known Act was detected
    if (not document_id or document_id == "all") and len(patterns.inferred_document_ids) == 1:
        document_id = patterns.inferred_document_ids[0]

    return RetrievalFilter(
        document_id=document_id,
        section=base.section,
        year=base.year,
        document_type=base.document_type,
        chapter=base.chapter,
    )
