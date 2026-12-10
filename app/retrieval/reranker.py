"""Parent-child context recovery, deduplication, and final ranking."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from app.config import get_settings
from app.retrieval.hybrid_search import ScoredChunk


@dataclass
class RetrievedContext:
    """Final source-grounded legal passage ready for prompt assembly and UI citations."""

    chunk_id: str
    parent_chunk_id: str
    document_id: str
    document_name: str
    document_type: str
    legal_act: str
    year: int
    source: str
    page_number: int
    part: str
    schedule: str
    chapter: str
    section: str
    section_title: str
    subsection: str
    score: float
    supporting_text: str
    matched_excerpt: str

    def to_citation_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "parent_chunk_id": self.parent_chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "legal_act": self.legal_act,
            "year": self.year,
            "source": self.source,
            "page_number": self.page_number,
            "part": self.part,
            "schedule": self.schedule,
            "chapter": self.chapter,
            "section": self.section,
            "section_title": self.section_title,
            "subsection": self.subsection,
            "score": round(self.score, 4),
            "supporting_text": self.supporting_text,
            "matched_excerpt": self.matched_excerpt,
        }


def assemble_parent_contexts(
    scored_chunks: list[ScoredChunk],
    parent_map: dict[str, Document],
    top_k: int | None = None,
    max_parent_chars: int = 2800,
) -> list[RetrievedContext]:
    """Recover full parent section context, deduplicate by parent_chunk_id, and rank."""
    settings = get_settings()
    limit = top_k or settings.top_k_final

    seen_parents: set[str] = set()
    contexts: list[RetrievedContext] = []

    for item in scored_chunks:
        doc = item.document
        meta = doc.metadata or {}
        cid = str(meta.get("chunk_id", ""))
        pid = str(meta.get("parent_chunk_id") or cid)

        if pid in seen_parents:
            continue
        seen_parents.add(pid)

        parent_doc = parent_map.get(pid)
        if parent_doc and len(parent_doc.page_content) <= max_parent_chars:
            full_text = parent_doc.page_content
        elif parent_doc:
            # Parent section is very long (e.g., Definitions Sec. 2); pair header + best child chunk
            header = parent_doc.page_content[:400].strip()
            if doc.page_content in parent_doc.page_content:
                full_text = doc.page_content
            else:
                full_text = f"{header}\n...\n{doc.page_content}"
        else:
            full_text = doc.page_content

        contexts.append(
            RetrievedContext(
                chunk_id=cid,
                parent_chunk_id=pid,
                document_id=str(meta.get("document_id", "")),
                document_name=str(meta.get("document_name", "")),
                document_type=str(meta.get("document_type", "")),
                legal_act=str(meta.get("legal_act", "")),
                year=int(meta.get("year") or 0),
                source=str(meta.get("source", "")),
                page_number=int(meta.get("page_number") or 0),
                part=str(meta.get("part", "")),
                schedule=str(meta.get("schedule", "")),
                chapter=str(meta.get("chapter", "")),
                section=str(meta.get("section", "")),
                section_title=str(meta.get("section_title", "")),
                subsection=str(meta.get("subsection", "")),
                score=float(item.rrf_score),
                supporting_text=full_text.strip(),
                matched_excerpt=doc.page_content.strip(),
            )
        )
        if len(contexts) >= limit:
            break

    return contexts
