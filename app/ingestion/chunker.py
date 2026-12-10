"""Hierarchical and semantic chunking for legal documents."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.ingestion.metadata_extractor import sanitize_chroma_metadata

logger = logging.getLogger(__name__)

# Matches start of a numbered section/article, Form, Preamble, or First Schedule row
_SECTION_BOUNDARY_RE = re.compile(
    r"^(?:"
    r"(?:\[Marginal Note:\s*(?P<marginal>[^\]]+)\]\s*\n)?(?:\d+\[)?(?P<sec_num>\d+[A-Z]{0,2})\.\s+(?P<sec_rest>.+)|"
    r"(?P<form>FORM\s+No\.\s*\d+)\b.*|"
    r"(?P<preamble>PREAMBLE)\b.*|"
    r"Section:\s*(?P<tbl_sec>[^\s|]+)\s*\|.*"
    r")"
)
_SUBSECTION_RE = re.compile(r"^\s*\((\d+[A-Z]?)\)\s")
_CLAUSE_RE = re.compile(r"^\s*\(([a-z]{1,2})\)\s")
_PART_LINE_RE = re.compile(r"^(?:\d+\[)?PART\s+([IVXLC]+[A-Z]?)\b(.*)$", re.IGNORECASE)
_CHAPTER_LINE_RE = re.compile(r"^CHAPTER\s+([IVXLC]+)\b(.*)$", re.IGNORECASE)
_SCHEDULE_LINE_RE = re.compile(
    r"^(?:THE\s+)?(FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE\b",
    re.IGNORECASE,
)


def _deterministic_id(prefix: str, content_key: str) -> str:
    digest = hashlib.sha1(content_key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _build_parent_sections(page_docs: list[Document]) -> list[Document]:
    """Group sequential page-level Documents into coherent hierarchical Parent Sections."""
    if not page_docs:
        return []

    parents: list[Document] = []

    # Group pages by document_id while keeping page order
    by_doc: dict[str, list[Document]] = {}
    for doc in page_docs:
        did = str(doc.metadata.get("document_id", "unknown"))
        by_doc.setdefault(did, []).append(doc)

    for doc_id, docs in by_doc.items():
        docs.sort(key=lambda d: int(d.metadata.get("page_number", 0)))

        current_lines: list[str] = []
        current_meta: dict = dict(docs[0].metadata)
        current_pages: list[int] = []
        pending_marginal: str = ""
        current_title: str = ""
        active_part = str(docs[0].metadata.get("part", ""))
        active_chapter = str(docs[0].metadata.get("chapter", ""))
        active_schedule = str(docs[0].metadata.get("schedule", ""))
        active_section = str(docs[0].metadata.get("section", ""))

        def flush_parent() -> None:
            nonlocal current_lines, current_pages, current_title
            body = "\n".join(current_lines).strip()
            if not body:
                current_lines = []
                current_pages = []
                current_title = ""
                return

            p_start = min(current_pages) if current_pages else int(current_meta.get("page_number", 1))
            p_end = max(current_pages) if current_pages else p_start
            sec_label = active_section or current_meta.get("section", "") or "intro"
            parent_key = f"{doc_id}|{active_schedule}|{active_chapter}|{sec_label}|p{p_start}-{p_end}|{body[:120]}"
            parent_id = _deterministic_id(f"{doc_id}_p", parent_key)

            meta = sanitize_chroma_metadata(
                {
                    **current_meta,
                    "part": active_part,
                    "schedule": active_schedule,
                    "chapter": active_chapter,
                    "section": str(sec_label),
                    "section_title": current_title,
                    "page_number": p_start,
                    "page_end": p_end,
                    "chunk_id": parent_id,
                    "parent_chunk_id": parent_id,
                    "chunk_level": "parent",
                }
            )
            parents.append(Document(page_content=body, metadata=meta))
            current_lines = []
            current_pages = []
            current_title = ""

        for page_doc in docs:
            pnum = int(page_doc.metadata.get("page_number", 1))
            lines = page_doc.page_content.splitlines()
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                if not line:
                    i += 1
                    continue

                # Track structural headings
                if m := _SCHEDULE_LINE_RE.match(line):
                    flush_parent()
                    active_schedule = f"{m.group(1).title()} Schedule"
                    active_chapter = ""
                    current_meta = dict(page_doc.metadata)
                    current_lines.append(line)
                    current_pages.append(pnum)
                    i += 1
                    continue

                if m := _PART_LINE_RE.match(line):
                    flush_parent()
                    rest = m.group(2).strip(" .—-")
                    active_part = f"Part {m.group(1).upper()}" + (f" — {rest.title()}" if rest and len(rest) < 70 else "")
                    current_meta = dict(page_doc.metadata)
                    current_lines.append(line)
                    current_pages.append(pnum)
                    i += 1
                    continue

                if m := _CHAPTER_LINE_RE.match(line):
                    flush_parent()
                    rest = m.group(2).strip(" .—-")
                    active_chapter = f"Chapter {m.group(1).upper()}" + (f" — {rest.title()}" if rest and len(rest) < 70 else "")
                    current_meta = dict(page_doc.metadata)
                    current_lines.append(line)
                    current_pages.append(pnum)
                    i += 1
                    continue

                # Capture marginal note right before a section
                if line.startswith("[Marginal Note:") and line.endswith("]"):
                    pending_marginal = line[len("[Marginal Note:"):-1].strip()
                    i += 1
                    continue

                # Check section / article / form / schedule-table row boundary
                # Look ahead one line if marginal note was consumed
                m_sec = _SECTION_BOUNDARY_RE.match(line)
                # Guard against footnote lines ("1. Subs. by...") or list numbers in Seventh Schedule unless new section
                is_footnote_line = line.startswith("[Amendments/Footnotes:") or (
                    m_sec and m_sec.group("sec_num") and any(
                        line.startswith(f"{n}. {kw}")
                        for n in range(1, 20)
                        for kw in ("Subs.", "Ins.", "Omitted", "Added", "The words", "Substituted")
                    )
                )

                if m_sec and not is_footnote_line:
                    # Group multiple schedule table rows into reasonably sized sections (avoid 1-line parent chunks)
                    if m_sec.group("tbl_sec"):
                        if len(current_lines) >= 12 or (current_lines and not current_lines[-1].startswith("Section:")):
                            flush_parent()
                            current_meta = dict(page_doc.metadata)
                        if not current_lines:
                            active_section = f"Schedule Sec. {m_sec.group('tbl_sec')}"
                            current_title = "Classification of Offences"
                        current_lines.append(line)
                        current_pages.append(pnum)
                        i += 1
                        continue

                    flush_parent()
                    current_meta = dict(page_doc.metadata)
                    if m_sec.group("sec_num"):
                        active_section = m_sec.group("sec_num")
                        rest_text = m_sec.group("sec_rest") or ""
                        # Constitution articles have inline title before em-dash ("Name and territory.—...")
                        if "—" in rest_text[:120]:
                            current_title = rest_text.split("—", 1)[0].strip(" .")
                        elif pending_marginal:
                            current_title = pending_marginal
                    elif m_sec.group("form"):
                        active_section = m_sec.group("form")
                        current_title = active_section
                    elif m_sec.group("preamble"):
                        active_section = "Preamble"
                        current_title = "Preamble"

                    if pending_marginal:
                        current_lines.append(f"[Section Title: {pending_marginal}]")
                        pending_marginal = ""
                    current_lines.append(line)
                    current_pages.append(pnum)
                    i += 1
                    continue

                if pending_marginal:
                    current_lines.append(f"[Section Title: {pending_marginal}]")
                    pending_marginal = ""

                current_lines.append(line)
                current_pages.append(pnum)
                i += 1

        flush_parent()

    logger.info("Constructed %d hierarchical parent sections", len(parents))
    return parents


def _format_context_prefix(meta: dict) -> str:
    """Create a concise structural header prepended to child chunks for retrieval clarity."""
    parts = [str(meta.get("document_name", "")).strip()]
    if meta.get("schedule"):
        parts.append(str(meta["schedule"]))
    if meta.get("part"):
        parts.append(str(meta["part"]))
    if meta.get("chapter"):
        parts.append(str(meta["chapter"]))
    if meta.get("section"):
        prefix = "Article" if meta.get("document_type") == "constitution" and str(meta["section"])[0].isdigit() else "Section"
        sec_str = str(meta["section"])
        if sec_str.startswith(("Form", "Preamble", "Schedule")):
            parts.append(sec_str)
        else:
            parts.append(f"{prefix} {sec_str}")
    if meta.get("section_title"):
        parts.append(str(meta["section_title"]))
    parts.append(f"Page {meta.get('page_number', '')}")
    return "[" + " | ".join(p for p in parts if p) + "]"


def build_hierarchical_semantic_chunks(
    page_docs: list[Document],
    embeddings: Embeddings,
    parent_store_path: Path | None = None,
) -> tuple[list[Document], dict[str, Document]]:
    """Run hierarchical parent grouping + SemanticChunker + RecursiveCharacterTextSplitter."""
    settings = get_settings()
    parents = _build_parent_sections(page_docs)

    semantic_splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=settings.semantic_breakpoint_threshold_type,
        breakpoint_threshold_amount=settings.semantic_breakpoint_threshold_amount,
        sentence_split_regex=r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n+",
        min_chunk_size=300,
    )
    pre_splitter = RecursiveCharacterTextSplitter(
        chunk_size=3600,
        chunk_overlap=200,
        separators=["\n\n", "\n(", "\n", ". ", " "],
    )
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        separators=["\n(", "\nProvided that", "\nExplanation", "\n\n", "\n", ". ", " ", ""],
    )

    child_chunks: list[Document] = []
    parent_map: dict[str, Document] = {}

    for p_idx, parent in enumerate(parents, start=1):
        if p_idx % 250 == 0:
            logger.info("Chunking progress: %d/%d parent sections processed", p_idx, len(parents))
        parent_id = str(parent.metadata["chunk_id"])
        parent_map[parent_id] = parent
        raw_text = parent.page_content.strip()

        # Short/medium sections stay intact as one semantic unit
        if len(raw_text) <= settings.min_semantic_split_chars:
            raw_pieces = [raw_text]
        elif raw_text.lstrip().startswith("Section:"):
            # Schedule classification tables are already structured row-by-row
            raw_pieces = [p.strip() for p in fallback_splitter.split_text(raw_text) if p.strip()]
        else:
            # Bound ultra-long sections (e.g. 67k Appendix) before SemanticChunker to prevent O(N^2) sentence blowup
            segments = pre_splitter.split_text(raw_text) if len(raw_text) > 4500 else [raw_text]
            raw_pieces = []
            for seg in segments:
                try:
                    sem_docs = semantic_splitter.create_documents([seg])
                    raw_pieces.extend(d.page_content.strip() for d in sem_docs if d.page_content.strip())
                except Exception as exc:
                    logger.warning("SemanticChunker fallback for %s: %s", parent_id, exc)
                    raw_pieces.append(seg)

        # Enforce max chunk size with RecursiveCharacterTextSplitter
        bounded_pieces: list[str] = []
        for piece in raw_pieces:
            if len(piece) > settings.max_chunk_chars:
                bounded_pieces.extend(
                    p.strip() for p in fallback_splitter.split_text(piece) if p.strip()
                )
            else:
                bounded_pieces.append(piece)

        prefix = _format_context_prefix(parent.metadata)
        for idx, piece in enumerate(bounded_pieces):
            subsec = ""
            if m := _SUBSECTION_RE.match(piece):
                subsec = f"({m.group(1)})"
            elif m := _CLAUSE_RE.match(piece):
                subsec = f"({m.group(1)})"

            child_id = f"{parent_id}_c{idx:03d}"
            child_content = f"{prefix}\n{piece}"
            child_meta = sanitize_chroma_metadata(
                {
                    **parent.metadata,
                    "chunk_id": child_id,
                    "parent_chunk_id": parent_id,
                    "chunk_index": idx,
                    "total_subchunks": len(bounded_pieces),
                    "subsection": subsec,
                    "chunk_level": "child",
                }
            )
            child_chunks.append(Document(page_content=child_content, metadata=child_meta))

    if parent_store_path is not None:
        save_parent_store(parent_map, parent_store_path)

    logger.info(
        "Created %d child chunks from %d parent sections",
        len(child_chunks),
        len(parent_map),
    )
    return child_chunks, parent_map


def save_parent_store(parent_map: dict[str, Document], path: Path) -> None:
    """Persist parent chunks to JSON for O(1) parent-context retrieval."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        pid: {"page_content": doc.page_content, "metadata": doc.metadata}
        for pid, doc in parent_map.items()
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d parent chunks to %s", len(payload), path)


def load_parent_store(path: Path) -> dict[str, Document]:
    """Load persisted parent chunks from JSON."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        pid: Document(page_content=val["page_content"], metadata=val["metadata"])
        for pid, val in raw.items()
    }


def load_processed_pages(processed_dir: Path) -> list[Document]:
    """Load cleaned page-level Documents from data/processed/*_cleaned.jsonl."""
    docs: list[Document] = []
    for path in sorted(processed_dir.glob("*_cleaned.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    return docs
