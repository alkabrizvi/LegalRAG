"""End-to-end ingestion, chunking, embedding, and ChromaDB indexing pipeline."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.config import get_settings, setup_logging
from app.embeddings.embedding_model import get_embedding_model
from app.ingestion.chunker import (
    build_hierarchical_semantic_chunks,
    load_parent_store,
    load_processed_pages,
    save_parent_store,
)
from app.ingestion.document_loader import (
    build_documents_from_raw_text,
    fetch_url_content,
    load_all_raw_documents,
    load_single_file,
)
from app.vectorstore.chroma_store import (
    LegalChromaStore,
    load_child_chunks_jsonl,
    save_child_chunks_jsonl,
)

logger = logging.getLogger(__name__)


def _merge_and_persist_stores(
    new_children: list[Document],
    new_parents: dict[str, Document],
    target_doc_ids: set[str],
    parent_store_path: Path,
    child_store_path: Path,
) -> tuple[int, int]:
    """Merge newly ingested parent/child documents with existing persisted stores without losing prior corpus."""
    existing_parents = load_parent_store(parent_store_path)
    merged_parents = {
        pid: doc
        for pid, doc in existing_parents.items()
        if str(doc.metadata.get("document_id", "")) not in target_doc_ids
    }
    merged_parents.update(new_parents)
    save_parent_store(merged_parents, parent_store_path)

    existing_children = load_child_chunks_jsonl(child_store_path)
    merged_children = [
        doc
        for doc in existing_children
        if str(doc.metadata.get("document_id", "")) not in target_doc_ids
    ]
    merged_children.extend(new_children)
    save_child_chunks_jsonl(merged_children, child_store_path)
    return len(merged_parents), len(merged_children)


def ingest_page_documents(
    page_docs: list[Document],
    force_reindex: bool = True,
) -> dict[str, Any]:
    """Chunk, embed, merge stores, and index newly loaded page Documents incrementally."""
    if not page_docs:
        raise ValueError("No extractable pages found for ingestion.")

    settings = get_settings()
    parent_store_path = settings.processed_data_dir / "parent_chunks.json"
    child_store_path = settings.processed_data_dir / "child_chunks.jsonl"

    embeddings = get_embedding_model()
    new_children, new_parents = build_hierarchical_semantic_chunks(
        page_docs=page_docs,
        embeddings=embeddings,
        parent_store_path=None,
    )

    target_doc_ids = {
        str(doc.metadata.get("document_id", ""))
        for doc in page_docs
        if doc.metadata.get("document_id")
    }
    total_parents, total_child_store = _merge_and_persist_stores(
        new_children=new_children,
        new_parents=new_parents,
        target_doc_ids=target_doc_ids,
        parent_store_path=parent_store_path,
        child_store_path=child_store_path,
    )

    store = LegalChromaStore(embeddings=embeddings)
    index_stats = store.index_documents(new_children, force_reindex=force_reindex)

    first_meta = page_docs[0].metadata
    summary = {
        "document_id": str(first_meta.get("document_id", "")),
        "document_name": str(first_meta.get("document_name", "")),
        "document_type": str(first_meta.get("document_type", "")),
        "year": first_meta.get("year", 0),
        "cleaned_pages": len(page_docs),
        "parent_sections": len(new_parents),
        "child_chunks": len(new_children),
        "total_parent_sections": total_parents,
        "total_child_store": total_child_store,
        **index_stats,
        "indexed_documents": store.list_indexed_documents(),
    }
    logger.info("Incremental ingestion completed: %s", summary["document_name"])
    return summary


def ingest_uploaded_file(
    file_path: Path,
    force_reindex: bool = True,
    metadata_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest a single uploaded file (PDF, DOCX, TXT, MD, CSV, JSON, HTML, XML)."""
    settings = get_settings()
    page_docs, detected = load_single_file(
        file_path=file_path,
        processed_dir=settings.processed_data_dir,
        metadata_overrides=metadata_overrides,
    )
    summary = ingest_page_documents(page_docs, force_reindex=force_reindex)
    summary["filename"] = detected.filename
    summary["extension"] = detected.extension
    summary["size_bytes"] = detected.size_bytes
    return summary


def ingest_raw_text(
    title: str,
    text: str,
    force_reindex: bool = True,
    metadata_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest raw pasted text or notes directly into the RAG index."""
    settings = get_settings()
    page_docs = build_documents_from_raw_text(
        title=title,
        raw_text=text,
        source_label=f"pasted_text:{title.strip() or 'custom'}",
        processed_dir=settings.processed_data_dir,
        metadata_overrides=metadata_overrides,
    )
    summary = ingest_page_documents(page_docs, force_reindex=force_reindex)
    summary["source_type"] = "text"
    return summary


def ingest_url(
    url: str,
    title: str | None = None,
    force_reindex: bool = True,
    metadata_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch a web page or remote PDF/text/JSON URL and ingest it into the RAG index."""
    settings = get_settings()
    fetched = fetch_url_content(url)
    overrides = dict(metadata_overrides or {})
    if title and title.strip():
        overrides["document_name"] = title.strip()
    elif fetched.get("title") and not overrides.get("document_name"):
        overrides["document_name"] = str(fetched["title"])

    if fetched["kind"] == "pdf_bytes":
        settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
        raw_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(fetched["filename"])).strip("_") or "remote_doc.pdf"
        dest = settings.raw_data_dir / raw_name
        dest.write_bytes(fetched["bytes"])
        summary = ingest_uploaded_file(dest, force_reindex=force_reindex, metadata_overrides=overrides)
        summary["source_type"] = "url_pdf"
        summary["url"] = url
        return summary

    page_docs = build_documents_from_raw_text(
        title=str(overrides.get("document_name") or fetched.get("title") or "Web Document"),
        raw_text=str(fetched.get("text") or ""),
        source_label=url.strip(),
        processed_dir=settings.processed_data_dir,
        metadata_overrides=overrides,
    )
    summary = ingest_page_documents(page_docs, force_reindex=force_reindex)
    summary["source_type"] = "url"
    summary["url"] = url
    return summary


def delete_indexed_document(document_id: str) -> dict[str, Any]:
    """Remove a document from ChromaDB, parent_chunks.json, and child_chunks.jsonl."""
    settings = get_settings()
    parent_store_path = settings.processed_data_dir / "parent_chunks.json"
    child_store_path = settings.processed_data_dir / "child_chunks.jsonl"

    store = LegalChromaStore(embeddings=get_embedding_model())
    store.delete_document(document_id)

    existing_parents = load_parent_store(parent_store_path)
    filtered_parents = {
        pid: doc
        for pid, doc in existing_parents.items()
        if str(doc.metadata.get("document_id", "")) != document_id
    }
    if len(filtered_parents) != len(existing_parents):
        save_parent_store(filtered_parents, parent_store_path)

    existing_children = load_child_chunks_jsonl(child_store_path)
    filtered_children = [
        doc
        for doc in existing_children
        if str(doc.metadata.get("document_id", "")) != document_id
    ]
    if len(filtered_children) != len(existing_children):
        save_child_chunks_jsonl(filtered_children, child_store_path)

    return {
        "deleted_document_id": document_id,
        "total": store.count(),
        "indexed_documents": store.list_indexed_documents(),
    }


def run_ingestion_pipeline(
    use_cached_processed: bool = False,
    force_reindex: bool = False,
) -> dict:
    """Execute Phases 2-6: load/clean -> chunk -> embed -> persist in ChromaDB."""
    settings = get_settings()
    parent_store_path = settings.processed_data_dir / "parent_chunks.json"
    child_store_path = settings.processed_data_dir / "child_chunks.jsonl"

    if use_cached_processed and list(settings.processed_data_dir.glob("*_cleaned.jsonl")):
        logger.info("Loading cleaned pages from %s", settings.processed_data_dir)
        page_docs = load_processed_pages(settings.processed_data_dir)
    else:
        page_docs, _ = load_all_raw_documents(
            settings.raw_data_dir,
            settings.processed_data_dir,
        )

    embeddings = get_embedding_model()
    child_chunks, parent_map = build_hierarchical_semantic_chunks(
        page_docs=page_docs,
        embeddings=embeddings,
        parent_store_path=parent_store_path,
    )
    save_child_chunks_jsonl(child_chunks, child_store_path)

    store = LegalChromaStore(embeddings=embeddings)
    index_stats = store.index_documents(child_chunks, force_reindex=force_reindex)

    summary = {
        "cleaned_pages": len(page_docs),
        "parent_sections": len(parent_map),
        "child_chunks": len(child_chunks),
        **index_stats,
        "indexed_documents": store.list_indexed_documents(),
    }
    logger.info("Pipeline completed: %s", summary)
    return summary


if __name__ == "__main__":
    setup_logging()
    result = run_ingestion_pipeline(use_cached_processed=True)
    print(result)
