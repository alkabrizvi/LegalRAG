"""FastAPI endpoints for Legal RAG chat, hybrid retrieval, documents, and sessions."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generation.groq_client import GroqConfigurationError, GroqServiceError
from app.ingestion.file_detector import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import (
    delete_indexed_document,
    ingest_raw_text,
    ingest_uploaded_file,
    ingest_url,
    run_ingestion_pipeline,
)
from app.retrieval.metadata_filter import RetrievalFilter
from app.services import get_service_container

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["legal-rag"])


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    session_id: str | None = None
    document_id: str | None = None
    section: str | None = None
    year: int | None = None
    top_k: int | None = Field(default=None, ge=1, le=15)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    session_id: str | None = None
    document_id: str | None = None
    section: str | None = None
    year: int | None = None
    top_k: int | None = Field(default=6, ge=1, le=20)


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class IngestRequest(BaseModel):
    use_cached_processed: bool = False
    force_reindex: bool = False


class TextIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=10, max_length=500000)
    document_type: str | None = Field(default="statute", max_length=60)
    year: int | None = Field(default=None, ge=1800, le=2100)
    force_reindex: bool = True


class UrlIngestRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000)
    title: str | None = Field(default=None, max_length=200)
    document_type: str | None = Field(default="statute", max_length=60)
    year: int | None = Field(default=None, ge=1800, le=2100)
    force_reindex: bool = True


@router.get("/health")
def health_check() -> dict[str, Any]:
    """Return system readiness, vector store stats, and Groq configuration status."""
    settings = get_settings()
    container = get_service_container()
    container.initialize()
    assert container.store is not None

    api_key = (settings.groq_api_key or "").strip()
    groq_configured = bool(api_key and api_key != "your_groq_api_key_here")

    return {
        "status": "ok",
        "indexed_chunks": container.store.count(),
        "parent_sections": len(container.parent_map),
        "documents": container.store.list_indexed_documents(),
        "embedding_model": settings.embedding_model,
        "embedding_dimension": settings.embedding_dimension,
        "groq_model": settings.groq_model,
        "groq_configured": groq_configured,
    }


@router.get("/documents")
def list_documents() -> dict[str, Any]:
    """List all indexed legal documents available for metadata filtering."""
    container = get_service_container()
    container.initialize()
    assert container.store is not None
    return {"documents": container.store.list_indexed_documents()}


@router.post("/retrieve")
def retrieve_passages(payload: RetrieveRequest) -> dict[str, Any]:
    """Run regex detection + hybrid semantic/BM25 retrieval + parent context recovery."""
    container = get_service_container()
    pipeline = container.get_pipeline()

    explicit_filter = RetrievalFilter(
        document_id=payload.document_id,
        section=payload.section,
        year=payload.year,
    )
    contexts, patterns, applied = pipeline.retrieve_contexts(
        query=payload.query,
        top_k=payload.top_k,
        explicit_filter=explicit_filter,
    )
    sources_dicts = [c.to_citation_dict() for c in contexts]
    patterns_dict = patterns.to_dict()
    applied_dict = {
        "document_id": applied.document_id or "all",
        "section": applied.section or "",
        "year": applied.year or "",
    }

    memory_state: dict[str, Any] | None = None
    if payload.session_id:
        summary_answer = (
            f"**Retrieval-Only Mode:** Found **{len(sources_dicts)}** grounded legal passages "
            "matching your query. Expand the citations below to inspect the statutory text."
        )
        container.memory.add_exchange(
            payload.session_id,
            payload.query,
            summary_answer,
            metadata={
                "sources": sources_dicts,
                "detected_patterns": patterns_dict,
                "applied_filters": applied_dict,
                "mode": "retrieve",
            },
        )
        memory_state = container.memory.get_memory_state(payload.session_id)

    result: dict[str, Any] = {
        "query": payload.query,
        "sources": sources_dicts,
        "detected_patterns": patterns_dict,
        "applied_filters": applied_dict,
    }
    if memory_state is not None:
        result["session_id"] = payload.session_id
        result["memory"] = memory_state
    return result


@router.post("/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    """Answer a legal research question using hybrid retrieval, memory, and Groq LLM."""
    container = get_service_container()
    pipeline = container.get_pipeline()

    explicit_filter = RetrievalFilter(
        document_id=payload.document_id,
        section=payload.section,
        year=payload.year,
    )

    try:
        response = pipeline.ask(
            question=payload.question,
            session_id=payload.session_id,
            explicit_filter=explicit_filter,
            top_k=payload.top_k,
        )
        return response.to_dict()
    except GroqConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GroqServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled error during /api/chat: %s", exc)
        raise HTTPException(status_code=500, detail=f"Internal server error: {exc}") from exc


@router.get("/sessions")
def list_sessions(limit: int = 50) -> dict[str, Any]:
    """List persisted chat sessions ordered by most recently updated."""
    container = get_service_container()
    return {"sessions": container.memory.list_sessions(limit=limit)}


@router.post("/sessions")
def create_session(payload: CreateSessionRequest | None = None) -> dict[str, Any]:
    """Create a new chat session."""
    container = get_service_container()
    title = (payload.title if payload and payload.title else None) or "New Legal Session"
    sid = container.memory.create_session(title=title)
    return {
        "session_id": sid,
        "memory": container.memory.get_memory_state(sid),
    }


@router.patch("/sessions/{session_id}")
def rename_session(session_id: str, payload: RenameSessionRequest) -> dict[str, Any]:
    """Rename a saved chat session."""
    container = get_service_container()
    renamed = container.memory.rename_session(session_id, payload.title)
    if not renamed:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": session_id,
        "memory": container.memory.get_memory_state(session_id),
    }


@router.get("/sessions/{session_id}/history")
def get_session_history(session_id: str) -> dict[str, Any]:
    """Retrieve conversation history and memory state for the specified session."""
    container = get_service_container()
    return {
        "session_id": session_id,
        "memory": container.memory.get_memory_state(session_id),
        "messages": container.memory.get_messages_serialized(session_id),
    }


@router.post("/sessions/{session_id}/clear")
def clear_session_history(session_id: str) -> dict[str, Any]:
    """Clear conversation history and active memory for the specified session."""
    container = get_service_container()
    cleared = container.memory.clear_session(session_id)
    return {
        "session_id": session_id,
        "cleared": cleared,
        "memory": container.memory.get_memory_state(session_id),
    }


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    """Delete a saved chat session and its history."""
    container = get_service_container()
    deleted = container.memory.delete_session(session_id)
    return {"session_id": session_id, "deleted": deleted}


@router.delete("/documents/{document_id}")
def remove_document(document_id: str) -> dict[str, Any]:
    """Delete an indexed document from ChromaDB and reload runtime retrieval caches."""
    result = delete_indexed_document(document_id)
    container = get_service_container()
    container.initialize(force_reload=True)
    return {
        **result,
        "parent_sections": len(container.parent_map),
    }


@router.post("/ingest")
def trigger_ingestion(payload: IngestRequest) -> dict[str, Any]:
    """Run incremental ingestion/indexing and refresh runtime retrieval caches."""
    summary = run_ingestion_pipeline(
        use_cached_processed=payload.use_cached_processed,
        force_reindex=payload.force_reindex,
    )
    container = get_service_container()
    container.initialize(force_reload=True)
    return {
        **summary,
        "parent_sections": len(container.parent_map),
    }


def _build_metadata_overrides(
    document_name: str | None = None,
    document_type: str | None = None,
    year: int | None = None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if document_name and document_name.strip():
        overrides["document_name"] = document_name.strip()
    if document_type and document_type.strip():
        overrides["document_type"] = document_type.strip()
    if year is not None:
        overrides["year"] = year
    return overrides


@router.post("/ingest/upload")
async def ingest_upload_files(
    files: list[UploadFile] = File(...),
    document_name: str | None = Form(default=None),
    document_type: str | None = Form(default="statute"),
    year: int | None = Form(default=None),
    force_reindex: bool = Form(default=True),
) -> dict[str, Any]:
    """Upload and ingest one or more files (PDF, DOCX, TXT, MD, CSV, JSON, HTML, XML)."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for ingestion.")

    settings = get_settings()
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for idx, upload in enumerate(files):
        raw_name = Path(upload.filename or f"document_{idx + 1}.txt").name
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name).strip("_") or f"document_{idx + 1}.txt"
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file format '{ext}' for '{raw_name}'. "
                    f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                ),
            )

        content = await upload.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{raw_name}' is empty.")

        dest_path = settings.raw_data_dir / safe_name
        dest_path.write_bytes(content)

        # Apply custom document_name only when uploading a single file (multi-file uses each filename)
        custom_name = document_name if (len(files) == 1) else None
        overrides = _build_metadata_overrides(
            document_name=custom_name,
            document_type=document_type,
            year=year,
        )
        try:
            summary = ingest_uploaded_file(
                file_path=dest_path,
                force_reindex=force_reindex,
                metadata_overrides=overrides,
            )
            results.append(summary)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Ingestion failed for %s: %s", safe_name, exc)
            raise HTTPException(status_code=500, detail=f"Failed ingesting '{raw_name}': {exc}") from exc

    container = get_service_container()
    container.initialize(force_reload=True)
    assert container.store is not None

    return {
        "success": True,
        "files_ingested": len(results),
        "results": results,
        "indexed_chunks": container.store.count(),
        "parent_sections": len(container.parent_map),
        "documents": container.store.list_indexed_documents(),
    }


@router.post("/ingest/text")
def ingest_text_payload(payload: TextIngestRequest) -> dict[str, Any]:
    """Ingest raw pasted legal text or notes directly into the RAG index."""
    overrides = _build_metadata_overrides(
        document_name=payload.title,
        document_type=payload.document_type,
        year=payload.year,
    )
    try:
        summary = ingest_raw_text(
            title=payload.title,
            text=payload.text,
            force_reindex=payload.force_reindex,
            metadata_overrides=overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Text ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Text ingestion failed: {exc}") from exc

    container = get_service_container()
    container.initialize(force_reload=True)
    assert container.store is not None
    return {
        "success": True,
        **summary,
        "indexed_chunks": container.store.count(),
        "parent_sections": len(container.parent_map),
        "documents": container.store.list_indexed_documents(),
    }


@router.post("/ingest/url")
def ingest_url_payload(payload: UrlIngestRequest) -> dict[str, Any]:
    """Fetch and ingest a web page, remote PDF, JSON, or text document by URL."""
    overrides = _build_metadata_overrides(
        document_name=payload.title,
        document_type=payload.document_type,
        year=payload.year,
    )
    try:
        summary = ingest_url(
            url=payload.url,
            title=payload.title,
            force_reindex=payload.force_reindex,
            metadata_overrides=overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("URL ingestion failed for %s: %s", payload.url, exc)
        raise HTTPException(status_code=502, detail=f"Failed fetching/ingesting URL: {exc}") from exc

    container = get_service_container()
    container.initialize(force_reload=True)
    assert container.store is not None
    return {
        "success": True,
        **summary,
        "indexed_chunks": container.store.count(),
        "parent_sections": len(container.parent_map),
        "documents": container.store.list_indexed_documents(),
    }
