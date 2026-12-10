"""Persistent ChromaDB vector store with duplicate prevention and incremental indexing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import get_settings
from app.embeddings.embedding_model import VerifiedHuggingFaceEmbeddings, get_embedding_model

logger = logging.getLogger(__name__)


class LegalChromaStore:
    """Manages persistent ChromaDB storage, incremental indexing, and duplicate prevention."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str | None = None,
        embeddings: VerifiedHuggingFaceEmbeddings | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir or settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection_name
        self.embeddings = embeddings or get_embedding_model()

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.vectorstore = Chroma(
            client=self._client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
        )

    @property
    def collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(self.collection_name)

    def count(self) -> int:
        """Return total indexed chunks in ChromaDB."""
        return self.collection.count()

    def get_indexed_file_hashes(self) -> dict[str, str]:
        """Return mapping of document_id -> file_hash currently stored in ChromaDB."""
        total = self.count()
        if total == 0:
            return {}
        # Fetch metadata only (fast)
        data = self.collection.get(include=["metadatas"])
        mapping: dict[str, str] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            did = str(meta.get("document_id", ""))
            fhash = str(meta.get("file_hash", ""))
            if did and fhash:
                mapping[did] = fhash
        return mapping

    def get_existing_chunk_ids(self) -> set[str]:
        """Return set of chunk IDs already present in ChromaDB."""
        total = self.count()
        if total == 0:
            return set()
        data = self.collection.get(include=[])
        return set(data.get("ids") or [])

    def delete_document(self, document_id: str) -> None:
        """Remove all chunks belonging to document_id."""
        self.collection.delete(where={"document_id": document_id})
        logger.info("Deleted existing chunks for document_id=%s", document_id)

    def index_documents(
        self,
        chunks: list[Document],
        batch_size: int | None = None,
        force_reindex: bool = False,
    ) -> dict[str, int]:
        """Incrementally index child chunks into ChromaDB, preventing duplicates."""
        if not chunks:
            return {"inserted": 0, "skipped": 0, "total": self.count()}

        # Verify embedding dimension before any insertion
        self.embeddings.verify_dimension()

        settings = get_settings()
        bs = batch_size or settings.embedding_batch_size

        existing_hashes = self.get_indexed_file_hashes()
        existing_ids = self.get_existing_chunk_ids()

        # Group incoming chunks by document_id to handle updates cleanly
        by_doc: dict[str, list[Document]] = {}
        for chunk in chunks:
            did = str(chunk.metadata.get("document_id", "unknown"))
            by_doc.setdefault(did, []).append(chunk)

        to_insert: list[Document] = []
        skipped = 0

        for doc_id, doc_chunks in by_doc.items():
            incoming_hash = str(doc_chunks[0].metadata.get("file_hash", ""))
            if force_reindex and doc_id in existing_hashes:
                self.delete_document(doc_id)
                existing_ids = self.get_existing_chunk_ids()
            elif (
                doc_id in existing_hashes
                and incoming_hash
                and existing_hashes[doc_id] != incoming_hash
            ):
                logger.info("File hash changed for %s; reindexing document", doc_id)
                self.delete_document(doc_id)
                existing_ids = self.get_existing_chunk_ids()

            for ch in doc_chunks:
                cid = str(ch.metadata["chunk_id"])
                if cid in existing_ids:
                    skipped += 1
                    continue
                existing_ids.add(cid)
                to_insert.append(ch)

        inserted = 0
        for start in range(0, len(to_insert), bs):
            batch = to_insert[start : start + bs]
            ids = [str(d.metadata["chunk_id"]) for d in batch]
            self.vectorstore.add_documents(documents=batch, ids=ids)
            inserted += len(batch)
            logger.info(
                "Indexed batch %d/%d (%d total inserted)",
                start // bs + 1,
                (len(to_insert) + bs - 1) // bs,
                inserted,
            )

        return {"inserted": inserted, "skipped": skipped, "total": self.count()}

    def get_all_chunks_as_documents(self) -> list[Document]:
        """Reconstruct Document list from ChromaDB (used for BM25 initialization)."""
        total = self.count()
        if total == 0:
            return []
        data = self.collection.get(include=["documents", "metadatas"])
        docs: list[Document] = []
        for text, meta in zip(data.get("documents") or [], data.get("metadatas") or []):
            if text is not None:
                docs.append(Document(page_content=text, metadata=meta or {}))
        return docs

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for each indexed legal document."""
        total = self.count()
        if total == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        summary: dict[str, dict[str, Any]] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            did = str(meta.get("document_id", "unknown"))
            if did not in summary:
                summary[did] = {
                    "document_id": did,
                    "document_name": meta.get("document_name", did),
                    "document_type": meta.get("document_type", ""),
                    "legal_act": meta.get("legal_act", ""),
                    "year": meta.get("year", 0),
                    "source": meta.get("source", ""),
                    "chunk_count": 0,
                }
            summary[did]["chunk_count"] += 1
        return sorted(summary.values(), key=lambda x: str(x["document_name"]))


def save_child_chunks_jsonl(chunks: list[Document], path: Path) -> None:
    """Persist child chunks to JSONL for fast BM25 loading and inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for ch in chunks:
            fp.write(
                json.dumps(
                    {"page_content": ch.page_content, "metadata": ch.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info("Saved %d child chunks to %s", len(chunks), path)


def load_child_chunks_jsonl(path: Path) -> list[Document]:
    """Load persisted child chunks from JSONL."""
    if not path.exists():
        return []
    docs: list[Document] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    return docs
