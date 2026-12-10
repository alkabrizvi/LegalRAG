"""Application service container wiring embeddings, ChromaDB, BM25, Hybrid Search, and RAG."""

from __future__ import annotations

import logging
import threading

from langchain_core.documents import Document

from app.config import get_settings
from app.embeddings.embedding_model import get_embedding_model
from app.generation.rag_chain import LegalRAGPipeline
from app.ingestion.chunker import load_parent_store
from app.memory.conversation import ConversationMemoryManager
from app.retrieval.bm25_search import BM25Searcher
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.semantic_search import SemanticSearcher
from app.vectorstore.chroma_store import LegalChromaStore, load_child_chunks_jsonl

logger = logging.getLogger(__name__)


class RAGServiceContainer:
    """Lazy-initialized singleton container for all runtime RAG components."""

    def __init__(self) -> None:
        settings = get_settings()
        self._lock = threading.Lock()
        self.store: LegalChromaStore | None = None
        self.parent_map: dict[str, Document] = {}
        self.bm25_searcher: BM25Searcher | None = None
        self.semantic_searcher: SemanticSearcher | None = None
        self.hybrid_searcher: HybridSearcher | None = None
        self.memory: ConversationMemoryManager = ConversationMemoryManager(
            max_turns=settings.memory_max_turns,
            db_path=settings.chat_history_db_path,
        )
        self.pipeline: LegalRAGPipeline | None = None
        self._initialized = False

    def initialize(self, force_reload: bool = False) -> None:
        with self._lock:
            if self._initialized and not force_reload:
                return
            settings = get_settings()
            embeddings = get_embedding_model()
            self.store = LegalChromaStore(embeddings=embeddings)

            parent_path = settings.processed_data_dir / "parent_chunks.json"
            self.parent_map = load_parent_store(parent_path)

            child_path = settings.processed_data_dir / "child_chunks.jsonl"
            child_docs = load_child_chunks_jsonl(child_path)
            if not child_docs and self.store.count() > 0:
                child_docs = self.store.get_all_chunks_as_documents()

            self.semantic_searcher = SemanticSearcher(self.store)
            self.bm25_searcher = BM25Searcher(child_docs)
            self.hybrid_searcher = HybridSearcher(self.semantic_searcher, self.bm25_searcher)
            self.pipeline = LegalRAGPipeline(
                hybrid_searcher=self.hybrid_searcher,
                parent_map=self.parent_map,
                memory_manager=self.memory,
            )
            self._initialized = True
            logger.info(
                "RAGServiceContainer initialized: %d chroma chunks, %d bm25 docs, %d parent sections",
                self.store.count(),
                len(child_docs),
                len(self.parent_map),
            )

    def get_pipeline(self) -> LegalRAGPipeline:
        if not self._initialized or self.pipeline is None:
            self.initialize()
        assert self.pipeline is not None
        return self.pipeline


_container = RAGServiceContainer()


def get_service_container() -> RAGServiceContainer:
    return _container
