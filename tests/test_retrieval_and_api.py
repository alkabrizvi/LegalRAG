"""End-to-end tests for embeddings, ChromaDB persistence, hybrid retrieval, LCEL, memory, and FastAPI."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.config import get_settings
from app.embeddings.embedding_model import get_embedding_model
from app.generation.rag_chain import LegalRAGPipeline
from app.main import app
from app.memory.conversation import ConversationMemoryManager
from app.retrieval.bm25_search import BM25Searcher
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.metadata_filter import RetrievalFilter
from app.retrieval.reranker import assemble_parent_contexts
from app.retrieval.semantic_search import SemanticSearcher
from app.services import get_service_container
from app.vectorstore.chroma_store import LegalChromaStore


def test_embedding_dimension_is_768() -> None:
    emb = get_embedding_model()
    assert emb.verify_dimension("Article 21 protection of life") == 768
    vecs = emb.embed_documents_verified(["Section 173 FIR", "Section 63 electronic record"])
    assert len(vecs) == 2
    assert all(len(v) == 768 for v in vecs)


def test_chroma_persistence_and_duplicate_prevention() -> None:
    settings = get_settings()
    store = LegalChromaStore(embeddings=get_embedding_model())
    total_before = store.count()
    assert total_before > 1000, f"Expected full corpus in ChromaDB, got {total_before}"

    docs = store.list_indexed_documents()
    doc_ids = {d["document_id"] for d in docs}
    assert doc_ids == {"constitution_of_india", "bnss_2023", "bsa_2023"}

    # Re-indexing existing chunks must skip 100% and insert 0 duplicates
    sample_docs = store.get_all_chunks_as_documents()[:5]
    stats = store.index_documents(sample_docs)
    assert stats["inserted"] == 0
    assert stats["skipped"] == 5
    assert store.count() == total_before


def test_hybrid_retrieval_and_parent_context_on_real_legal_queries() -> None:
    container = get_service_container()
    container.initialize()
    assert container.hybrid_searcher is not None
    assert container.semantic_searcher is not None
    assert container.bm25_searcher is not None

    # 1. Constitutional query (Article 21)
    scored_const, patterns_const, _ = container.hybrid_searcher.search(
        "What does Article 21 of the Constitution of India guarantee?"
    )
    assert "21" in patterns_const.articles
    contexts_const = assemble_parent_contexts(scored_const, container.parent_map, top_k=5)
    assert len(contexts_const) > 0
    assert any(
        c.document_id == "constitution_of_india" and c.section == "21"
        for c in contexts_const
    )

    # 2. BNSS query (Section 173 FIR)
    scored_bnss, _, _ = container.hybrid_searcher.search(
        "How is information in cognizable cases or FIR recorded under Section 173 of BNSS?"
    )
    contexts_bnss = assemble_parent_contexts(scored_bnss, container.parent_map, top_k=5)
    assert any(
        c.document_id == "bnss_2023" and c.section == "173"
        for c in contexts_bnss
    )

    # 3. BSA query (Section 63 Electronic records)
    scored_bsa, _, _ = container.hybrid_searcher.search(
        "Explain admissibility of electronic records under Section 63 of Bharatiya Sakshya Adhiniyam"
    )
    contexts_bsa = assemble_parent_contexts(scored_bsa, container.parent_map, top_k=5)
    assert any(
        c.document_id == "bsa_2023" and c.section == "63"
        for c in contexts_bsa
    )

    # 4. Metadata filtering strictly scopes results
    bm25_only = container.bm25_searcher.search(
        "arrest without warrant",
        top_k=5,
        retrieval_filter=RetrievalFilter(document_id="bsa_2023"),
    )
    assert all(d.metadata.get("document_id") == "bsa_2023" for d in bm25_only)

    # 5. EnsembleRetriever builds cleanly
    ensemble = container.hybrid_searcher.build_ensemble_retriever(k=4)
    assert ensemble is not None
    ens_docs = ensemble.invoke("Section 35 BNSS arrest without warrant")
    assert len(ens_docs) > 0


def test_conversation_memory_and_mocked_lcel_chat() -> None:
    container = get_service_container()
    container.initialize()
    memory = ConversationMemoryManager()
    pipeline = LegalRAGPipeline(
        hybrid_searcher=container.hybrid_searcher,
        parent_map=container.parent_map,
        memory_manager=memory,
    )

    # Mock ChatGroq so CI/sandbox passes even without live network/key
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = "Grounded test answer citing Article 21."
    with patch("app.generation.rag_chain.get_groq_llm") as mock_get_llm:
        from langchain_core.runnables import RunnableLambda

        mock_get_llm.return_value = RunnableLambda(
            lambda _inp: "**Direct Answer**\nArticle 21 protects life and personal liberty (Constitution of India, Page 42)."
        )
        resp1 = pipeline.ask("Explain Article 21 of the Constitution")
        assert resp1.session_id
        assert "Article 21" in resp1.answer
        assert len(resp1.sources) > 0

        # Follow-up must rewrite query & retrieve again
        resp2 = pipeline.ask("What about exceptions to it?", session_id=resp1.session_id)
        assert resp2.session_id == resp1.session_id
        assert len(resp2.sources) > 0
        assert len(memory.get_messages_serialized(resp1.session_id)) == 4


def test_fastapi_endpoints_and_frontend_serving() -> None:
    with TestClient(app) as client:
        # Frontend assets
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "NyayaRAG" in r_html.text

        r_css = client.get("/static/style.css")
        assert r_css.status_code == 200

        r_js = client.get("/static/script.js")
        assert r_js.status_code == 200

        # Health & Documents
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        hdata = r_health.json()
        assert hdata["status"] == "ok"
        assert hdata["embedding_dimension"] == 768
        assert hdata["indexed_chunks"] > 1000

        r_docs = client.get("/api/documents")
        assert r_docs.status_code == 200
        assert len(r_docs.json()["documents"]) == 3

        # Retrieval endpoint
        r_ret = client.post(
            "/api/retrieve",
            json={"query": "Section 173 BNSS FIR", "top_k": 4},
        )
        assert r_ret.status_code == 200
        rdata = r_ret.json()
        assert len(rdata["sources"]) > 0
        assert "173" in rdata["detected_patterns"]["sections"]

        # Session history & clear
        r_hist = client.get("/api/sessions/test-session-1/history")
        assert r_hist.status_code == 200
        assert "memory" in r_hist.json()
        r_clr = client.post("/api/sessions/test-session-1/clear")
        assert r_clr.status_code == 200

        # Session CRUD lifecycle
        r_create = client.post("/api/sessions", json={"title": "Test Legal Session"})
        assert r_create.status_code == 200
        created_sid = r_create.json()["session_id"]

        r_list = client.get("/api/sessions")
        assert r_list.status_code == 200
        assert any(s["session_id"] == created_sid for s in r_list.json()["sessions"])

        r_rename = client.patch(
            f"/api/sessions/{created_sid}",
            json={"title": "Renamed Session"},
        )
        assert r_rename.status_code == 200
        assert r_rename.json()["memory"]["title"] == "Renamed Session"

        r_del = client.delete(f"/api/sessions/{created_sid}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True


def test_persistent_sqlite_chat_history_and_memory_window(tmp_path) -> None:
    db_file = tmp_path / "test_chat_history.db"
    mem1 = ConversationMemoryManager(max_turns=2, db_path=db_file)
    sid = mem1.create_session()
    mem1.add_exchange(
        sid,
        "What is Article 21?",
        "Article 21 protects life and personal liberty.",
        metadata={
            "detected_patterns": {"legal_acts": ["Constitution of India"], "articles": ["21"]},
            "sources": [{"legal_act": "Constitution of India", "section": "21", "page_number": 42}],
            "latency_ms": 120.5,
        },
    )
    mem1.add_exchange(sid, "What is Section 173 BNSS?", "Section 173 covers FIR registration.")
    mem1.add_exchange(sid, "And Section 35 BNSS?", "Section 35 covers arrest without warrant.")

    # Simulate server restart with a fresh ConversationMemoryManager pointing at the same SQLite DB
    mem2 = ConversationMemoryManager(max_turns=2, db_path=db_file)
    sessions = mem2.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid
    assert sessions[0]["title"] == "What is Article 21?"
    assert sessions[0]["turns"] == 3
    assert "Art. 21" in sessions[0]["memory_topics"]

    serialized = mem2.get_messages_serialized(sid)
    assert len(serialized) == 6
    assert serialized[1]["sources"][0]["section"] == "21"
    assert serialized[1]["latency_ms"] == 120.5

    # Overflow window (max_turns=2 -> 4 recent messages + 1 earlier-conversation SystemMessage)
    recent = mem2.get_recent_messages(sid)
    assert len(recent) == 5
    assert recent[0].type == "system"
    assert "Earlier Conversation Memory" in recent[0].content

    assert mem2.clear_session(sid) is True
    assert mem2.get_messages_serialized(sid) == []
    assert mem2.delete_session(sid) is True
    assert mem2.list_sessions() == []
