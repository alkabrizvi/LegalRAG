"""Complete LangChain LCEL Legal RAG orchestration pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from app.config import get_settings
from app.generation.groq_client import (
    GroqConfigurationError,
    get_groq_llm,
    invoke_with_retry,
)
from app.generation.prompts import LEGAL_RAG_PROMPT, STANDALONE_QUERY_PROMPT
from app.memory.conversation import ConversationMemoryManager
from app.nlp.legal_patterns import LegalPatternResult, extract_legal_patterns
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.metadata_filter import RetrievalFilter
from app.retrieval.reranker import RetrievedContext, assemble_parent_contexts

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Structured output returned by the Legal RAG pipeline."""

    session_id: str
    question: str
    standalone_query: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    detected_patterns: dict[str, Any] = field(default_factory=dict)
    applied_filters: dict[str, Any] = field(default_factory=dict)
    model_used: str = ""
    latency_ms: float = 0.0
    memory: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_contexts_for_prompt(contexts: list[RetrievedContext], max_chars: int) -> str:
    """Format ranked parent contexts into numbered citation blocks within token/char budget."""
    if not contexts:
        return "NO RELEVANT LEGAL PROVISIONS WERE RETRIEVED."

    blocks: list[str] = []
    used_chars = 0
    for idx, ctx in enumerate(contexts, start=1):
        sec_label = ctx.section or "General"
        header = (
            f"[Source {idx}] Document: {ctx.document_name} | "
            f"Act: {ctx.legal_act} ({ctx.year or 'N/A'}) | "
            f"Part/Schedule: {ctx.part or ctx.schedule or 'N/A'} | "
            f"Chapter: {ctx.chapter or 'N/A'} | "
            f"Section/Article: {sec_label} | "
            f"Page: {ctx.page_number}"
        )
        if ctx.section_title:
            header += f" | Title: {ctx.section_title}"
        block = f"{header}\n{ctx.supporting_text}\n"
        if used_chars + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used_chars += len(block)

    return "\n---\n".join(blocks)


class LegalRAGPipeline:
    """End-to-end LCEL Legal RAG pipeline integrating retrieval, memory, and Groq LLM."""

    def __init__(
        self,
        hybrid_searcher: HybridSearcher,
        parent_map: dict[str, Document],
        memory_manager: ConversationMemoryManager | None = None,
    ) -> None:
        self.hybrid_searcher = hybrid_searcher
        self.parent_map = parent_map
        self.memory = memory_manager or ConversationMemoryManager()

    def contextualize_query(
        self,
        question: str,
        chat_history: list[BaseMessage],
    ) -> str:
        """Convert follow-up questions into standalone legal search queries."""
        if not chat_history:
            return question.strip()

        try:
            llm = get_groq_llm(temperature=0.0, max_tokens=200)
            chain = STANDALONE_QUERY_PROMPT | llm | StrOutputParser()
            standalone = invoke_with_retry(
                chain,
                {"chat_history": chat_history, "question": question},
                retries=1,
            ).strip()
            if standalone:
                logger.info("Contextualized follow-up '%s' -> '%s'", question, standalone)
                return standalone
        except GroqConfigurationError:
            # Deterministic fallback when running retrieval-only tests without API key
            pass
        except Exception as exc:
            logger.warning("Query contextualization fallback due to: %s", exc)

        # Fallback: append prior user turn keywords for retrieval continuity
        prior_users = [m.content for m in chat_history if m.type == "human"]
        if prior_users:
            return f"{prior_users[-1]} {question}".strip()
        return question.strip()

    def retrieve_contexts(
        self,
        query: str,
        top_k: int | None = None,
        explicit_filter: RetrievalFilter | None = None,
    ) -> tuple[list[RetrievedContext], LegalPatternResult, RetrievalFilter]:
        """Run regex recognition, hybrid search, metadata filtering, and parent-context assembly."""
        patterns = extract_legal_patterns(query)
        scored, parsed, effective_filter = self.hybrid_searcher.search(
            query=query,
            top_k=top_k,
            explicit_filter=explicit_filter,
            patterns=patterns,
        )
        contexts = assemble_parent_contexts(
            scored_chunks=scored,
            parent_map=self.parent_map,
            top_k=top_k,
        )
        return contexts, parsed, effective_filter

    def build_lcel_generation_chain(
        self,
        model: str | None = None,
        temperature: float | None = None,
    ):
        """Construct the LangChain Expression Language (LCEL) generation chain."""
        settings = get_settings()
        llm = get_groq_llm(model=model, temperature=temperature)

        prepare_inputs = RunnableLambda(
            lambda payload: {
                "context": format_contexts_for_prompt(
                    payload["contexts"],
                    max_chars=settings.groq_max_context_chars,
                ),
                "chat_history": payload["chat_history"],
                "question": payload["question"],
            }
        )
        return (
            RunnablePassthrough()
            | prepare_inputs
            | LEGAL_RAG_PROMPT
            | llm
            | StrOutputParser()
        )

    def ask(
        self,
        question: str,
        session_id: str | None = None,
        explicit_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> RAGResponse:
        """Execute the complete conversational Legal RAG pipeline."""
        start = time.perf_counter()
        settings = get_settings()
        sid = self.memory.create_session(session_id)
        chat_history = self.memory.get_recent_messages(sid)

        standalone_query = self.contextualize_query(question, chat_history)
        contexts, patterns, applied_filter = self.retrieve_contexts(
            query=standalone_query,
            top_k=top_k,
            explicit_filter=explicit_filter,
        )

        chain = self.build_lcel_generation_chain(model=model, temperature=temperature)
        answer = invoke_with_retry(
            chain,
            {
                "contexts": contexts,
                "chat_history": chat_history,
                "question": question,
            },
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        sources_dicts = [c.to_citation_dict() for c in contexts]
        patterns_dict = patterns.to_dict()
        applied_dict = {
            "document_id": applied_filter.document_id or "all",
            "section": applied_filter.section or "",
            "year": applied_filter.year or "",
        }
        model_name = model or settings.groq_model

        self.memory.add_exchange(
            sid,
            question,
            answer,
            metadata={
                "standalone_query": standalone_query,
                "sources": sources_dicts,
                "detected_patterns": patterns_dict,
                "applied_filters": applied_dict,
                "model_used": model_name,
                "latency_ms": round(elapsed_ms, 1),
                "mode": "chat",
            },
        )
        memory_state = self.memory.get_memory_state(sid)

        return RAGResponse(
            session_id=sid,
            question=question,
            standalone_query=standalone_query,
            answer=answer,
            sources=sources_dicts,
            detected_patterns=patterns_dict,
            applied_filters=applied_dict,
            model_used=model_name,
            latency_ms=round(elapsed_ms, 1),
            memory=memory_state,
        )
