"""Centralized configuration for the Legal RAG system."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw")
    processed_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "processed")
    chroma_persist_dir: Path = Field(default=PROJECT_ROOT / "chroma_db")
    frontend_dir: Path = Field(default=PROJECT_ROOT / "frontend")
    chat_history_db_path: Path = Field(default=PROJECT_ROOT / "data" / "chat_history.db")

    # Conversation memory
    memory_max_turns: int = 10

    # Embedding model (fixed per specification)
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    embedding_dimension: int = 768
    embedding_batch_size: int = 32

    # ChromaDB
    chroma_collection_name: str = "indian_legal_rag"

    # Chunking
    semantic_breakpoint_threshold_type: str = "percentile"
    semantic_breakpoint_threshold_amount: float = 85.0
    max_chunk_chars: int = 1800
    chunk_overlap_chars: int = 200
    min_semantic_split_chars: int = 1200

    # Retrieval
    top_k_semantic: int = 8
    top_k_bm25: int = 8
    top_k_final: int = 6
    rrf_k: int = 60
    use_mmr: bool = True
    mmr_lambda: float = 0.7

    # Groq LLM
    groq_api_key: str = Field(default="")
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 2048
    groq_max_context_chars: int = 18000

    # Logging
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    settings.chat_history_db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure structured application logging."""
    settings = get_settings()
    log_level = getattr(logging, (level or settings.log_level).upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Reduce noisy third-party loggers
    for noisy in ("httpx", "chromadb.telemetry", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger("legal_rag")
