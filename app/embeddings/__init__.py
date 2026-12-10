"""Embedding model package."""

from app.embeddings.embedding_model import (
    VerifiedHuggingFaceEmbeddings,
    get_embedding_model,
)

__all__ = ["VerifiedHuggingFaceEmbeddings", "get_embedding_model"]
