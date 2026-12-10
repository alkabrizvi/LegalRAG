"""Sentence Transformer embedding integration and dimension validation."""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_settings

logger = logging.getLogger(__name__)


class VerifiedHuggingFaceEmbeddings(HuggingFaceEmbeddings):
    """HuggingFaceEmbeddings wrapper that verifies expected embedding dimensions."""

    expected_dimension: int = 768

    def verify_dimension(self, sample_text: str = "Legal provision verification probe.") -> int:
        """Compute a single probe embedding and verify its dimension."""
        vector = self.embed_query(sample_text)
        dim = len(vector)
        if dim != self.expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.expected_dimension}, got {dim} "
                f"for model {self.model_name}"
            )
        return dim

    def embed_documents_verified(self, texts: list[str]) -> list[list[float]]:
        """Generate document embeddings in batches and validate every vector dimension."""
        if not texts:
            return []
        vectors = self.embed_documents(texts)
        for idx, vec in enumerate(vectors):
            if len(vec) != self.expected_dimension:
                raise ValueError(
                    f"Vector at index {idx} has dimension {len(vec)}, "
                    f"expected {self.expected_dimension}"
                )
        return vectors


@lru_cache(maxsize=1)
def get_embedding_model() -> VerifiedHuggingFaceEmbeddings:
    """Return a cached VerifiedHuggingFaceEmbeddings instance (768-dim)."""
    settings = get_settings()
    logger.info("Loading embedding model: %s", settings.embedding_model)
    embeddings = VerifiedHuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"local_files_only": _is_cached_locally(settings.embedding_model)},
        encode_kwargs={
            "batch_size": settings.embedding_batch_size,
            "normalize_embeddings": True,
        },
        expected_dimension=settings.embedding_dimension,
    )
    dim = embeddings.verify_dimension()
    logger.info("Verified embedding model %s (dim=%d)", settings.embedding_model, dim)
    return embeddings


def _is_cached_locally(model_name: str) -> bool:
    """Check if the HuggingFace model exists in the local cache to work offline seamlessly."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "config.json")
        return cached is not None
    except Exception:
        return False
