"""Groq LLM client wrapper with error, rate-limit, and token-limit handling."""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_groq import ChatGroq

from app.config import get_settings

logger = logging.getLogger(__name__)


class GroqConfigurationError(RuntimeError):
    """Raised when GROQ_API_KEY is missing or invalid."""


class GroqServiceError(RuntimeError):
    """Raised when Groq API fails after retries or hits token/rate limits."""


def get_groq_llm(
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatGroq:
    """Instantiate a configured ChatGroq client reading credentials from .env."""
    settings = get_settings()
    api_key = (settings.groq_api_key or "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise GroqConfigurationError(
            "GROQ_API_KEY is not configured. Please set a valid GROQ_API_KEY in D:\\rag\\.env."
        )

    return ChatGroq(
        groq_api_key=api_key,
        model=model or settings.groq_model,
        temperature=settings.groq_temperature if temperature is None else temperature,
        max_tokens=max_tokens or settings.groq_max_tokens,
        max_retries=2,
    )


def invoke_with_retry(runnable: Any, inputs: dict[str, Any], retries: int = 2) -> str:
    """Invoke an LCEL chain with rate-limit/transient-error handling."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return runnable.invoke(inputs)
        except GroqConfigurationError:
            raise
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "rate" in msg or "429" in msg:
                wait_sec = 2.0 * (attempt + 1)
                logger.warning("Groq rate limit hit; retrying in %.1fs (%s)", wait_sec, exc)
                time.sleep(wait_sec)
                continue
            if "401" in msg or "invalid api key" in msg or "authentication" in msg:
                raise GroqConfigurationError(
                    "Groq API authentication failed. Please verify GROQ_API_KEY in .env."
                ) from exc
            if "context_length" in msg or "token" in msg and "limit" in msg:
                raise GroqServiceError(
                    "Retrieved legal context exceeded the Groq model token limit. "
                    "Try narrowing your document filter or reducing top_k."
                ) from exc
            if attempt < retries:
                logger.warning("Transient Groq error (attempt %d): %s", attempt + 1, exc)
                time.sleep(1.0)
                continue
            break

    raise GroqServiceError(f"Groq generation failed: {last_exc}") from last_exc
