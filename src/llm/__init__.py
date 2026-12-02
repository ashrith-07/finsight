"""LLM factory and exports."""

from __future__ import annotations

from src.llm.agno_model import get_agno_model, get_agno_model_strong
from src.llm.base import LLMClient, LLMError
from src.llm.config import (
    active_models,
    groq_fast_model,
    groq_strong_model,
    has_groq,
    has_openai,
    openai_fast_model,
    openai_strong_model,
)
from src.llm.mock_llm import MockExhaustedError, MockLLMClient, SmartMockLLMClient

_CLIENTS: dict[tuple[str, str], LLMClient] = {}


def get_llm_client(model: str | None = None, tier: str = "fast") -> LLMClient:
    """Provider precedence: ``GROQ_API_KEY`` > ``OPENAI_API_KEY`` > ``SmartMockLLMClient``.

    ``tier="fast"`` serves classification / observations; ``tier="strong"`` serves the
    final analyst synthesis. Clients are cached per (provider, model) so the HTTP
    connection pool is reused across requests.
    """
    if has_groq():
        # Lazy import keeps ``groq`` off the test/CI critical path.
        from src.llm.groq_llm import GroqLLMClient

        mid = model or (groq_strong_model() if tier == "strong" else groq_fast_model())
        key = ("groq", mid)
        if key not in _CLIENTS:
            _CLIENTS[key] = GroqLLMClient(model=mid)
        return _CLIENTS[key]

    if has_openai():
        from src.llm.openai_llm import OpenAILLMClient

        mid = model or (openai_strong_model() if tier == "strong" else openai_fast_model())
        key = ("openai", mid)
        if key not in _CLIENTS:
            _CLIENTS[key] = OpenAILLMClient(model=mid)
        return _CLIENTS[key]

    key = ("mock", "smart")
    if key not in _CLIENTS:
        _CLIENTS[key] = SmartMockLLMClient()
    return _CLIENTS[key]


def reset_llm_clients() -> None:
    """Drop cached clients (tests that flip env vars call this)."""
    _CLIENTS.clear()


__all__ = [
    "LLMClient",
    "LLMError",
    "MockExhaustedError",
    "MockLLMClient",
    "SmartMockLLMClient",
    "active_models",
    "get_agno_model",
    "get_agno_model_strong",
    "get_llm_client",
    "reset_llm_clients",
]
