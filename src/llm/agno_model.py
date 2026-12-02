"""Agno-native ``Model`` instances for ``Agent`` / ``Team`` (separate from ``LLMClient``).

Imports stay lazy so test runs that only use ``MockLLMClient`` avoid loading Agno model modules.
Model ids come from :mod:`src.llm.config` (Groq ``gpt-oss`` defaults).
"""

from __future__ import annotations

from typing import Any, Optional

from src.llm.config import (
    provider,
    groq_fast_model,
    groq_strong_model,
    has_groq,
    has_openai,
    is_reasoning_model,
    openai_fast_model,
    openai_strong_model,
    reasoning_effort,
)


def _groq(model_id: str) -> Any:
    from agno.models.groq import Groq

    kw: dict[str, Any] = {"id": model_id, "max_retries": 1, "timeout": 45}
    if "gpt-oss" in model_id:
        kw["request_params"] = {"reasoning_effort": reasoning_effort()}
    if is_reasoning_model(model_id):
        kw["max_tokens"] = 2048
    return Groq(**kw)


def get_agno_model() -> Optional[Any]:
    """Agno model for member agents. Priority: Groq key → OpenAI key; ``None`` if neither is set."""
    if has_groq():
        return _groq(groq_fast_model())
    if has_openai():
        from agno.models.openai import OpenAIChat

        return OpenAIChat(id=openai_fast_model())
    return None


def get_agno_model_strong() -> Optional[Any]:
    """Model for ``Team`` coordination; ``None`` when no provider key is configured."""
    if has_groq():
        return _groq(groq_strong_model())
    if has_openai():
        from agno.models.openai import OpenAIChat

        return OpenAIChat(id=openai_strong_model())
    return None


def make_agno_model() -> Optional[Any]:
    """Backward-compatible alias for code paths that still import ``make_agno_model``."""
    return get_agno_model()


def agno_allows_structured_output_with_tools() -> bool:
    """Whether Agno may combine ``output_schema`` + ``structured_outputs`` with ``tools``.

    Groq returns HTTP 400 (*json mode cannot be combined with tool/function calling*)
    when ``response_format`` is set alongside tools — only OpenAI is safe here.
    """
    return provider() == "openai"


__all__ = [
    "agno_allows_structured_output_with_tools",
    "get_agno_model",
    "get_agno_model_strong",
    "make_agno_model",
]


def agent_tool_loops_enabled() -> bool:
    """Whether each specialist agent first runs its own Agno tool-calling loop.

    Off by default for every provider: the deterministic yfinance/numpy pipeline
    is the source of truth for every number (LLMs must never invent prices or
    VaR), the synthesis step writes the prose, and five concurrent tool loops
    blow through free-tier tokens-per-minute in seconds.
    Opt in with ``FINSIGHT_AGENT_REACT=1``.
    """
    import os

    raw = os.environ.get("FINSIGHT_AGENT_REACT", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return False
