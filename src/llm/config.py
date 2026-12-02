"""Single source of truth for LLM model selection.

Groq retired the Llama 3.x "versatile"/"instant" models from the free tier; the
current free, tool-calling-capable models are OpenAI's open-weight
``gpt-oss`` family. We split work across two models because Groq rate-limits
**per model** (tokens-per-minute), so using two models doubles the usable budget:

* **fast**   — ``openai/gpt-oss-20b``  : classifier, observations, sentiment, tool loops.
* **strong** — ``openai/gpt-oss-120b`` : final analyst synthesis + Agno team leader.

Every id can be overridden from the environment; deprecated ids found in the
environment (e.g. an old ``GROQ_MODEL=llama-3.3-70b-versatile`` on a deployed
Space) are ignored with a warning instead of breaking every request.
"""

from __future__ import annotations

import os

from src.logging_config import get_logger

logger = get_logger("llm.config")

GROQ_FAST_DEFAULT = "openai/gpt-oss-20b"
GROQ_STRONG_DEFAULT = "openai/gpt-oss-120b"

OPENAI_FAST_DEFAULT = "gpt-4o-mini"
OPENAI_STRONG_DEFAULT = "gpt-4o"

# Ids Groq has decommissioned or moved off the free tier. Ignored when found in env.
_GROQ_RETIRED = frozenset(
    {
        "llama-3.3-70b-versatile",
        "llama-3.1-70b-versatile",
        "llama-3.1-8b-instant",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
        "gemma-7b-it",
        "deepseek-r1-distill-llama-70b",
    }
)

_warned: set[str] = set()


def _env(*names: str) -> str:
    for n in names:
        v = os.environ.get(n, "").strip()
        if v:
            return v
    return ""


def _valid_groq_id(mid: str) -> bool:
    if not mid:
        return False
    low = mid.lower()
    # ``LLM_MODEL`` historically held OpenAI ids like ``gpt-4o-mini`` — not served by Groq.
    if low.startswith("gpt-"):
        return False
    if low in _GROQ_RETIRED:
        if low not in _warned:
            _warned.add(low)
            logger.warning(
                "Ignoring retired Groq model id from environment: %s (using gpt-oss default)", mid
            )
        return False
    return True


def has_groq() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def has_openai() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY", "").strip())


def provider() -> str:
    """``groq`` | ``openai`` | ``mock`` — Groq wins when both keys are present."""
    if has_groq():
        return "groq"
    if has_openai():
        return "openai"
    return "mock"


def groq_fast_model() -> str:
    mid = _env("GROQ_MODEL", "LLM_MODEL")
    return mid if _valid_groq_id(mid) else GROQ_FAST_DEFAULT


def groq_strong_model() -> str:
    mid = _env("GROQ_STRONG_MODEL", "GROQ_TEAM_MODEL")
    return mid if _valid_groq_id(mid) else GROQ_STRONG_DEFAULT


def openai_fast_model() -> str:
    return _env("OPENAI_MODEL", "LLM_MODEL") or OPENAI_FAST_DEFAULT


def openai_strong_model() -> str:
    return _env("OPENAI_STRONG_MODEL") or OPENAI_STRONG_DEFAULT


def groq_fallback_chain(primary: str) -> list[str]:
    """Primary first, then the other gpt-oss model (separate TPM bucket)."""
    chain: list[str] = []
    for m in (primary, GROQ_FAST_DEFAULT, GROQ_STRONG_DEFAULT):
        if m and m not in chain:
            chain.append(m)
    return chain


def is_reasoning_model(model_id: str) -> bool:
    """Reasoning models spend hidden tokens before answering — budget ``max_tokens`` accordingly."""
    low = (model_id or "").lower()
    return any(k in low for k in ("gpt-oss", "qwen3", "-r1", "o1", "o3", "o4"))


def reasoning_effort() -> str:
    eff = _env("LLM_REASONING_EFFORT").lower()
    return eff if eff in {"low", "medium", "high"} else "low"


def active_models() -> dict[str, str]:
    """Human-readable snapshot for ``/health`` and the UI status chip."""
    p = provider()
    if p == "groq":
        return {"provider": "groq", "fast": groq_fast_model(), "strong": groq_strong_model()}
    if p == "openai":
        return {"provider": "openai", "fast": openai_fast_model(), "strong": openai_strong_model()}
    return {"provider": "mock", "fast": "deterministic", "strong": "deterministic"}
