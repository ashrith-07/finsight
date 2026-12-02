"""Groq implementation. Sole module that imports the ``groq`` SDK.

Groq exposes an OpenAI-compatible chat-completions API. Structured output is
emulated with native JSON mode (``response_format={"type": "json_object"}``)
plus the Pydantic model's JSON schema injected into the system prompt, then
validated on the way out.

Reliability features:

* **Model fail-over** — on rate limits (429 / TPM), retired or unknown models
  we transparently retry the request on the next model in
  :func:`src.llm.config.groq_fallback_chain`. Groq meters TPM per model, so the
  second model usually has head-room.
* **Reasoning-model budgets** — ``gpt-oss`` spends hidden reasoning tokens that
  count against ``max_tokens``; we send ``reasoning_effort`` and raise the floor
  so short answers are never truncated to an empty string.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncGenerator
from typing import Any

from pydantic import BaseModel, ValidationError

from src.llm.base import LLMClient, LLMError
from src.llm.config import (
    groq_fallback_chain,
    groq_fast_model,
    is_reasoning_model,
    reasoning_effort,
)
from src.logging_config import get_logger

logger = get_logger("llm.groq")

# Kept for backwards compatibility with callers/tests that import it.
DEFAULT_MODEL = groq_fast_model()

_REASONING_MIN_TOKENS = 700


def _require_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "")
    if not str(key).strip():
        raise ValueError(
            "GROQ_API_KEY is not set or is empty. Set it in the environment to use "
            "GroqLLMClient, or use get_llm_client() / SmartMockLLMClient for tests."
        )
    return str(key).strip()


def _inject_json_schema(messages: list[dict], schema: dict) -> list[dict]:
    """Append schema + JSON keyword to the system message (Groq JSON mode requires the word 'json')."""
    addendum = (
        "\n\nReturn ONLY a valid JSON object matching this schema — no markdown, no prose:\n"
        f"{json.dumps(schema, separators=(',', ':'))}"
    )
    out: list[dict] = []
    sys_seen = False
    for m in messages:
        if not sys_seen and m.get("role") == "system":
            out.append({**m, "content": str(m.get("content") or "") + addendum})
            sys_seen = True
        else:
            out.append(m)
    if not sys_seen:
        out.insert(0, {"role": "system", "content": "You return JSON only." + addendum})
    return out


def _should_fail_over(err: Exception) -> bool:
    """True for errors where a *different model* may succeed (quota / availability)."""
    status = getattr(err, "status_code", None)
    text = str(err).lower()
    if status in (404, 429, 498, 503):
        return True
    return any(
        k in text
        for k in (
            "rate limit",
            "rate_limit",
            "tokens per minute",
            "model_decommissioned",
            "decommissioned",
            "model_not_found",
            "does not exist",
            "not have access",
            "over capacity",
            "request too large",
        )
    )



# Longest we'll pause for a Groq rate-limit window before giving up (seconds).
_MAX_RATE_WAIT_S = float(os.getenv("GROQ_MAX_RATE_WAIT_S", "4"))
_RETRY_IN_RX = re.compile(r"try again in\s+(?:(\d+)m)?\s*([\d.]+)\s*(ms|s)\b", re.I)


def _retry_after_s(err: Exception) -> float | None:
    """Seconds Groq asks us to wait ("Please try again in 1.23s"), if stated."""
    try:
        hdr = getattr(getattr(err, "response", None), "headers", None) or {}
        if hdr.get("retry-after"):
            return float(hdr["retry-after"])
    except (TypeError, ValueError):
        pass
    m = _RETRY_IN_RX.search(str(err))
    if not m:
        return None
    secs = float(m.group(2)) / (1000.0 if m.group(3).lower() == "ms" else 1.0)
    return secs + 60.0 * float(m.group(1) or 0)

class GroqLLMClient(LLMClient):
    def __init__(self, model: str | None = None) -> None:
        from groq import AsyncGroq, GroqError

        self._GroqError = GroqError
        self._model = model or groq_fast_model()
        # max_retries=0: the SDK honours Retry-After on 429 and can stall for many
        # seconds; ``_create`` fails over to the sibling model (separate TPM bucket)
        # immediately instead.
        self._client = AsyncGroq(api_key=_require_api_key(), max_retries=0, timeout=45.0)

    @property
    def model(self) -> str:
        return self._model

    def _params(self, model: str, max_tokens: int) -> dict[str, Any]:
        params: dict[str, Any] = {"model": model, "max_tokens": max_tokens}
        if is_reasoning_model(model):
            params["max_tokens"] = max(max_tokens, _REASONING_MIN_TOKENS)
            if "gpt-oss" in model:
                params["reasoning_effort"] = reasoning_effort()
                params["include_reasoning"] = False
        return params

    async def _create(self, **kwargs: Any) -> Any:
        """Call ``chat.completions.create`` walking the model fail-over chain."""
        last: Exception | None = None
        max_tokens = int(kwargs.pop("max_tokens", 1000))
        chain = list(groq_fallback_chain(self._model))
        waits: list[float] = []
        for model in chain:
            try:
                return await self._client.chat.completions.create(
                    **kwargs, **self._params(model, max_tokens)
                )
            except self._GroqError as e:
                last = e
                if not _should_fail_over(e):
                    raise
                logger.warning("groq_model_failover", extra={"model": model, "error": str(e)[:200]})
                w = _retry_after_s(e)
                if w is not None:
                    waits.append(w)
        # Every model is rate-limited. Per-minute (TPM) windows often free up within
        # a second or two — one short, bounded wait beats a degraded answer.
        if waits and min(waits) <= _MAX_RATE_WAIT_S:
            await asyncio.sleep(min(waits) + 0.25)
            try:
                return await self._client.chat.completions.create(
                    **kwargs, **self._params(chain[0], max_tokens)
                )
            except self._GroqError as e:
                last = e
        assert last is not None
        raise last

    async def complete(
        self,
        messages: list[dict],
        response_model: type[BaseModel] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1000,
    ) -> BaseModel | str:
        try:
            if response_model is not None:
                schema = response_model.model_json_schema()
                msgs = _inject_json_schema(messages, schema)
                completion = await self._create(
                    messages=msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                content = completion.choices[0].message.content
                if not content:
                    raise LLMError("Groq structured completion returned empty content")
                try:
                    return response_model.model_validate_json(content)
                except ValidationError as e:
                    raise LLMError(f"Groq JSON did not match {response_model.__name__}: {e}") from e

            completion = await self._create(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = completion.choices[0].message.content
            if not content:
                raise LLMError("Groq completion returned empty content")
            return content
        except LLMError:
            raise
        except self._GroqError as e:
            raise LLMError(str(e)) from e

    async def stream(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 800,
    ) -> AsyncGenerator[str, None]:
        try:
            stream = await self._create(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for event in stream:
                choice = event.choices[0] if event.choices else None
                if choice is None:
                    continue
                delta = getattr(choice.delta, "content", None)
                if delta:
                    yield delta
        except self._GroqError as e:
            raise LLMError(str(e)) from e
