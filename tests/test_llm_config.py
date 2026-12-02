"""LLM provider/model configuration — no network."""

from __future__ import annotations

import pytest

from src.llm import config, get_llm_client, reset_llm_clients
from src.llm.mock_llm import SmartMockLLMClient


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "GROQ_MODEL", "LLM_MODEL", "GROQ_STRONG_MODEL",
              "GROQ_TEAM_MODEL", "LLM_REASONING_EFFORT", "FINSIGHT_AGENT_REACT"):
        monkeypatch.delenv(k, raising=False)
    reset_llm_clients()
    yield
    reset_llm_clients()


def test_defaults_are_gpt_oss():
    assert config.groq_fast_model() == "openai/gpt-oss-20b"
    assert config.groq_strong_model() == "openai/gpt-oss-120b"


def test_retired_model_in_env_is_ignored(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    assert config.groq_fast_model() == config.GROQ_FAST_DEFAULT


def test_custom_model_respected(monkeypatch):
    monkeypatch.setenv("GROQ_STRONG_MODEL", "qwen/qwen3-32b")
    assert config.groq_strong_model() == "qwen/qwen3-32b"


def test_provider_precedence(monkeypatch):
    assert config.provider() == "mock"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert config.provider() == "openai"
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    assert config.provider() == "groq"


def test_no_key_returns_cached_mock():
    a, b = get_llm_client(), get_llm_client(tier="strong")
    assert isinstance(a, SmartMockLLMClient)
    assert a is b


def test_reasoning_effort_validation(monkeypatch):
    assert config.reasoning_effort() == "low"
    monkeypatch.setenv("LLM_REASONING_EFFORT", "HIGH")
    assert config.reasoning_effort() == "high"
    monkeypatch.setenv("LLM_REASONING_EFFORT", "bogus")
    assert config.reasoning_effort() == "low"


def test_fallback_chain_starts_with_primary_and_has_no_duplicates():
    chain = config.groq_fallback_chain("openai/gpt-oss-120b")
    assert chain[0] == "openai/gpt-oss-120b"
    assert len(chain) == len(set(chain)) >= 2


def test_groq_params_for_reasoning_models(monkeypatch):
    pytest.importorskip("groq")
    from src.llm.groq_llm import GroqLLMClient

    client = object.__new__(GroqLLMClient)  # no network / key needed for param building
    p = client._params("openai/gpt-oss-20b", 200)
    assert p["reasoning_effort"] == "low"
    assert p["include_reasoning"] is False
    assert p["max_tokens"] >= 700  # reasoning tokens count against the budget


def test_agent_tool_loops_off_by_default(monkeypatch):
    from src.llm.agno_model import agent_tool_loops_enabled

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    assert agent_tool_loops_enabled() is False
    monkeypatch.setenv("FINSIGHT_AGENT_REACT", "1")
    assert agent_tool_loops_enabled() is True
