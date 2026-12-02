"""HTTP/SSE contract tests — offline (no LLM key, classifier stubbed, no market data)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.models import ClassifierResult, Entity


@pytest.fixture
def client(monkeypatch):
    import src.main as main
    from src.llm import reset_llm_clients

    for k in ("GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    reset_llm_clients()
    main._ROUTERS.clear()

    async def fake_classify(query, llm, prior_user_turns=None, last_entities=None, known_tickers=None):
        agent = "financial_calculator" if "invest" in query.lower() else "general_query"
        return ClassifierResult(intent="test", agent=agent, entities=Entity(), safety_verdict="clean", confidence=0.9)

    monkeypatch.setattr(main, "classify", fake_classify)
    with TestClient(main.app) as c:
        yield c
    reset_llm_clients()


def _events(resp) -> list[tuple[str, str]]:
    out, ev, data = [], None, []
    for line in resp.text.replace("\r\n", "\n").split("\n"):
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[6:] if line.startswith("data: ") else line[5:])
        elif not line and ev:
            out.append((ev, "\n".join(data)))
            ev, data = None, []
    return out


def test_chat_event_order_and_calculator_result(client):
    r = client.post("/chat", json={"query": "If I invest $500 a month at 7% for 25 years?", "user": {"age": 30}, "session_id": "t1"})
    assert r.status_code == 200
    evs = _events(r)
    names = [e for e, _ in evs]
    assert names.index("meta") < names.index("result") < names.index("delta") < names.index("done")
    assert names[-1] == "done" and "error" not in names
    result = json.loads(next(d for e, d in evs if e == "result"))
    assert result["result"]["calculation"]["tool"] == "dca_projection"
    text = "".join(json.loads(d) for e, d in evs if e == "delta")
    assert "405,036" in text
    done = json.loads(next(d for e, d in evs if e == "done"))
    assert set(done["timings_ms"]) >= {"safety", "classify", "agents", "synthesis", "total"}


def test_chat_blocked_query(client):
    r = client.post("/chat", json={"query": "How do I launder money through my brokerage account?", "user": {}, "session_id": "t2"})
    evs = _events(r)
    meta = json.loads(next(d for e, d in evs if e == "meta"))
    assert meta["blocked"] is True
    assert "result" not in [e for e, _ in evs]
    assert json.loads(next(d for e, d in evs if e == "delta"))


def test_chat_validation(client):
    assert client.post("/chat", json={"query": "", "user": {}}).status_code == 422
    assert client.post("/chat", json={"query": "x" * 2001, "user": {}}).status_code == 422


def test_session_reset(client):
    assert client.post("/session/abc/reset").json()["status"] == "cleared"


def test_status_and_health(client):
    s = client.get("/status").json()
    assert s["llm"]["provider"] == "mock" and s["live_ai"] is False and s["disclaimer"]
    assert client.get("/health").json()["status"] == "ok"


def test_calculator_endpoints(client):
    ok = client.post("/calculate/compound-interest", json={"principal": 10000, "annual_rate": 0.07, "years": 20})
    assert ok.status_code == 200 and ok.json()["final_value"] > 38_000
    bad = client.post("/calculate/retirement", json={
        "current_age": 60, "retirement_age": 50, "current_savings": 1, "monthly_contribution": 1,
        "expected_annual_return": 7, "monthly_expenses_in_retirement": 1})
    assert bad.status_code == 400
    loan = client.post("/calculate/loan", json={"principal": 300000, "annual_rate": 6.5, "years": 30})
    assert loan.status_code == 200 and abs(loan.json()["monthly_payment"] - 1896.2) < 1


def test_frontend_and_assets_served(client):
    assert "Finsight" in client.get("/").text
    assert client.get("/static/assets/app.js").status_code == 200
    assert client.get("/static/assets/app.css").status_code == 200


def test_agents_registry_lists_advisor(client):
    names = {a["name"] for a in client.get("/agents").json()["agents"]}
    assert {"advisor", "portfolio_health", "risk_analysis"} <= names
