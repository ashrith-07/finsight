"""FastAPI app: safety → classify → route → grounded synthesis → SSE. Timeout via ``PIPELINE_TIMEOUT`` (75s)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager, suppress

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette.sse import EventSourceResponse

from src.agents.market_research import MarketResearchAgent
from src.agents.news_agent import FinancialNewsAgent
from src.agents.portfolio_health import PortfolioHealthAgent
from src.agents.report_generator import ReportGeneratorAgent
from src.agents.risk_analysis import RiskAnalysisAgent
from src.classifier import classify
from src import synthesis
from src.llm import active_models, get_llm_client
from src.logging_config import (
    correlation_id_var,
    get_logger,
    new_correlation_id,
    setup_logging,
)
from src.mcp import calculator_mcp, portfolio_analytics_mcp, yfinance_mcp
from src.models import AgentResponse, ChatRequest, PortfolioHealthResult
from src.orchestrator import FinsightOrchestrator  # noqa: F401  (re-exported for callers)
from src.router import AgentRouter
from src.runtime_paths import reports_dir
from src.safety import check as safety_check
from src.session import ConversationTurn, agno_memory, query_cache, session_store

setup_logging()


def _pipeline_timeout_s() -> float:
    # 75s default covers the slowest path (report: prefetch + narrative + PDF render).
    raw = os.environ.get("PIPELINE_TIMEOUT", "75")
    try:
        return max(10.0, float(raw))
    except ValueError:
        return 75.0


PIPELINE_TIMEOUT = _pipeline_timeout_s()

logger = get_logger("api")


# ---------------------------------------------------------------------------
# Metrics — module-level counters updated by /chat, served by /metrics.
# Single asyncio lock keeps increments atomic even under concurrent load.
# Response times use a rolling window so memory stays bounded.
# ---------------------------------------------------------------------------
_METRICS_WINDOW = 1_000
_PARALLEL_AGENTS = frozenset(
    {
        "portfolio_health",
        "market_research",
        "risk_assessment",
        "financial_news",
        "report_generator",
    }
)


class _Metrics:
    def __init__(self) -> None:
        self.total_requests_served: int = 0
        self.requests_per_agent: dict[str, int] = {}
        self.safety_blocks_count: int = 0
        self.parallel_execution_count: int = 0
        self._response_times_ms: list[float] = []
        self._lock = asyncio.Lock()
        self._service_started_at = time.time()

    async def record_request(self, agent: str, elapsed_ms: float) -> None:
        async with self._lock:
            self.total_requests_served += 1
            self.requests_per_agent[agent] = self.requests_per_agent.get(agent, 0) + 1
            if agent in _PARALLEL_AGENTS:
                self.parallel_execution_count += 1
            self._response_times_ms.append(elapsed_ms)
            if len(self._response_times_ms) > _METRICS_WINDOW:
                self._response_times_ms = self._response_times_ms[-_METRICS_WINDOW:]

    async def record_safety_block(self) -> None:
        async with self._lock:
            self.safety_blocks_count += 1

    def snapshot(self) -> dict:
        rts = list(self._response_times_ms)
        avg = round(sum(rts) / len(rts), 2) if rts else 0.0
        p95 = round(sorted(rts)[int(len(rts) * 0.95)], 2) if len(rts) >= 20 else None
        return {
            "uptime_seconds": round(time.time() - self._service_started_at, 1),
            "total_requests_served": self.total_requests_served,
            "requests_per_agent": dict(self.requests_per_agent),
            "average_response_time_ms": avg,
            "p95_response_time_ms": p95,
            "safety_blocks_count": self.safety_blocks_count,
            "parallel_execution_count": self.parallel_execution_count,
            "response_time_window_size": len(rts),
        }


metrics = _Metrics()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()  # idempotent — ensures handlers are reset if uvicorn rewired them.
    from src.reports_service import cleanup_reports

    root = reports_dir()
    await asyncio.to_thread(cleanup_reports, root)

    async def _report_retention_loop() -> None:
        try:
            interval = float(os.environ.get("REPORT_CLEANUP_INTERVAL_SEC", "3600"))
        except ValueError:
            interval = 3600.0
        while True:
            await asyncio.sleep(max(60.0, interval))
            await asyncio.to_thread(cleanup_reports, reports_dir())

    task = asyncio.create_task(_report_retention_loop())
    logger.info(
        "service_startup",
        extra={
            "event": "lifecycle",
            "phase": "startup",
            "agents": 5,
            "mcp_servers": 5,
            "orchestrator": "FinsightOrchestrator",
            "pipeline_timeout_s": PIPELINE_TIMEOUT,
            "reports_dir": str(root),
            "agno_memory_backend": agno_memory.backend,
        },
    )
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        logger.info(
            "service_shutdown",
            extra={"event": "lifecycle", "phase": "shutdown"},
        )


app = FastAPI(
    title="Finsight AI Microservice",
    description="AI co-investor agent ecosystem",
    version="0.1.0",
    lifespan=lifespan,
)

_cors = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Resolve frontend dir relative to this file so it works regardless of CWD.
_FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=_FRONTEND_DIR), name="static")

# Generated reports — same directory as ``ReportMCPServer`` (``DATA_DIR`` / ``REPORTS_DIR``).
_REPORTS_DIR = str(reports_dir())
app.mount("/reports", StaticFiles(directory=_REPORTS_DIR), name="reports")


def _sse(event: str, data: str) -> dict[str, str]:
    return {"event": event, "data": data}


_BG_TASKS: set[asyncio.Task] = set()
_ROUTERS: dict[int, AgentRouter] = {}


def _spawn(coro) -> None:
    """Fire-and-forget with a strong reference (avoids GC of pending tasks)."""
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)


def _router_for(llm) -> AgentRouter:
    """One router (and its agents / MCP toolkits) per LLM client — not per request."""
    key = id(llm)
    if key not in _ROUTERS:
        _ROUTERS[key] = AgentRouter(llm)
    return _ROUTERS[key]


_STAGE_LABELS = {
    "portfolio_health": "Pricing holdings, running risk & news in parallel",
    "risk_assessment": "Computing VaR, beta and stress scenarios",
    "market_research": "Fetching live quotes and fundamentals",
    "financial_news": "Scanning the latest headlines",
    "report_generator": "Collecting data and rendering the report",
    "financial_calculator": "Running the calculator",
    "financial_planning": "Building your projection",
}


def _known_tickers(user: dict) -> list[str]:
    return [str(p.get("ticker")).upper() for p in (user.get("positions") or []) if p.get("ticker")]


def _chunks(text: str, size: int = 24):
    for i in range(0, len(text), size):
        yield text[i : i + size]


@app.post("/chat")
async def chat(request: ChatRequest) -> EventSourceResponse:
    """SSE stream.

    Event order: ``progress``* → ``meta`` (routing) → ``progress``* → ``result``
    (structured JSON for rich cards) → ``delta``* (JSON-encoded narrative string chunks) →
    ``done``. On failure an ``error`` event precedes ``done``. Blocked queries
    emit ``meta`` with ``blocked: true`` and a single ``delta``.
    """
    llm = get_llm_client()
    router = _router_for(llm)

    async def event_generator():
        correlation_id = new_correlation_id()
        correlation_id_var.set(correlation_id)
        t0 = time.monotonic()
        t_safety = t_classify = t_agent = t_synth = 0.0
        route_task: asyncio.Task | None = None
        logger.info(
            "chat_request_started",
            extra={
                "event": "chat",
                "phase": "start",
                "session_id": request.session_id,
                "user_id": request.user.get("user_id"),
                "query_length": len(request.query or ""),
            },
        )
        try:
            async with asyncio.timeout(PIPELINE_TIMEOUT):
                yield _sse("progress", json.dumps({"stage": "safety", "label": "Checking compliance guardrails"}))
                ts = time.monotonic()
                verdict = safety_check(request.query)
                t_safety = time.monotonic() - ts
                if verdict.blocked:
                    yield _sse("meta", json.dumps({"blocked": True, "category": verdict.category}))
                    yield _sse("delta", json.dumps(verdict.message))
                    yield _sse("done", "")
                    await metrics.record_safety_block()
                    logger.info(
                        "chat_request_blocked",
                        extra={
                            "event": "chat",
                            "phase": "safety_block",
                            "session_id": request.session_id,
                            "category": verdict.category,
                            "elapsed_s": round(time.monotonic() - t0, 3),
                        },
                    )
                    return

                yield _sse("progress", json.dumps({"stage": "classify", "label": "Understanding your question"}))
                tc = time.monotonic()
                classifier_result = query_cache.get(request.session_id, request.query)
                if classifier_result is None:
                    prior_turns = await session_store.get_prior_user_turns(request.session_id)
                    last_entities = await session_store.get_last_entities(request.session_id)
                    classifier_result = await classify(
                        request.query,
                        llm=llm,
                        prior_user_turns=prior_turns,
                        last_entities=last_entities,
                        known_tickers=_known_tickers(request.user),
                    )
                    query_cache.set(request.session_id, request.query, classifier_result)
                t_classify = time.monotonic() - tc
                # Option-pricing questions name a ticker and get classified as market
                # research; they are Black-Scholes calculations (keeps the label honest).
                if FinsightOrchestrator._OPTION_PRICE_RX.search(request.query or ""):
                    classifier_result = classifier_result.model_copy(update={"agent": "financial_calculator"})

                yield _sse("meta", json.dumps({
                    "blocked": False,
                    "agent": classifier_result.agent,
                    "intent": classifier_result.intent,
                    "confidence": classifier_result.confidence,
                    "entities": classifier_result.entities.model_dump(exclude_none=True),
                    "models": active_models(),
                }))

                user_id = str(request.user.get("user_id") or request.session_id)
                user_memories = await agno_memory.get_user_memories(user_id)
                user_with_memory = {**request.user, "_memories": user_memories}

                yield _sse("progress", json.dumps({
                    "stage": "dispatch",
                    "label": _STAGE_LABELS.get(classifier_result.agent, "Thinking it through"),
                    "agent": classifier_result.agent,
                }))

                ta = time.monotonic()
                route_task = asyncio.create_task(
                    router.route_and_wrap(classifier_result, user_with_memory, query=request.query)
                )
                heartbeat_n = 0
                while not route_task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(route_task), timeout=2.0)
                    except TimeoutError:
                        heartbeat_n += 1
                        yield _sse("progress", json.dumps({
                            "stage": "agent_working",
                            "label": _STAGE_LABELS.get(classifier_result.agent, "Working"),
                            "elapsed_s": round(time.monotonic() - ta, 1),
                            "heartbeat": heartbeat_n,
                        }))
                agent_response = route_task.result()
                t_agent = time.monotonic() - ta

                # Structured payload first so the UI can paint cards while the
                # narrative streams in underneath.
                yield _sse("result", agent_response.model_dump_json())
                yield _sse("progress", json.dumps({"stage": "synthesise", "label": "Writing the analysis"}))

                tsy = time.monotonic()
                parts: list[str] = []
                result = agent_response.result if isinstance(agent_response.result, dict) else None
                if agent_response.result is None:
                    text = agent_response.message or "I couldn't complete that request. Please try again."
                    parts.append(text)
                    yield _sse("delta", json.dumps(text))
                elif result is not None and result.get("narrative"):
                    # Report flows already generated a grounded narrative (embedded in the doc).
                    rep = result.get("report") or {}
                    rtype = str(result.get("report_type") or "").replace("_", " ")
                    if rep.get("error"):
                        lead = f"**The {rtype} report could not be generated:** {rep['error']}\n\n"
                    else:
                        fmt = "PDF" if str(rep.get("format") or rep.get("filename") or "").lower().endswith("pdf") else "Markdown"
                        lead = f"**Your {rtype} report is ready** ({fmt}) — download it from the card below. Executive summary:\n\n"
                    for piece in _chunks(lead + str(result["narrative"])):
                        parts.append(piece)
                        yield _sse("delta", json.dumps(piece))
                        await asyncio.sleep(0.01)
                else:
                    turns = await session_store.get_turns(request.session_id)
                    history: list[dict[str, str]] = []
                    for t in turns[-2:]:
                        history += [{"role": "user", "content": t.user}, {"role": "assistant", "content": t.assistant}]
                    digest = synthesis.build_digest(agent_response, request.user, request.query)
                    async for piece in synthesis.stream_narrative(get_llm_client(tier="strong"), digest, history):
                        parts.append(piece)
                        yield _sse("delta", json.dumps(piece))
                t_synth = time.monotonic() - tsy
                narrative = "".join(parts).strip()

                _spawn(agno_memory.add_user_memory(
                    user_id=user_id, conversation=request.query, response=narrative[:500] or agent_response.message,
                ))
                await session_store.add_turn(
                    request.session_id,
                    ConversationTurn(
                        user=request.query,
                        assistant=narrative[:600],
                        agent=agent_response.agent,
                        entities=agent_response.entities.model_dump(),
                    ),
                )

                t_total = time.monotonic() - t0
                await metrics.record_request(agent_response.agent, t_total * 1000.0)
                yield _sse("done", json.dumps({
                    "timings_ms": {
                        "safety": round(t_safety * 1000), "classify": round(t_classify * 1000),
                        "agents": round(t_agent * 1000), "synthesis": round(t_synth * 1000),
                        "total": round(t_total * 1000),
                    },
                }))
                logger.info(
                    "request completed | session=%s | agent=%s | safety=%.0fms | classify=%.0fms | "
                    "agents=%.0fms | synthesis=%.0fms | total=%.0fms",
                    request.session_id, agent_response.agent, t_safety * 1000, t_classify * 1000,
                    t_agent * 1000, t_synth * 1000, t_total * 1000,
                )

        except TimeoutError:
            if route_task is not None and not route_task.done():
                route_task.cancel()
            logger.error(
                "chat_pipeline_timeout",
                extra={"event": "chat", "phase": "timeout", "session_id": request.session_id, "limit_s": PIPELINE_TIMEOUT},
            )
            yield _sse("error", json.dumps({
                "code": "timeout",
                "message": "This is taking longer than expected — market data providers may be slow. Please try again.",
            }))
            yield _sse("done", "")
        except asyncio.CancelledError:
            # Client disconnected — stop background work.
            if route_task is not None and not route_task.done():
                route_task.cancel()
            raise
        except Exception:
            if route_task is not None and not route_task.done():
                route_task.cancel()
            logger.exception(
                "chat_pipeline_unhandled_error",
                extra={"event": "chat", "phase": "error", "session_id": request.session_id},
            )
            yield _sse("error", json.dumps({"code": "internal_error", "message": "An unexpected error occurred."}))
            yield _sse("done", "")

    return EventSourceResponse(event_generator(), ping=15)


@app.post("/session/{session_id}/reset")
async def reset_session(session_id: str) -> dict[str, str]:
    await session_store.clear(session_id)
    query_cache.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/")
async def serve_frontend():
    index_path = os.path.join(_FRONTEND_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return JSONResponse(
        {"status": "ok", "service": "finsight-ai", "ui": "frontend/index.html missing"}
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "finsight-ai", "version": app.version, "llm": active_models()}


@app.get("/status")
async def status() -> dict:
    """UI bootstrap: active models, feature flags and the compliance disclaimer."""
    m = active_models()
    return {
        "service": "finsight-ai",
        "version": app.version,
        "llm": m,
        "live_ai": m.get("provider") != "mock",
        "pipeline_timeout_s": PIPELINE_TIMEOUT,
        "data_sources": ["Yahoo Finance (yfinance)", "Google News RSS"],
        "disclaimer": (
            "Finsight provides general information and analysis for educational purposes only. "
            "It is not personalised investment, tax or legal advice. Markets are risky and past "
            "performance does not guarantee future results."
        ),
    }


@app.get("/ready")
async def readiness() -> dict[str, bool]:
    """Lightweight readiness: reports directory must be writable at runtime."""
    root = reports_dir()
    probe = root / ".finsight_write_probe"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return {"ready": True, "reports_writable": True}
    except OSError:
        return {"ready": False, "reports_writable": False}


@app.get("/api/reports")
async def list_report_artefacts() -> dict:
    from src.reports_service import list_reports, retention_policy

    root = reports_dir()
    return {"reports": list_reports(root), "policy": retention_policy()}


@app.delete("/api/reports/{filename}")
async def delete_report_artefact(filename: str) -> dict[str, str]:
    from src.reports_service import delete_report

    root = reports_dir()
    if not delete_report(root, filename):
        raise HTTPException(status_code=404, detail="Report not found or invalid name")
    return {"deleted": filename}


@app.get("/users")
async def list_users() -> dict:
    """Loads the bundled fixture profiles so the frontend can populate its dropdown without hardcoding."""
    fixtures_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "fixtures", "users"
    )
    out: list[dict] = []
    if os.path.isdir(fixtures_dir):
        for name in sorted(os.listdir(fixtures_dir)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(fixtures_dir, name), encoding="utf-8") as fh:
                    profile = json.load(fh)
                out.append(
                    {
                        "id": profile.get("user_id") or name.split(".")[0],
                        "label": (
                            f"{profile.get('name', name)} — "
                            f"{profile.get('risk_profile', 'n/a')}, "
                            f"{len(profile.get('positions') or [])} positions"
                        ),
                        "profile": profile,
                    }
                )
            except Exception:
                logger.exception("failed to load user fixture %s", name)
    return {"users": out}


@app.get("/agents")
async def list_agents() -> dict:
    """Lists agents in the ecosystem with coarse status."""
    return {
        "total_agents": 7,
        "llm": active_models(),
        "orchestrator": "FinsightOrchestrator",
        "memory": {
            "type": f"Agno Memory ({agno_memory.backend})",
            "enabled": agno_memory.enabled,
            "scope": "cross-session user facts",
            "complement": "in-session turn history via SessionStore",
        },
        "mcp_servers": [
            {
                "name": "yfinance_mcp",
                "description": "Live market data — quotes, fundamentals, history, options",
            },
            {
                "name": "web_search_mcp",
                "description": "News search — Google News RSS with DuckDuckGo fallback, cached",
            },
            {
                "name": "report_mcp",
                "description": "PDF and Markdown report generation",
            },
            {
                "name": "calculator_mcp",
                "description": "Financial calculations - compound interest, DCA, Black-Scholes, retirement",
            },
            {
                "name": "portfolio_analytics_mcp",
                "description": "Portfolio analytics - beta, sector exposure, dividends, attribution",
            },
        ],
        "agents": [
            {
                "name": "portfolio_health",
                "status": "implemented",
                "description": "Portfolio analysis, concentration risk, benchmark comparison",
                "parallel_with": ["risk_analysis", "news_agent"],
            },
            {
                "name": "market_research",
                "status": "implemented",
                "description": "Live stock data, company fundamentals, price snapshots",
                "parallel_with": ["news_agent"],
            },
            {
                "name": "risk_analysis",
                "status": "implemented",
                "description": "VaR, max drawdown, Sharpe ratio, stress testing",
                "parallel_with": ["portfolio_health"],
            },
            {
                "name": "financial_news",
                "status": "implemented",
                "description": "Real-time news aggregation with sentiment scoring",
                "parallel_with": ["any primary agent"],
            },
            {
                "name": "report_generator",
                "status": "implemented",
                "description": "PDF and Markdown report generation",
                "parallel_with": [],
            },
            {
                "name": "advisor",
                "status": "implemented",
                "description": (
                    "Education, planning, calculators (compound / DCA / loan / retirement / Black-Scholes), "
                    "strategy and product questions — LLM plans, calculator_mcp computes"
                ),
                "handles": [
                    "financial_calculator", "financial_planning", "general_query",
                    "product_recommendation", "customer_support", "investment_strategy",
                ],
                "parallel_with": [],
            },
            {
                "name": "synthesis",
                "status": "implemented",
                "description": "Grounded analyst narrative streamed token-by-token from the strong model",
                "parallel_with": [],
            },
        ],
    }


# ===========================================================================
# Focused JSON endpoints
# ---------------------------------------------------------------------------
# Each domain endpoint fixes the agent + sub-intent and returns structured
# data (no SSE). Sub-intents are triggered by passing a stable keyword to the
# agent's run() so the existing keyword-based dispatcher routes unambiguously.
# Free-text ``query`` is forwarded so any nuance (e.g. specific ticker focus
# for risk_correlation) still flows through.
# ===========================================================================


class AnalysisRequest(BaseModel):
    """Body for portfolio / risk endpoints — ``query`` is optional free text."""

    model_config = ConfigDict(extra="ignore")
    user: dict = Field(default_factory=dict)
    query: str = Field(default="", max_length=2000)
    session_id: str | None = None


class MarketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(default_factory=list, max_length=12)
    user: dict = Field(default_factory=dict)


class NewsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)
    user: dict = Field(default_factory=dict)


class CalcCompoundRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    principal: float
    annual_rate: float
    years: int
    compounds_per_year: int = 12
    monthly_contribution: float = 0.0


class CalcDCARequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    monthly_amount: float
    annual_return_pct: float
    years: int
    initial_investment: float = 0.0


class CalcRetirementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_age: int
    retirement_age: int
    current_savings: float
    monthly_contribution: float
    expected_annual_return: float
    monthly_expenses_in_retirement: float


class CalcOptionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stock_price: float
    strike_price: float
    time_to_expiry_days: int
    volatility_pct: float
    risk_free_rate: float = 0.0525
    option_type: str = "call"


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: dict = Field(default_factory=dict)
    format: str = "markdown"


class MarketReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(default_factory=list)
    format: str = "markdown"


class _AgentPool:
    def __init__(self, llm) -> None:
        self.portfolio = PortfolioHealthAgent(llm)
        self.market = MarketResearchAgent(llm)
        self.risk = RiskAnalysisAgent(llm)
        self.news = FinancialNewsAgent(llm)
        self.report = ReportGeneratorAgent(llm)


_POOLS: dict[int, _AgentPool] = {}


def _agents() -> _AgentPool:
    llm = get_llm_client()
    if id(llm) not in _POOLS:
        _POOLS[id(llm)] = _AgentPool(llm)
    return _POOLS[id(llm)]


def _require_positions(user: dict) -> None:
    if not (user or {}).get("positions"):
        raise HTTPException(
            status_code=400,
            detail="user.positions is empty — supply a profile with at least one holding",
        )


def _require_tickers(tickers: list[str]) -> list[str]:
    cleaned = [str(t).strip().upper() for t in (tickers or []) if str(t or "").strip()]
    if not cleaned:
        raise HTTPException(
            status_code=400, detail="tickers list cannot be empty"
        )
    return cleaned


def _result_to_json(result) -> dict:
    """PortfolioHealthResult / MarketResearchResult → plain dict; pass dicts through."""
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, dict):
        return result
    return {"result": result}


async def _safe_call(coro, label: str):
    """Run a coroutine; convert unhandled errors into a clean 500 response."""
    try:
        return await coro
    except HTTPException:
        raise
    except Exception:
        logger.exception("%s failed", label)
        raise HTTPException(status_code=500, detail=f"{label} failed unexpectedly")


# ---------------------------------------------------------------------------
# Portfolio endpoints
# ---------------------------------------------------------------------------

@app.post("/portfolio/health")
async def portfolio_health(request: AnalysisRequest) -> dict:
    """Full portfolio health check — concentration, performance, benchmark, observations."""
    _require_positions(request.user)
    result = await _safe_call(
        _agents().portfolio.run(request.user, query=request.query, sub_intent="full_health_check"),
        "portfolio_health",
    )
    return _result_to_json(result)


@app.post("/portfolio/concentration")
async def portfolio_concentration(request: AnalysisRequest) -> dict:
    """Concentration risk and live sector breakdown."""
    _require_positions(request.user)
    result = await _safe_call(
        _agents().portfolio.run(request.user, query=request.query, sub_intent="concentration_only"),
        "portfolio_concentration",
    )
    return _result_to_json(result)


@app.post("/portfolio/performance")
async def portfolio_performance(request: AnalysisRequest) -> dict:
    """Returns vs cost basis, best/worst positions, annualised performance."""
    _require_positions(request.user)
    result = await _safe_call(
        _agents().portfolio.run(request.user, query=request.query, sub_intent="performance_only"),
        "portfolio_performance",
    )
    return _result_to_json(result)


@app.post("/portfolio/benchmark")
async def portfolio_benchmark(request: AnalysisRequest) -> dict:
    """Comparison against S&P 500 / QQQ / user's preferred benchmark."""
    _require_positions(request.user)
    result = await _safe_call(
        _agents().portfolio.run(request.user, query=request.query, sub_intent="benchmark_comparison"),
        "portfolio_benchmark",
    )
    return _result_to_json(result)


@app.post("/portfolio/rebalance")
async def portfolio_rebalance(request: AnalysisRequest) -> dict:
    """Rebalancing suggestions with exact buy/sell trades."""
    _require_positions(request.user)
    result = await _safe_call(
        _agents().portfolio.run(request.user, query=request.query, sub_intent="rebalance_suggestion"),
        "portfolio_rebalance",
    )
    return _result_to_json(result)


@app.post("/portfolio/tax-loss")
async def portfolio_tax_loss(request: AnalysisRequest) -> dict:
    """Tax-loss harvesting opportunities + wash-sale-safe replacements."""
    _require_positions(request.user)
    result = await _safe_call(
        _agents().portfolio.run(request.user, query=request.query, sub_intent="tax_loss_harvesting"),
        "portfolio_tax_loss",
    )
    return _result_to_json(result)


@app.post("/portfolio/sector-exposure")
async def portfolio_sector_exposure(request: AnalysisRequest) -> dict:
    """Sector + geography breakdown straight from portfolio_analytics_mcp."""
    _require_positions(request.user)
    agent = _agents().portfolio

    async def _compute() -> dict:
        rows, _, _, warnings = await agent._priced_positions(request.user)
        if not rows:
            return {"sector_exposure": {}, "geographic_exposure": {}, "warnings": warnings}

        total = sum(r["current_value"] for r in rows) or 1.0
        tickers = [r["ticker"] for r in rows]
        weights = [r["current_value"] / total for r in rows]

        sector, geo = await asyncio.gather(
            asyncio.to_thread(portfolio_analytics_mcp.sector_exposure, tickers, weights),
            asyncio.to_thread(portfolio_analytics_mcp.geographic_exposure, tickers, weights),
        )
        return {
            "tickers": tickers,
            "weights": [round(w, 4) for w in weights],
            "sector_exposure": sector,
            "geographic_exposure": geo,
            "warnings": warnings,
        }

    return await _safe_call(_compute(), "portfolio_sector_exposure")


@app.post("/portfolio/dividends")
async def portfolio_dividends(request: AnalysisRequest) -> dict:
    """Annual dividend income, monthly cash flow estimate, top payers."""
    _require_positions(request.user)
    agent = _agents().portfolio

    async def _compute() -> dict:
        rows, _, _, warnings = await agent._priced_positions(request.user)
        if not rows:
            return {"dividend_analysis": {}, "warnings": warnings}
        payload = await asyncio.to_thread(portfolio_analytics_mcp.dividend_analysis, rows)
        return {"dividend_analysis": payload, "warnings": warnings}

    return await _safe_call(_compute(), "portfolio_dividends")


# ---------------------------------------------------------------------------
# Market research endpoints
# ---------------------------------------------------------------------------

@app.post("/market/snapshot")
async def market_snapshot(request: MarketRequest) -> dict:
    """Current price, day change, volume for one or more tickers."""
    tickers = _require_tickers(request.tickers)
    result = await _safe_call(
        _agents().market.run(tickers, intent="", sub_intent="price_check"),
        "market_snapshot",
    )
    return _result_to_json(result)


@app.post("/market/fundamentals")
async def market_fundamentals(request: MarketRequest) -> dict:
    """P/E, revenue, margins, debt ratios, growth metrics."""
    tickers = _require_tickers(request.tickers)
    result = await _safe_call(
        _agents().market.run(tickers, intent="", sub_intent="fundamentals"),
        "market_fundamentals",
    )
    return _result_to_json(result)


@app.post("/market/technical")
async def market_technical(request: MarketRequest) -> dict:
    """52-week range, moving averages, golden/death cross signals."""
    tickers = _require_tickers(request.tickers)
    result = await _safe_call(
        _agents().market.run(tickers, intent="", sub_intent="technical_levels"),
        "market_technical",
    )
    return _result_to_json(result)


@app.post("/market/compare")
async def market_compare(request: MarketRequest) -> dict:
    """Side-by-side comparison of multiple tickers."""
    tickers = _require_tickers(request.tickers)
    if len(tickers) < 2:
        raise HTTPException(
            status_code=400, detail="comparison requires at least 2 tickers"
        )
    result = await _safe_call(
        _agents().market.run(tickers, intent="", sub_intent="comparison"),
        "market_compare",
    )
    return _result_to_json(result)


@app.post("/market/options")
async def market_options(request: MarketRequest) -> dict:
    """Options activity — put/call ratio, implied vol, open interest."""
    tickers = _require_tickers(request.tickers)
    result = await _safe_call(
        _agents().market.run(tickers, intent="", sub_intent="options_activity"),
        "market_options",
    )
    return _result_to_json(result)


@app.post("/market/screen")
async def market_screen(request: MarketRequest) -> dict:
    """Stock screener — concurrent metrics for a watchlist, sorted by market cap."""
    tickers = _require_tickers(request.tickers)
    rows = await _safe_call(
        asyncio.to_thread(yfinance_mcp.screen_stocks, tickers),
        "market_screen",
    )
    return {"tickers": tickers, "rows": rows, "count": len(rows or [])}


# ---------------------------------------------------------------------------
# Risk endpoints
# ---------------------------------------------------------------------------

@app.post("/risk/full")
async def risk_full(request: AnalysisRequest) -> dict:
    """Full risk pack — VaR, drawdown, Sharpe, stress tests, correlations."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().risk.run(request.user, query=request.query, sub_intent="full_risk"),
        "risk_full",
    )


@app.post("/risk/var")
async def risk_var(request: AnalysisRequest) -> dict:
    """Value at Risk at 95% and 99% confidence."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().risk.run(request.user, query=request.query, sub_intent="var_only"),
        "risk_var",
    )


@app.post("/risk/stress-test")
async def risk_stress_test(request: AnalysisRequest) -> dict:
    """Portfolio value under five historical crash scenarios."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().risk.run(request.user, query=request.query, sub_intent="stress_test"),
        "risk_stress_test",
    )


@app.post("/risk/correlation")
async def risk_correlation(request: AnalysisRequest) -> dict:
    """Pairwise correlations above the 0.7 significance threshold."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().risk.run(request.user, query=request.query, sub_intent="correlation"),
        "risk_correlation",
    )


@app.post("/risk/volatility")
async def risk_volatility(request: AnalysisRequest) -> dict:
    """Beta, 30-day std-dev and Bollinger position per holding."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().risk.run(request.user, query=request.query, sub_intent="volatility_analysis"),
        "risk_volatility",
    )


# ---------------------------------------------------------------------------
# News endpoints
# ---------------------------------------------------------------------------

@app.post("/news/tickers")
async def news_tickers(request: NewsRequest) -> dict:
    """Latest news for specific tickers."""
    tickers = _require_tickers(request.tickers)
    return await _safe_call(
        _agents().news.run(tickers, request.topics, request.user, sub_intent="ticker_news"),
        "news_tickers",
    )


@app.post("/news/market")
async def news_market(request: NewsRequest) -> dict:
    """Broad market news — indices, macro, headlines."""
    return await _safe_call(
        _agents().news.run(
            request.tickers, request.topics, request.user,
            sub_intent="market_news",
        ),
        "news_market",
    )


@app.post("/news/sentiment")
async def news_sentiment(request: NewsRequest) -> dict:
    """Aggregate bullish/bearish sentiment score for the supplied tickers."""
    if not request.tickers and not request.topics:
        raise HTTPException(
            status_code=400, detail="supply at least one ticker or topic for sentiment"
        )
    return await _safe_call(
        _agents().news.run(
            request.tickers, request.topics, request.user,
            sub_intent="sentiment_summary",
        ),
        "news_sentiment",
    )


@app.post("/news/economic-calendar")
async def news_economic_calendar() -> dict:
    """Upcoming Fed / earnings / macro releases — no body required."""
    return await _safe_call(
        _agents().news.run([], [], {}, sub_intent="economic_events"),
        "news_economic_calendar",
    )


@app.post("/news/sector")
async def news_sector(request: NewsRequest) -> dict:
    """News grouped by sector — uses ``request.sectors`` (or sensible defaults)."""
    sectors = request.sectors or request.topics
    return await _safe_call(
        _agents().news.run(
            request.tickers, sectors, request.user,
            sub_intent="sector_news",
        ),
        "news_sector",
    )


# ---------------------------------------------------------------------------
# Calculator endpoints — direct pass-through to the calculator MCP
# ---------------------------------------------------------------------------

def _calc_or_400(payload: dict) -> dict:
    if isinstance(payload, dict) and payload.get("error"):
        raise HTTPException(status_code=400, detail=str(payload["error"]))
    return payload


@app.post("/calculate/compound-interest")
async def calculate_compound(request: CalcCompoundRequest) -> dict:
    return _calc_or_400(calculator_mcp.compound_interest(**request.model_dump()))


@app.post("/calculate/dca")
async def calculate_dca(request: CalcDCARequest) -> dict:
    return _calc_or_400(calculator_mcp.dca_projection(**request.model_dump()))


@app.post("/calculate/retirement")
async def calculate_retirement(request: CalcRetirementRequest) -> dict:
    return _calc_or_400(calculator_mcp.retirement_projection(**request.model_dump()))


@app.post("/calculate/options-price")
async def calculate_options(request: CalcOptionsRequest) -> dict:
    return _calc_or_400(calculator_mcp.options_black_scholes(**request.model_dump()))


class CalcLoanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    principal: float
    annual_rate: float
    years: int


@app.post("/calculate/loan")
async def calculate_loan(request: CalcLoanRequest) -> dict:
    return _calc_or_400(calculator_mcp.loan_amortisation(**request.model_dump()))


# ---------------------------------------------------------------------------
# Report endpoints
# ---------------------------------------------------------------------------

@app.post("/report/portfolio")
async def report_portfolio(request: ReportRequest) -> dict:
    """Generate a full portfolio report (markdown or PDF)."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().report.generate_portfolio_report(request.user, request.format),
        "report_portfolio",
    )


@app.post("/report/market")
async def report_market(request: MarketReportRequest) -> dict:
    """Generate a market research report for one or more tickers."""
    tickers = _require_tickers(request.tickers)
    return await _safe_call(
        _agents().report.generate_market_report(tickers, request.format),
        "report_market",
    )


@app.post("/report/risk")
async def report_risk(request: ReportRequest) -> dict:
    """Generate a risk analysis report."""
    _require_positions(request.user)
    return await _safe_call(
        _agents().report.generate_risk_report(request.user, request.format),
        "report_risk",
    )


# ---------------------------------------------------------------------------
# System endpoints
# ---------------------------------------------------------------------------

@app.get("/metrics")
async def system_metrics() -> dict:
    """Lightweight observability snapshot — counters live in-process."""
    snap = metrics.snapshot()
    snap["logging"] = {
        "format": "structured JSON",
        "correlation_ids": True,
        "example": 'grep correlation_id=req_7f3a2b1c server.log',
    }
    return snap


@app.get("/docs-custom")
async def custom_docs() -> dict:
    """Human-readable API guide grouped by category, with example payloads."""
    sample_user = {
        "user_id": "marcus_webb",
        "name": "Marcus Webb",
        "age": 41,
        "country": "US",
        "base_currency": "USD",
        "risk_profile": "moderate",
        "positions": [
            {"ticker": "AAPL", "quantity": 50, "avg_cost": 150.0, "currency": "USD"},
            {"ticker": "MSFT", "quantity": 30, "avg_cost": 300.0, "currency": "USD"},
        ],
        "preferences": {"preferred_benchmark": "S&P 500"},
    }
    sample_chat = {
        "query": "How is my portfolio doing?",
        "user": sample_user,
        "session_id": "demo-session",
    }

    return {
        "title": "Finsight AI API Guide",
        "version": app.version,
        "base_url": "/",
        "interactive_docs": "/docs",
        "categories": {
            "chat": {
                "description": "Main conversational entry point — SSE-streamed multi-agent pipeline.",
                "endpoints": [
                    {
                        "method": "POST",
                        "path": "/chat",
                        "example": sample_chat,
                        "notes": "SSE stream: progress* → meta → result (JSON) → delta* (narrative tokens) → done.",
                    }
                ],
            },
            "portfolio": {
                "description": "8 portfolio-analysis endpoints, all backed by PortfolioHealthAgent.",
                "endpoints": [
                    {"method": "POST", "path": "/portfolio/health", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/concentration", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/performance", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/benchmark", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/rebalance", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/tax-loss", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/sector-exposure", "example": sample_chat},
                    {"method": "POST", "path": "/portfolio/dividends", "example": sample_chat},
                ],
            },
            "market": {
                "description": "6 market-research endpoints — yfinance MCP + LLM observations.",
                "endpoints": [
                    {
                        "method": "POST",
                        "path": "/market/snapshot",
                        "example": {"tickers": ["AAPL", "MSFT"], "user": sample_user},
                    },
                    {
                        "method": "POST",
                        "path": "/market/fundamentals",
                        "example": {"tickers": ["NVDA"], "user": sample_user},
                    },
                    {
                        "method": "POST",
                        "path": "/market/technical",
                        "example": {"tickers": ["TSLA"], "user": sample_user},
                    },
                    {
                        "method": "POST",
                        "path": "/market/compare",
                        "example": {"tickers": ["AAPL", "MSFT", "GOOGL"], "user": sample_user},
                    },
                    {
                        "method": "POST",
                        "path": "/market/options",
                        "example": {"tickers": ["SPY"], "user": sample_user},
                    },
                    {
                        "method": "POST",
                        "path": "/market/screen",
                        "example": {"tickers": ["AAPL", "MSFT", "NVDA", "AMZN"], "user": sample_user},
                    },
                ],
            },
            "risk": {
                "description": "5 risk-analysis endpoints — VaR, stress, correlation, volatility.",
                "endpoints": [
                    {"method": "POST", "path": "/risk/full", "example": sample_chat},
                    {"method": "POST", "path": "/risk/var", "example": sample_chat},
                    {"method": "POST", "path": "/risk/stress-test", "example": sample_chat},
                    {"method": "POST", "path": "/risk/correlation", "example": sample_chat},
                    {"method": "POST", "path": "/risk/volatility", "example": sample_chat},
                ],
            },
            "news": {
                "description": "5 news endpoints — ticker, market, sentiment, sector, calendar.",
                "endpoints": [
                    {
                        "method": "POST",
                        "path": "/news/tickers",
                        "example": {
                            "tickers": ["AAPL"], "topics": [], "sectors": [], "user": sample_user,
                        },
                    },
                    {
                        "method": "POST",
                        "path": "/news/market",
                        "example": {"tickers": [], "topics": [], "sectors": [], "user": sample_user},
                    },
                    {
                        "method": "POST",
                        "path": "/news/sentiment",
                        "example": {
                            "tickers": ["NVDA", "AAPL"], "topics": [], "sectors": [], "user": sample_user,
                        },
                    },
                    {
                        "method": "POST",
                        "path": "/news/economic-calendar",
                        "example": None,
                        "notes": "No body required.",
                    },
                    {
                        "method": "POST",
                        "path": "/news/sector",
                        "example": {
                            "tickers": [], "topics": [], "sectors": ["Technology", "Energy"],
                            "user": sample_user,
                        },
                    },
                ],
            },
            "calculator": {
                "description": "5 pure-math endpoints — rates accept 7 or 0.07 for 7%.",
                "endpoints": [
                    {
                        "method": "POST",
                        "path": "/calculate/compound-interest",
                        "example": {
                            "principal": 10000, "annual_rate": 0.07, "years": 20,
                            "compounds_per_year": 12, "monthly_contribution": 500,
                        },
                    },
                    {
                        "method": "POST",
                        "path": "/calculate/dca",
                        "example": {
                            "monthly_amount": 1000, "annual_return_pct": 8.0,
                            "years": 30, "initial_investment": 5000,
                        },
                    },
                    {
                        "method": "POST",
                        "path": "/calculate/retirement",
                        "example": {
                            "current_age": 41, "retirement_age": 65,
                            "current_savings": 250000, "monthly_contribution": 2000,
                            "expected_annual_return": 7.0,
                            "monthly_expenses_in_retirement": 6500,
                        },
                    },
                    {
                        "method": "POST",
                        "path": "/calculate/loan",
                        "example": {"principal": 400000, "annual_rate": 6.5, "years": 30},
                    },
                    {
                        "method": "POST",
                        "path": "/calculate/options-price",
                        "example": {
                            "stock_price": 180, "strike_price": 185,
                            "time_to_expiry_days": 30, "volatility_pct": 28.0,
                            "risk_free_rate": 0.0525, "option_type": "call",
                        },
                    },
                ],
            },
            "report": {
                "description": "3 report endpoints — markdown or PDF artefacts in /reports.",
                "endpoints": [
                    {
                        "method": "POST",
                        "path": "/report/portfolio",
                        "example": {"user": sample_user, "format": "markdown"},
                    },
                    {
                        "method": "POST",
                        "path": "/report/market",
                        "example": {"tickers": ["AAPL", "NVDA"], "format": "markdown"},
                    },
                    {
                        "method": "POST",
                        "path": "/report/risk",
                        "example": {"user": sample_user, "format": "markdown"},
                    },
                ],
            },
            "system": {
                "description": "Service introspection — health, agents, runtime metrics, UI.",
                "endpoints": [
                    {"method": "GET", "path": "/", "notes": "Single-page dashboard."},
                    {"method": "GET", "path": "/health"},
                    {"method": "GET", "path": "/status"},
                    {"method": "POST", "path": "/session/{session_id}/reset"},
                    {"method": "GET", "path": "/users"},
                    {"method": "GET", "path": "/agents"},
                    {"method": "GET", "path": "/metrics"},
                    {"method": "GET", "path": "/docs-custom"},
                ],
            },
        },
    }
