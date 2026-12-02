"""Central coordinator: parallel agent execution, synthesis, fallback to ``AgentRouter``."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Awaitable
from typing import Any

from agno.agent import Agent
from agno.team import Team

from src.agents import (
    FinancialNewsAgent,
    MarketResearchAgent,
    PortfolioHealthAgent,
    ReportGeneratorAgent,
    RiskAnalysisAgent,
)
from src.agents.advisor import AdvisorAgent
from src.agents.stub import StubAgent
from src.llm.base import LLMClient
from src.logging_config import get_logger
from src.models import (
    AgentResponse,
    ClassifierResult,
    Entity,
    ExecutionMetadata,
    PortfolioHealthResult,
)

logger = get_logger("orchestrator")


class FinsightOrchestrator:
    """Coordinates portfolio, market, risk, news, and report flows; delegates unknown agents to ``StubAgent``."""

    PARALLEL_PAIRS = {
        "market_research": ["news_agent"],
        "portfolio_health": ["risk_analysis", "news_agent"],
        "risk_assessment": ["portfolio_health"],
    }

    POST_AGENTS = ["report_generator"]

    DEFAULT_MARKET_TICKERS = ("SPY", "QQQ", "DIA")
    _PORTFOLIO_ACTION_RX = re.compile(
        r"\b(rebalanc\w*|trim|overweight|underweight|allocation|diversif\w*|concentrat\w*|my\s+(?:portfolio|holdings|positions))\b",
        re.I,
    )

    # "price a 30-day call on AAPL, strike 360" → Black-Scholes, not market research.
    _OPTION_PRICE_RX = re.compile(
        r"\b(?:black[\s-]?scholes|(?:call|put)\s+option\s+(?:price|value)|"
        r"(?:price|value|worth)\b.{0,40}\b(?:call|put)\b.{0,60}\bstrike|"
        r"\b(?:call|put)\b.{0,60}\bstrike\b.{0,60}\b(?:vol|volatility|iv|days?|expir))",
        re.I,
    )

    # A request to *produce* a document: verb + optional article + ≤3 words + report/pdf.
    # "make sense of NVDA's earnings report" / "prepare my portfolio for the CPI report"
    # don't match (no article/possessive straight after the verb), and third-party
    # reports (earnings, jobs, CPI …) are excluded explicitly below.
    _REPORT_REQUEST_RX = re.compile(
        r"\b(?:generate|create|make|build|produce|download|export|prepare|write|give\s+me|send\s+me)\s+"
        r"(?:me\s+)?(?:a|an|my|the|this|that)?\s*(?:\w+\s+){0,3}?(?:report|pdf)\b"
        r"|\b(?:as|in|to)\s+(?:a\s+)?pdf\b"
        r"|\b(?:report|pdf)\b.{0,20}\b(?:download|export)\b",
        re.I,
    )
    _THIRD_PARTY_REPORT_RX = re.compile(
        r"\b(?:earnings|jobs|cpi|ppi|inflation|employment|payrolls?|fomc|fed|gdp|10-?[kq]|annual|quarterly|"
        r"analyst|credit|research|broker|company)['’]?s?\s+reports?\b",
        re.I,
    )

    _REPORT_MARKET_RX = re.compile(
        r"\b(market\s+research|stock\s+report|equity\s+report|ticker|compare)\b",
        re.I,
    )

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._portfolio = PortfolioHealthAgent(llm)
        self._market = MarketResearchAgent(llm)
        self._risk = RiskAnalysisAgent(llm)
        self._news = FinancialNewsAgent(llm)
        self._report = ReportGeneratorAgent(llm)
        self._stub = StubAgent()
        self._advisor = AdvisorAgent(llm)

    async def run(
        self,
        classifier_result: ClassifierResult,
        user: dict,
        query: str = "",
    ) -> AgentResponse:
        intent = classifier_result.intent or ""
        agent = classifier_result.agent or "general_query"
        entities = classifier_result.entities
        label = agent
        has_positions = bool(user.get("positions"))

        # Soft remaps for categories that need live data.
        if self._OPTION_PRICE_RX.search(query or ""):
            agent = label = "financial_calculator"
        if agent == "predictive_analysis":
            agent = "market_research" if entities.tickers else "financial_news"
        elif agent == "investment_strategy":
            # "Should I trim NVDA to rebalance?" is about *my* portfolio, even though
            # it names a ticker — the rebalance / concentration analysis answers it.
            if has_positions and self._PORTFOLIO_ACTION_RX.search(query or ""):
                agent = "portfolio_health"
            elif entities.tickers:
                agent = "market_research"
            elif has_positions:
                agent = "portfolio_health"

        if agent == "report_generator" or self._wants_report(intent, query):
            payload = await self._run_report_ecosystem(entities, user, intent, query)
            timings, wall = _pop_timings(payload)
            return self._build_agent_response(
                "report_generator",
                intent,
                entities,
                payload,
                message=self._message_for_report(payload),
                execution_metadata=self._build_exec_metadata(timings, wall),
            )

        if agent == "financial_news":
            eco = await self._run_news_ecosystem(entities, user, intent, query)
            timings, wall = _pop_timings(eco)
            payload = eco.get("payload") or {}
            return self._build_agent_response(
                label if label != agent else "financial_news",
                intent,
                entities,
                {"market_news": payload},
                message=self._message_for_news(payload),
                execution_metadata=self._build_exec_metadata(timings, wall),
            )

        if agent == "portfolio_health":
            eco = await self._run_portfolio_ecosystem(user, entities, intent, query)
            timings, wall = _pop_timings(eco)
            if eco.get("portfolio") is None:
                return self._build_agent_response(
                    agent,
                    intent,
                    entities,
                    {"error": eco.get("error") or "portfolio analysis failed"},
                    message="Portfolio analysis failed; partial ecosystem data may still be attached.",
                    execution_metadata=self._build_exec_metadata(timings, wall),
                )
            combined = self._synthesise_portfolio_result(
                eco.get("portfolio"),
                eco.get("risk") or {},
                eco.get("news") or {},
            )
            return self._build_agent_response(
                label,
                intent,
                entities,
                combined,
                message=self._message_for_portfolio(combined),
                execution_metadata=self._build_exec_metadata(timings, wall),
            )

        if agent == "market_research":
            tickers = list(entities.tickers or []) or list(self.DEFAULT_MARKET_TICKERS)
            eco = await self._run_market_research_ecosystem(tickers, intent, user, query)
            timings, wall = _pop_timings(eco)
            combined = self._synthesise_market_result(
                eco.get("market"),
                eco.get("news") or {},
                intent,
            )
            return self._build_agent_response(
                label,
                intent,
                entities,
                combined,
                message=self._message_for_market(combined),
                execution_metadata=self._build_exec_metadata(timings, wall),
            )

        if agent == "risk_assessment":
            eco = await self._run_risk_assessment_ecosystem(user, entities, intent, query)
            timings, wall = _pop_timings(eco)
            combined = self._synthesise_risk_assessment_result(eco)
            return self._build_agent_response(
                agent,
                intent,
                entities,
                combined,
                message=self._message_for_risk_ecosystem(combined),
                execution_metadata=self._build_exec_metadata(timings, wall),
            )

        # Education / planning / calculators / product & support questions.
        return await self._advisor.run(label, intent, entities, user, query)

    # --- ecosystems ---------------------------------------------------------

    async def _run_portfolio_ecosystem(
        self, user: dict, entities: Entity, intent: str = "", query: str = "",
    ) -> dict[str, Any]:
        tickers = _top_tickers(user, 6)

        results, timings, wall = await self._run_parallel([
            ("portfolio_health", self._portfolio.run(user, intent=intent, query=query)),
            ("risk_analysis", self._risk.run(user, intent=intent, query=query)),
            ("news_agent", self._news.run(
                tickers=tickers, topics=["portfolio", "market"],
                user=user, intent=intent, query=query,
            )),
        ])

        out: dict[str, Any] = {
            "portfolio": results["portfolio_health"],
            "risk": results["risk_analysis"],
            "news": results["news_agent"],
            "_timings": timings,
            "_wall_ms": wall,
        }
        if results["portfolio_health"] is None:
            out["error"] = "Portfolio analysis failed."
        return out

    async def _run_market_research_ecosystem(
        self, tickers: list[str], intent: str, user: dict, query: str = "",
    ) -> dict[str, Any]:
        results, timings, wall = await self._run_parallel([
            ("market_research", self._market.run(tickers=tickers, intent=intent, query=query)),
            ("news_agent", self._news.run(
                tickers=tickers, topics=[], user=user, intent=intent, query=query,
            )),
        ])
        return {
            "market": results["market_research"],
            "news": results["news_agent"],
            "_timings": timings,
            "_wall_ms": wall,
        }

    async def _run_risk_ecosystem(
        self, user: dict, intent: str = "", query: str = "",
    ) -> dict[str, Any]:
        tickers = _top_tickers(user, 6)
        results, timings, wall = await self._run_parallel([
            ("risk_analysis", self._risk.run(user, intent=intent, query=query)),
            ("news_agent", self._news.run(
                tickers=tickers, topics=["market risk", "volatility"],
                user=user, intent=intent, query=query,
            )),
        ])
        return {
            "risk": results["risk_analysis"],
            "news": results["news_agent"],
            "_timings": timings,
            "_wall_ms": wall,
        }

    async def _run_risk_assessment_ecosystem(
        self, user: dict, entities: Entity, intent: str = "", query: str = "",
    ) -> dict[str, Any]:
        """Risk primary path plus ``portfolio_health`` (see ``PARALLEL_PAIRS``) and news."""
        tickers = list(entities.tickers or []) or _top_tickers(user, 6)

        results, timings, wall = await self._run_parallel([
            ("portfolio_health", self._portfolio.run(user, intent=intent, query=query)),
            ("risk_analysis", self._risk.run(user, intent=intent, query=query)),
            ("news_agent", self._news.run(
                tickers=tickers, topics=["market risk", "volatility"],
                user=user, intent=intent, query=query,
            )),
        ])
        return {
            "portfolio": results["portfolio_health"],
            "risk": results["risk_analysis"],
            "news": results["news_agent"],
            "_timings": timings,
            "_wall_ms": wall,
        }

    async def _run_news_ecosystem(
        self, entities: Entity, user: dict, intent: str = "", query: str = "",
    ) -> dict[str, Any]:
        tickers = list(entities.tickers or [])
        topics = list(entities.topics or []) or ["markets"]
        results, timings, wall = await self._run_parallel([
            ("news_agent", self._news.run(
                tickers=tickers, topics=topics, user=user, intent=intent, query=query,
            )),
        ])
        return {
            "payload": results["news_agent"] or {},
            "_timings": timings,
            "_wall_ms": wall,
        }

    async def _run_report_ecosystem(
        self, entities: Entity, user: dict, intent: str, query: str = "",
    ) -> dict[str, Any]:
        report_type = self._infer_report_type(intent, entities, query)
        tickers = list(entities.tickers or [])
        low_q = (query or "").lower()
        fmt = "markdown" if re.search(r"\b(markdown|md)\b", low_q) and "pdf" not in low_q else "pdf"
        if report_type == "market" and not tickers:
            tickers = [str(p["ticker"]).upper() for p in (user.get("positions") or []) if p.get("ticker")][:6]
            if not tickers:
                tickers = list(self.DEFAULT_MARKET_TICKERS)

        pre: dict[str, Any] = {}
        if report_type == "portfolio":
            pre = await self._run_portfolio_ecosystem(user, entities, intent, query)
        elif report_type == "market" and tickers:
            pre = await self._run_market_research_ecosystem(tickers, intent, user, query)
        elif report_type == "risk":
            pre = await self._run_risk_ecosystem(user, intent, query)
        elif report_type == "comparison":
            pre = await self._run_market_research_ecosystem(tickers, intent, user, query)

        # Analyst narrative (strong model, grounded on the prefetched numbers) is
        # embedded in the document and re-used as the chat answer.
        pre_clean = {k: v for k, v in pre.items() if not k.startswith("_")} if pre else {}
        narrative = await self._report_narrative(report_type, pre_clean, user, query)

        # Render the report serially after prefetch so timings reflect reality.
        report_results, report_timings, report_wall = await self._run_parallel([
            ("report_generator", self._report.run(
                report_type, user, tickers or None, fmt, prefetch=pre_clean, narrative=narrative,
            )),
        ])

        # Merge prefetch + report timings; wall_time_ms is the sum (sequential phases).
        merged_timings: dict[str, int] = {}
        merged_wall = 0.0
        if pre:
            merged_timings.update(pre.get("_timings") or {})
            merged_wall += float(pre.get("_wall_ms") or 0.0)
        merged_timings.update(report_timings)
        merged_wall += report_wall

        out: dict[str, Any] = {
            "report_type": report_type,
            "report": report_results["report_generator"] or {},
            "narrative": narrative,
            "_timings": merged_timings,
            "_wall_ms": merged_wall,
        }
        if pre_clean:
            out["prefetch"] = pre_clean
        return out

    async def _report_narrative(self, report_type: str, pre: dict[str, Any], user: dict, query: str) -> str | None:
        """Executive summary for the report (non-streaming); deterministic fallback."""
        from src import synthesis
        from src.llm import get_llm_client

        if not pre:
            return None
        fake = {}
        if pre.get("portfolio") is not None:
            fake["portfolio_health"] = pre["portfolio"]
        if pre.get("risk"):
            fake["risk_analysis"] = pre["risk"]
        if pre.get("market") is not None:
            fake["market_research"] = pre["market"]
        if pre.get("news"):
            fake["market_news"] = pre["news"]
        # The user's request ("make me a PDF…") is NOT the question to answer here —
        # the model writes the summary that goes inside the generated document.
        digest = synthesis.build_digest(
            AgentResponse(agent=f"{report_type}_report", implemented=True, intent="report",
                          entities=Entity(), result=fake, message=""),
            user,
            f"Write the executive summary of this {report_type} report (the document has already been generated).",
        )
        try:
            text = await asyncio.wait_for(
                synthesis.complete_narrative(get_llm_client(tier="strong"), digest), timeout=25,
            )
            if text and text.strip():
                return text.strip()
        except Exception as e:
            logger.warning("report_narrative_failed: %s", str(e)[:200])
        return synthesis.fallback_narrative(digest)

    # --- synthesis ----------------------------------------------------------

    def _synthesise_portfolio_result(
        self,
        portfolio_result: PortfolioHealthResult | dict | None,
        risk_result: dict[str, Any],
        news_result: dict[str, Any],
    ) -> dict[str, Any]:
        ph: dict[str, Any]
        if portfolio_result is None:
            ph = {}
        elif isinstance(portfolio_result, PortfolioHealthResult):
            ph = portfolio_result.model_dump()
        else:
            ph = dict(portfolio_result)

        summary = self._ecosystem_summary_portfolio(ph, risk_result, news_result)
        return {
            "portfolio_health": ph,
            "risk_analysis": risk_result,
            "market_news": news_result,
            "ecosystem_summary": summary,
        }

    def _synthesise_market_result(
        self,
        market_result: Any,
        news_result: dict[str, Any],
        intent: str,
    ) -> dict[str, Any]:
        market_dict: dict[str, Any]
        if market_result is None:
            market_dict = {}
        elif hasattr(market_result, "model_dump"):
            market_dict = market_result.model_dump()
        elif isinstance(market_result, dict):
            market_dict = market_result
        else:
            market_dict = {"raw": str(market_result)}

        snaps = market_dict.get("snapshots") or []
        parts: list[str] = []
        if snaps:
            quotes = ", ".join(
                f"{s.get('ticker')} {s.get('currency', 'USD')} {s.get('current_price'):.2f} "
                f"({s.get('day_change_pct'):+.2f}%)"
                for s in snaps[:3]
                if isinstance(s.get('current_price'), (int, float))
            )
            if quotes:
                parts.append(f"Live tape — {quotes}.")

        comp = market_dict.get("comparison_note")
        if comp:
            parts.append(str(comp).strip())

        articles = (news_result or {}).get("articles") or []
        if articles:
            head = articles[0].get("title") or ""
            parts.append(
                f"Parallel news scan: {len(articles)} articles"
                f"{f' — top headline “{head[:80]}…”' if head else ''}."
            )
        elif snaps:
            parts.append("Parallel news scan returned no headlines (likely rate-limit).")

        summ = " ".join(parts) or f"Market research completed for: {intent}."
        return {
            "market_research": market_dict,
            "market_news": news_result,
            "ecosystem_summary": summ.strip(),
        }

    def _synthesise_risk_assessment_result(self, eco: dict[str, Any]) -> dict[str, Any]:
        portfolio = eco.get("portfolio")
        risk = eco.get("risk") or {}
        news = eco.get("news") or {}

        ph: dict[str, Any]
        if portfolio is None:
            ph = {}
        elif hasattr(portfolio, "model_dump"):
            ph = portfolio.model_dump()
        else:
            ph = dict(portfolio)

        parts: list[str] = []
        var = risk.get("var") or {}
        var95 = var.get("one_day_95")
        var99 = var.get("one_day_99")
        if isinstance(var95, (int, float)) and isinstance(var99, (int, float)):
            parts.append(
                f"1-day VaR: ${var95:,.0f} at 95% / ${var99:,.0f} at 99% confidence."
            )

        sharpe = risk.get("sharpe_ratio_annualised")
        max_dd = risk.get("max_drawdown_pct")
        if isinstance(sharpe, (int, float)) and isinstance(max_dd, (int, float)):
            parts.append(f"Sharpe ≈ {sharpe:.2f}; trailing max drawdown {max_dd:+.2f}%.")

        stress = risk.get("stress_tests") or []
        worst = min(stress, key=lambda s: s.get("portfolio_loss_pct", 0)) if stress else {}
        if worst:
            parts.append(
                f"Worst modeled shock — {worst.get('scenario', 'n/a')}: "
                f"{worst.get('portfolio_loss_pct', 'n/a')}% drawdown."
            )

        arts = news.get("articles") or []
        if arts:
            counts = news.get("sentiment_counts") or {}
            parts.append(
                f"Macro news overlay: {len(arts)} articles "
                f"(pos {counts.get('positive', 0)} / neu {counts.get('neutral', 0)} / "
                f"neg {counts.get('negative', 0)})."
            )

        return {
            "portfolio_health": ph,
            "risk_analysis": risk,
            "market_news": news,
            "ecosystem_summary": " ".join(parts) or "Risk analysis completed.",
        }

    def _ecosystem_summary_portfolio(
        self,
        portfolio: dict[str, Any],
        risk: dict[str, Any],
        news: dict[str, Any],
    ) -> str:
        """Build a numeric, non-redundant summary so it doesn't repeat what observations say."""
        perf = portfolio.get("performance") or {}
        conc = portfolio.get("concentration_risk") or {}
        bench = portfolio.get("benchmark_comparison") or {}

        parts: list[str] = []

        cv = perf.get("current_value_total")
        tr = perf.get("total_return_pct")
        bm = bench.get("benchmark_return_pct")
        bm_name = bench.get("benchmark") or "benchmark"
        if isinstance(cv, (int, float)) and cv > 0:
            tr_str = f"{tr:+.2f}%" if isinstance(tr, (int, float)) else "n/a"
            bm_str = f"{bm:+.2f}%" if isinstance(bm, (int, float)) else "n/a"
            parts.append(
                f"Portfolio value sits at ${cv:,.0f} (return {tr_str} vs {bm_name} {bm_str})."
            )

        flag = (conc.get("flag") or "").lower()
        top = conc.get("top_position_pct")
        if flag in {"medium", "high"} and isinstance(top, (int, float)):
            parts.append(f"Concentration is {flag}: top holding ≈ {top:.1f}% of book.")

        stress = risk.get("stress_tests") or []
        worst = min(stress, key=lambda s: s.get("portfolio_loss_pct", 0)) if stress else {}
        if worst:
            parts.append(
                f"Worst modeled stress scenario ({worst.get('scenario', 'historical shock')}): "
                f"{worst.get('portfolio_loss_pct', 'n/a')}% drawdown."
            )

        arts = news.get("articles") or []
        if arts:
            counts = news.get("sentiment_counts") or {}
            n_total = news.get("total_results") or len(arts)
            sent_summary = (
                f"pos {counts.get('positive', 0)} / neu {counts.get('neutral', 0)} / "
                f"neg {counts.get('negative', 0)}"
            )
            parts.append(f"News overlay: {n_total} articles ({sent_summary}).")

        return " ".join(parts) or "Portfolio analytics completed."

    def _build_agent_response(
        self,
        agent: str,
        intent: str,
        entities: Entity,
        result: dict[str, Any],
        *,
        implemented: bool = True,
        message: str | None = None,
        execution_metadata: ExecutionMetadata | None = None,
    ) -> AgentResponse:
        # Strip private bookkeeping (``_timings``/``_wall_ms``) before the result
        # ships to the client — those values live on ``execution_metadata`` instead.
        if isinstance(result, dict):
            clean = {k: v for k, v in result.items() if not str(k).startswith("_")}
        else:
            clean = result
        return AgentResponse(
            agent=agent,
            implemented=implemented,
            intent=intent,
            entities=entities,
            result=clean,
            message=message or f"Completed {agent} orchestration.",
            execution_metadata=execution_metadata,
        )

    async def _safe_run(self, name: str, coro: Awaitable[Any]) -> tuple[Any, float]:
        """Run a coroutine, swallow exceptions, and return (result_or_None, elapsed_ms)."""
        start = time.perf_counter()
        try:
            result = await coro
            duration_ms = (time.perf_counter() - start) * 1000
            logger.info("agent=%s status=success duration=%.0fms", name, duration_ms)
            return result, duration_ms
        except Exception as e:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "agent=%s status=error duration=%.0fms error=%s",
                name,
                duration_ms,
                e,
            )
            return None, duration_ms

    async def _run_parallel(
        self, items: list[tuple[str, Awaitable[Any]]],
    ) -> tuple[dict[str, Any], dict[str, int], float]:
        """Fan out named coroutines, capture per-task ms + wall-clock ms.

        Returns ``(results_by_name, timings_by_name_ms, wall_time_ms)``.
        Wall time is real awaited time (the parallelism win); timings sum
        gives the sequential estimate.
        """
        wall_start = time.perf_counter()
        gathered = await asyncio.gather(*(self._safe_run(n, c) for n, c in items))
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        results: dict[str, Any] = {}
        timings: dict[str, int] = {}
        for (name, _), (res, ms) in zip(items, gathered):
            results[name] = res
            timings[name] = round(ms)
        return results, timings, wall_ms

    @staticmethod
    def _build_exec_metadata(
        timings: dict[str, int], wall_ms: float,
    ) -> ExecutionMetadata:
        """Pack timings into the ExecutionMetadata that ships to the UI."""
        agents_ran = list(timings.keys())
        seq_ms = int(sum(timings.values()))
        wall = int(round(wall_ms))
        return ExecutionMetadata(
            agents_ran=agents_ran,
            timings=timings,
            parallel=len(agents_ran) > 1,
            wall_time_ms=wall,
            sequential_time_ms=seq_ms,
            time_saved_ms=max(0, seq_ms - wall),
        )

    # --- helpers ------------------------------------------------------------

    def _wants_report(self, intent: str, query: str = "") -> bool:
        q = query or ""
        if self._REPORT_REQUEST_RX.search(q):
            return not (self._THIRD_PARTY_REPORT_RX.search(q) and not re.search(r"\bpdf\b", q, re.I))
        return bool(re.search(r"(generate|create|export|download|produce|build)[\s\w-]{0,30}?(report|pdf)", intent or "", re.I))

    def _infer_report_type(self, intent: str, entities: Entity, query: str = "") -> str:
        low = f"{(intent or '').lower()} {(query or '').lower()}"
        tickers = list(entities.tickers or [])
        if ("compar" in low or " vs " in f" {low} " or "versus" in low) and len(tickers) >= 2:
            return "comparison"
        if "risk" in low or re.search(r"\bvar\b", low) or "stress" in low:
            return "risk"
        if self._REPORT_MARKET_RX.search(low) or (tickers and "portfolio" not in low and "report" in low):
            return "market"
        return "portfolio"

    def _message_for_portfolio(self, combined: dict[str, Any]) -> str:
        return str(combined.get("ecosystem_summary") or "").strip() or (
            "Ran portfolio, risk, and news pipelines and merged the ecosystem output."
        )

    def _message_for_market(self, combined: dict[str, Any]) -> str:
        return str(combined.get("ecosystem_summary") or "").strip() or (
            "Merged market research with parallel news scans."
        )

    def _message_for_risk_ecosystem(self, combined: dict[str, Any]) -> str:
        return str(combined.get("ecosystem_summary") or "").strip() or (
            "Combined portfolio context with quantitative risk and news overlays."
        )

    def _message_for_news(self, payload: dict[str, Any]) -> str:
        n = payload.get("total_results") or len(payload.get("articles") or [])
        summary = str(payload.get("summary") or "").strip()
        head = (
            f" Top: “{(payload.get('articles') or [{}])[0].get('title', '')[:80]}…”."
            if (payload.get("articles") or [])
            else ""
        )
        if summary:
            return f"{summary}{head}"
        return f"News enrichment returned {n} deduplicated articles with sentiment tags.{head}"

    def _message_for_report(self, payload: dict[str, Any]) -> str:
        rp = payload.get("report") or {}
        fn = rp.get("filename") or "report"
        path = rp.get("file_path") or ""
        rt = payload.get("report_type", "portfolio")
        # Surface the first non-blank section of the markdown so the chat shows real content.
        preview = ""
        content = rp.get("content")
        if isinstance(content, str) and content.strip():
            for line in content.splitlines():
                if line.strip() and not line.startswith("#"):
                    preview = line.strip()
                    break
        loc = f" Saved to {path}." if path else ""
        head = f"Generated {rt} report ({fn})."
        return f"{head}{loc}{(' ' + preview) if preview else ''}"


def _top_tickers(user: dict, n: int) -> list[str]:
    """Largest holdings by cost basis — keeps news overlays focused and fast."""
    rows = []
    for p in user.get("positions") or []:
        if not p.get("ticker"):
            continue
        try:
            w = float(p.get("quantity") or 0) * float(p.get("avg_cost") or 0)
        except (TypeError, ValueError):
            w = 0.0
        rows.append((w, str(p["ticker"]).upper()))
    out: list[str] = []
    for _, t in sorted(rows, reverse=True):
        if t not in out:
            out.append(t)
    return out[:n]


def _pop_timings(eco: dict[str, Any]) -> tuple[dict[str, int], float]:
    """Extract and remove the orchestrator's private timing keys from an ecosystem dict."""
    timings = eco.pop("_timings", None) or {}
    wall = float(eco.pop("_wall_ms", 0.0) or 0.0)
    return timings, wall


class FinsightAgnoTeam:
    """Native Agno ``Team`` coordinator with deterministic ``FinsightOrchestrator`` fallback.

    Two teams are created up-front:
      * ``portfolio_team`` runs in ``coordinate`` mode (this Agno build's analogue of
        the requested ``collaborate`` mode) for portfolio / risk-assessment queries.
      * ``research_team`` runs in ``route`` mode for market / news / report queries —
        the team leader picks the single best specialist.

    When no ``OPENAI_API_KEY`` / ``GROQ_API_KEY`` is configured, every call short-circuits
    to ``FinsightOrchestrator`` so existing tests and the no-key demo path still work.
    """

    PORTFOLIO_AGENTS = ("portfolio_health", "risk_assessment")
    RESEARCH_AGENTS = ("market_research", "predictive_analysis")

    def __init__(self, llm: LLMClient | None = None) -> None:
        from src.llm import get_llm_client
        from src.llm.agno_model import get_agno_model, get_agno_model_strong

        self._llm = llm or get_llm_client()
        self._fallback = FinsightOrchestrator(self._llm)
        self._stub = StubAgent()

        model = get_agno_model()
        strong = get_agno_model_strong() or model
        self._available = model is not None
        self._portfolio_team: Team | None = None
        self._research_team: Team | None = None
        self._news_agent: Agent | None = None
        self._report_agent: Agent | None = None

        if not self._available:
            return

        try:
            from src.mcp import (
                calculator_mcp,
                portfolio_analytics_mcp,
                report_mcp,
                web_search_mcp,
                yfinance_mcp,
            )

            portfolio_agent = Agent(
                name="Portfolio Health Analyst",
                role="Analyses portfolio holdings, concentration risk, and performance",
                model=model,
                tools=[yfinance_mcp, portfolio_analytics_mcp, calculator_mcp],
                instructions=[
                    "Analyse portfolio health comprehensively.",
                    "Always fetch live prices for all positions.",
                    "Compute concentration, performance, and benchmark comparison.",
                    "Provide plain-language observations.",
                    "For price quotes use get_price_snapshot per ticker; avoid screen_stocks unless comparing many tickers "
                    "(screen_stocks is serialized and slow).",
                ],
                structured_outputs=False,
            )
            risk_agent = Agent(
                name="Risk Analyst",
                role="Computes portfolio risk metrics including VaR and stress tests",
                model=model,
                tools=[yfinance_mcp, portfolio_analytics_mcp],
                instructions=[
                    "Compute Value at Risk at 95% and 99% confidence.",
                    "Run all five stress test scenarios.",
                    "Identify dangerous position correlations above 0.7.",
                    "Calculate Sharpe ratio and explain it plainly.",
                ],
                structured_outputs=False,
            )
            market_agent = Agent(
                name="Market Research Analyst",
                role="Researches individual stocks and market conditions",
                model=model,
                tools=[yfinance_mcp, web_search_mcp],
                instructions=[
                    "Fetch comprehensive price and fundamental data.",
                    "Search for recent relevant news.",
                    "Compare multiple tickers when provided.",
                    "Highlight the most important metric for investors.",
                    "For 2–4 tickers call get_price_snapshot once each instead of screen_stocks.",
                ],
                structured_outputs=False,
            )
            news_agent = Agent(
                name="Financial News Analyst",
                role="Aggregates and analyses financial news with sentiment scoring",
                model=model,
                tools=[web_search_mcp],
                instructions=[
                    "Search for news about all mentioned tickers.",
                    "For web_search tools always pass valid JSON arguments: every string "
                    "parameter must be a non-empty string (never null). Use concrete "
                    "ticker symbols from the portfolio for company/news queries, not the "
                    "client's personal name as a company name.",
                    "Use search_financial_news with short queries; keep max_results at 5 "
                    "unless the user explicitly asks for more, and never above 10.",
                    "Score sentiment for each article.",
                    "Identify the most market-moving headlines.",
                    "Summarise in three sentences what matters most.",
                ],
                structured_outputs=False,
            )
            report_agent = Agent(
                name="Report Generator",
                role="Creates formatted financial reports in PDF or Markdown",
                model=model,
                tools=[report_mcp, yfinance_mcp],
                instructions=[
                    "Generate comprehensive, well-structured reports.",
                    "Always include an executive summary.",
                    "Include data tables for all quantitative information.",
                    "End every report with the regulatory disclaimer.",
                ],
                structured_outputs=False,
            )

            # ``coordinate`` is this Agno build's collaborate-style mode:
            # the leader fans the task out and synthesises member outputs.
            self._portfolio_team = Team(
                name="Portfolio Analysis Team",
                mode="coordinate",
                model=strong,
                members=[portfolio_agent, risk_agent, news_agent],
                instructions=[
                    "You coordinate a team of financial specialists for Finsight AI.",
                    "For portfolio queries every specialist analyses in parallel.",
                    "Synthesise their outputs into one unified response.",
                    "The portfolio analyst handles holdings and performance.",
                    "The risk analyst handles VaR, stress tests, and correlations.",
                    "The news analyst handles recent market news and sentiment.",
                    "Combine insights into a clear, actionable response.",
                    "Always include the regulatory disclaimer.",
                ],
                markdown=True,
                debug_mode=True,
            )
            self._research_team = Team(
                name="Market Research Team",
                mode="route",
                model=strong,
                members=[market_agent, news_agent, report_agent],
                instructions=[
                    "Route financial research queries to the right specialist.",
                    "Market data and stock analysis -> Market Research Analyst.",
                    "News and sentiment queries -> Financial News Analyst.",
                    "Report generation requests -> Report Generator.",
                    "For compare queries route to Market Research Analyst.",
                ],
                debug_mode=True,
            )
            self._news_agent = news_agent
            self._report_agent = report_agent
        except Exception as e:
            logger.warning("FinsightAgnoTeam construction failed: %s", e)
            self._available = False

    @staticmethod
    def _groq_error_blob(response: Any) -> str:
        parts: list[str] = [str(getattr(response, "content", "") or "")]
        for attr in ("messages", "errors", "error", "output"):
            if hasattr(response, attr):
                parts.append(str(getattr(response, attr) or ""))
        return " ".join(parts).lower()

    @classmethod
    def _should_retry_groq_rate_limit(cls, response: Any) -> bool:
        if not cls._agno_response_failed(response):
            return False
        b = cls._groq_error_blob(response)
        if "context length" in b or "reduce the length" in b or "too long" in b:
            return False
        return (
            "429" in b
            or "rate limit" in b
            or "rate_limit" in b
            or "too many requests" in b
            or "tokens per minute" in b
        )

    async def _agno_arun_with_retries(self, runner: Any, prompt: str) -> Any:
        """Groq free tier often returns 429 mid-team-run; brief backoff preserves the Agno path."""
        if os.environ.get("GROQ_API_KEY", "").strip() and not os.environ.get(
            "OPENAI_API_KEY", ""
        ).strip():
            pre = float(os.environ.get("GROQ_TEAM_PREFLIGHT_SLEEP_S", "2"))
            if pre > 0:
                await asyncio.sleep(pre)
        max_attempts = max(1, min(5, int(os.environ.get("AGNO_TEAM_RETRY_ATTEMPTS", "2"))))
        base = float(os.environ.get("AGNO_TEAM_RETRY_BASE_S", "18"))
        last: Any = None
        for i in range(max_attempts):
            last = await runner.arun(prompt, stream=False)
            if not self._agno_response_failed(last):
                return last
            if i >= max_attempts - 1 or not self._should_retry_groq_rate_limit(last):
                return last
            wait_s = base * (1.35**i)
            logger.warning(
                "agno_groq_transient_retry",
                extra={"attempt": i + 1, "wait_s": round(wait_s, 2)},
            )
            await asyncio.sleep(wait_s)
        return last

    async def run(
        self,
        classifier_result: ClassifierResult,
        user: dict,
        query: str = "",
    ) -> AgentResponse:
        if not self._available:
            return await self._fallback.run(classifier_result, user, query=query)

        agent = (classifier_result.agent or "general_query").strip()
        intent = classifier_result.intent or ""
        entities = classifier_result.entities

        try:
            if agent in self.PORTFOLIO_AGENTS:
                resp = await self._run_portfolio_team(agent, user, intent, entities)
            elif agent in self.RESEARCH_AGENTS:
                resp = await self._run_research_team(agent, intent, entities, user)
            elif agent == "financial_news":
                resp = await self._run_news_direct(intent, entities, user)
            elif agent == "report_generator":
                resp = await self._run_report_direct(intent, entities, user)
            else:
                return await self._fallback.run(classifier_result, user, query=query)

            # If the Agno path returned no usable content (or an error-shaped
            # one — e.g. "Connection error." when Groq is unreachable), fall
            # back to the deterministic orchestrator so the user still gets a
            # real answer with rich numbers.
            if resp is None or self._is_empty_team_response(resp):
                logger.warning(
                    "agno_team_empty_response_fallback",
                    extra={"agent": agent, "intent": intent},
                )
                return await self._fallback.run(classifier_result, user, query=query)
            return resp
        except Exception as e:
            logger.error("AgnoTeam error: %s", e)
            return await self._fallback.run(classifier_result, user, query=query)

    # Short error-shaped texts that some Agno providers surface as ``content``
    # when their underlying HTTP call fails (e.g. Groq rate-limit / network
    # outage) or when the run is cancelled (e.g. asyncio timeout reaching
    # the team.arun coroutine). Treated as empty so we transparently fall
    # back to the deterministic orchestrator path.
    _ERROR_CONTENT_MARKERS = (
        "connection error",
        "i encountered an error",
        "i'm sorry",
        "im sorry",
        "an error occurred",
        "rate limit",
        "rate_limit",
        "too many requests",
        "tokens per minute",
        "tpm",
        "429",
        "request failed",
        "unauthorized",
        "invalid api key",
        "timeout",
        "unable to assist",
        "service unavailable",
        "operation cancelled by user",
        "operation canceled by user",
        "request cancelled",
        "request canceled",
        "run cancelled",
        "run canceled",
    )
    # Long responses that are actually provider errors (Groq 429 JSON, etc.).
    _ERROR_CONTENT_MARKERS_LONG = (
        "rate limit",
        "rate_limit",
        "too many requests",
        "tokens per minute",
        "429",
        "rate_limit_exceeded",
        "function arguments are not a valid json",
        "not a valid json object",
        "invalid_request_error",
        "context length exceeded",
    )

    @classmethod
    def _is_empty_team_response(cls, resp: AgentResponse) -> bool:
        result = resp.result if isinstance(resp.result, dict) else None
        if result is None:
            return True
        content = result.get("content")
        if content is None:
            return True
        if not isinstance(content, str):
            return False
        text = content.strip()
        if not text:
            return True
        head = text[:8000].lower()
        if any(marker in head for marker in cls._ERROR_CONTENT_MARKERS_LONG):
            return True
        if len(text) <= 280:
            if any(marker in head for marker in cls._ERROR_CONTENT_MARKERS):
                return True
        return False

    @staticmethod
    def _agno_response_failed(response: Any) -> bool:
        """Failure = Agno ``RunStatus.error`` *or* ``RunStatus.cancelled`` / ``paused`` — anything
        that means we shouldn't surface the team's content directly to the user."""
        status = getattr(response, "status", None)
        if status is None:
            return False
        try:
            label = str(getattr(status, "value", status)).upper()
            return label.endswith(("ERROR", "CANCELLED", "CANCELED", "PAUSED"))
        except Exception:
            return False

    async def _run_portfolio_team(
        self, agent: str, user: dict, intent: str, entities: Entity,
    ) -> AgentResponse | None:
        assert self._portfolio_team is not None
        prompt = self._build_portfolio_prompt(user, intent)
        start = time.perf_counter()
        response = await self._agno_arun_with_retries(self._portfolio_team, prompt)
        wall_ms = int((time.perf_counter() - start) * 1000)
        if self._agno_response_failed(response):
            return None
        content = self._extract_content(response)
        meta = ExecutionMetadata(
            agents_ran=["portfolio_health", "risk_analysis", "news_agent"],
            timings={"portfolio_team": wall_ms},
            parallel=True,
            wall_time_ms=wall_ms,
            sequential_time_ms=wall_ms,
            time_saved_ms=0,
        )
        return AgentResponse(
            agent=agent,
            implemented=True,
            intent=intent,
            entities=entities,
            result={
                "content": content,
                "team": "portfolio_analysis_team",
                "mode": "coordinate",
                "members": ["portfolio_analyst", "risk_analyst", "news_analyst"],
            },
            message=self._snippet(content),
            execution_metadata=meta,
        )

    async def _run_research_team(
        self, agent: str, intent: str, entities: Entity, user: dict,
    ) -> AgentResponse | None:
        assert self._research_team is not None
        tickers = list(entities.tickers or [])
        prompt = (
            f"{intent}. Tickers: {', '.join(tickers) if tickers else 'none specified'}. "
            f"User: {user.get('name') or 'investor'} (risk {user.get('risk_profile') or 'unknown'})."
        )
        start = time.perf_counter()
        response = await self._agno_arun_with_retries(self._research_team, prompt)
        wall_ms = int((time.perf_counter() - start) * 1000)
        if self._agno_response_failed(response):
            return None
        content = self._extract_content(response)
        meta = ExecutionMetadata(
            agents_ran=["market_research"],
            timings={"research_team": wall_ms},
            parallel=False,
            wall_time_ms=wall_ms,
            sequential_time_ms=wall_ms,
            time_saved_ms=0,
        )
        return AgentResponse(
            agent="market_research" if agent != "report_generator" else agent,
            implemented=True,
            intent=intent,
            entities=entities,
            result={
                "content": content,
                "team": "market_research_team",
                "mode": "route",
            },
            message=self._snippet(content),
            execution_metadata=meta,
        )

    async def _run_news_direct(
        self, intent: str, entities: Entity, user: dict,
    ) -> AgentResponse | None:
        assert self._news_agent is not None
        tickers = list(entities.tickers or [])
        prompt = (
            f"News digest for: {intent}. Tickers: "
            f"{', '.join(tickers) if tickers else 'broad market'}."
        )
        start = time.perf_counter()
        response = await self._agno_arun_with_retries(self._news_agent, prompt)
        wall_ms = int((time.perf_counter() - start) * 1000)
        if self._agno_response_failed(response):
            return None
        content = self._extract_content(response)
        meta = ExecutionMetadata(
            agents_ran=["news_agent"],
            timings={"news_agent": wall_ms},
            parallel=False,
            wall_time_ms=wall_ms,
            sequential_time_ms=wall_ms,
            time_saved_ms=0,
        )
        return AgentResponse(
            agent="financial_news",
            implemented=True,
            intent=intent,
            entities=entities,
            result={"content": content},
            message=self._snippet(content),
            execution_metadata=meta,
        )

    async def _run_report_direct(
        self, intent: str, entities: Entity, user: dict,
    ) -> AgentResponse | None:
        assert self._report_agent is not None
        tickers = list(entities.tickers or [])
        pos_blob = json.dumps(user.get("positions") or [], default=str)
        if len(pos_blob) > 4500:
            pos_blob = pos_blob[:4497] + "..."
        prompt = (
            f"Generate a financial report. Intent: {intent}. Tickers: "
            f"{', '.join(tickers) if tickers else 'portfolio'}. "
            f"User positions JSON (truncated if long): {pos_blob}."
        )
        start = time.perf_counter()
        response = await self._agno_arun_with_retries(self._report_agent, prompt)
        wall_ms = int((time.perf_counter() - start) * 1000)
        if self._agno_response_failed(response):
            return None
        content = self._extract_content(response)
        meta = ExecutionMetadata(
            agents_ran=["report_generator"],
            timings={"report_generator": wall_ms},
            parallel=False,
            wall_time_ms=wall_ms,
            sequential_time_ms=wall_ms,
            time_saved_ms=0,
        )
        return AgentResponse(
            agent="report_generator",
            implemented=True,
            intent=intent,
            entities=entities,
            result={"content": content},
            message=self._snippet(content),
            execution_metadata=meta,
        )

    def _build_portfolio_prompt(self, user: dict, intent: str) -> str:
        from src.session import agno_memory

        positions = user.get("positions") or []
        if positions:
            pos_text = "\n".join(
                f"- {p.get('ticker')}: {p.get('quantity')} shares, "
                f"avg cost ${p.get('avg_cost')}, bought {p.get('purchased_at')}"
                for p in positions
            )
        else:
            pos_text = "No positions (new investor)"
        bench = (user.get("preferences") or {}).get("preferred_benchmark") or "S&P 500"
        memory_text = agno_memory.format_for_prompt(user.get("_memories") or [])
        if len(memory_text) > 1400:
            memory_text = memory_text[:1397] + "…\n"
        return (
            f"{memory_text}"
            f"User: {user.get('name') or 'Unknown'} | Age: {user.get('age')} | "
            f"Risk Profile: {user.get('risk_profile')} | Currency: {user.get('base_currency') or 'USD'}\n\n"
            f"Portfolio Positions:\n{pos_text}\n\n"
            f"Benchmark: {bench}\n\n"
            f"Query: {intent}\n\n"
            "Please provide a comprehensive analysis covering portfolio health, "
            "risk metrics, and relevant market news."
        )

    @staticmethod
    def _extract_content(response: Any) -> Any:
        return getattr(response, "content", response)

    @staticmethod
    def _snippet(content: Any) -> str:
        text = str(content or "").strip()
        return text[:200] if text else "Team response completed."


__all__ = ["FinsightOrchestrator", "FinsightAgnoTeam"]
