"""Report orchestrator: collects live data and dispatches to ``report_mcp`` tools."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from agno.agent import Agent

from src.agents.news_agent import FinancialNewsAgent
from src.agents.risk_analysis import RiskAnalysisAgent
from src.agents.agno_react import coerce_json_dict
from src.llm.agno_model import get_agno_model
from src.llm.base import LLMClient
from src.logging_config import get_logger
from src.mcp import portfolio_analytics_mcp, report_mcp, web_search_mcp, yfinance_mcp

logger = get_logger("agents.report_generator")

REPORT_REACT_INSTRUCTIONS = [
    "You are a Financial Report Generator for Finsight AI.",
    "Generate comprehensive reports with all available data from tools.",
    "Always include an executive summary section first.",
    "Include a data table for all positions or tickers.",
    "Always end with the regulatory disclaimer.",
    "Default format is markdown unless the user explicitly requests PDF.",
    "Return the tool result object from the report generator tools (file_path, content, format).",
]


def _report_agno_payload_ok(d: dict[str, Any]) -> bool:
    if not isinstance(d, dict) or not d.get("format"):
        return False
    if d.get("error") and not d.get("file_path") and not d.get("content"):
        return False
    return bool(d.get("file_path") or d.get("content"))


class ReportGeneratorAgent:
    """Glue layer: gathers data via the existing analytical agents + MCP, then renders via ``report_mcp``."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._report = report_mcp
        self._yf = yfinance_mcp
        self._search = web_search_mcp
        self._agno_react_checked = False
        self._agno_react: Agent | None = None

    def _ensure_agno_react(self) -> Agent | None:
        if self._agno_react_checked:
            return self._agno_react
        self._agno_react_checked = True
        from src.llm.agno_model import agent_tool_loops_enabled

        if not agent_tool_loops_enabled():
            self._agno_react = None
            return None
        model = get_agno_model()
        if model is None:
            self._agno_react = None
            return None
        try:
            self._agno_react = Agent(
                name="Financial Report Generator",
                model=model,
                tools=[report_mcp, yfinance_mcp, portfolio_analytics_mcp],
                instructions=REPORT_REACT_INSTRUCTIONS,
                markdown=False,
                structured_outputs=False,
                debug_mode=True,
            )
        except Exception as e:
            logger.warning("Report Agno Agent construction failed: %s", e)
            self._agno_react = None
        return self._agno_react

    def _build_report_agno_prompt(
        self,
        report_type: str,
        user: dict,
        tickers: list[str] | None,
        format: str,
    ) -> str:
        rt = (report_type or "").strip().lower()
        tlist = ", ".join(tickers or []) or "(none)"
        pos_blob = json.dumps(user.get("positions") or [], default=str)[:6000]
        return "\n".join([
            f"report_type: {rt}",
            f"output_format: {format}",
            f"tickers: {tlist}",
            f"user_name: {user.get('name')}",
            f"positions_json: {pos_blob}",
            "",
            "Call report tools as needed to produce the artefact; return the final dict with file_path/content.",
        ])

    # ---------- Agno surface ----------
    def as_agno_agent(self) -> Agent:
        ag = self._ensure_agno_react()
        if ag is None:
            raise RuntimeError(
                "ReportGeneratorAgent.as_agno_agent requires OPENAI_API_KEY or GROQ_API_KEY."
            )
        return ag

    # ---------- dispatch ----------
    async def run(
        self,
        report_type: str,
        user: dict,
        tickers: list[str] | None = None,
        format: str = "markdown",
        prefetch: dict | None = None,
        narrative: str | None = None,
    ) -> dict:
        """Render a report. ``prefetch`` carries ecosystem results the orchestrator
        already computed (portfolio / risk / news / market) so nothing is fetched twice."""
        react = self._ensure_agno_react()
        if react is not None:
            try:
                ctx = self._build_report_agno_prompt(report_type, user, tickers, format)
                resp = await react.arun(ctx, stream=False)
                d = coerce_json_dict(resp)
                if d and _report_agno_payload_ok(d):
                    return d
            except Exception as e:
                logger.error("Report Agno react error: %s", e)
        return await self._run_legacy(report_type, user, tickers, format, prefetch, narrative)

    async def _run_legacy(
        self,
        report_type: str,
        user: dict,
        tickers: list[str] | None = None,
        format: str = "markdown",
        prefetch: dict | None = None,
        narrative: str | None = None,
    ) -> dict:
        rt = (report_type or "").strip().lower()
        pre = prefetch or {}
        if rt == "portfolio":
            return await self.generate_portfolio_report(user, format, prefetch=pre, narrative=narrative)
        if rt == "market":
            return await self.generate_market_report(tickers or [], format, prefetch=pre, narrative=narrative)
        if rt == "risk":
            return await self.generate_risk_report(user, format, prefetch=pre, narrative=narrative)
        if rt in {"comparison", "compare", "comparison_report"}:
            return await self.generate_comparison_report(tickers or [], format, prefetch=pre, narrative=narrative)
        return {
            "error": f"unknown report_type '{report_type}'",
            "supported": ["portfolio", "market", "risk", "comparison"],
        }

    @staticmethod
    def detect_report_type(intent: str, query: str, tickers: list[str] | None) -> str:
        text = f"{(intent or '').lower()} {(query or '').lower()}"
        if "compar" in text or " vs " in f" {text} " or " versus " in text:
            return "comparison" if (tickers and len(tickers) >= 2) else "market"
        if "risk" in text or "stress" in text or re.search(r"\bvar\b", text):
            return "risk"
        if tickers and ("market" in text or "stock" in text):
            return "market"
        return "portfolio"

    # ---------- portfolio ----------
    async def generate_portfolio_report(
        self, user: dict, format: str, prefetch: dict | None = None, narrative: str | None = None,
    ) -> dict:
        from src.agents.portfolio_health import PortfolioHealthAgent

        pre = prefetch or {}
        ph_agent = PortfolioHealthAgent(self._llm)
        portfolio = pre.get("portfolio")
        risk = pre.get("risk")
        news = pre.get("news")

        async def _none() -> None:
            return None

        tickers = [str(p.get("ticker") or "").upper() for p in user.get("positions") or [] if p.get("ticker")]
        portfolio_r, risk_r, news_r, priced = await asyncio.gather(
            ph_agent.run(user, sub_intent="full_health_check") if portfolio is None else _none(),
            RiskAnalysisAgent(self._llm).run(user, sub_intent="full_risk") if risk is None else _none(),
            FinancialNewsAgent(self._llm).run(tickers, ["portfolio"], user, sub_intent="ticker_news")
            if news is None and tickers else _none(),
            ph_agent._priced_positions(user),
        )
        portfolio = portfolio if portfolio is not None else portfolio_r
        risk = risk if risk is not None else risk_r
        news = news if news is not None else news_r
        ph = portfolio.model_dump() if hasattr(portfolio, "model_dump") else dict(portfolio or {})

        rows, _prices, _fx, _warn = priced
        total = sum(r["current_value"] for r in rows) or 1.0
        positions = [
            {
                "ticker": r["ticker"],
                "quantity": r.get("quantity"),
                "avg_cost": r.get("avg_cost"),
                "currency": r.get("currency") or "USD",
                "current_price": r.get("current_price_local"),
                "current_value": r["current_value"],
                "weight_pct": r["current_value"] / total * 100,
                "unrealised_pnl_pct": r.get("unrealised_pnl_pct"),
            }
            for r in rows
        ]
        perf = ph.get("performance") or {}
        bench = ph.get("benchmark_comparison") or {}
        extras = ph.get("extras") or {}
        prefs = user.get("preferences") or {}
        portfolio_data = {
            "base_currency": "USD",
            "current_value": perf.get("current_value_total") or total,
            "cost_basis": perf.get("cost_basis_total"),
            "total_return_pct": perf.get("total_return_pct"),
            "annualized_return_pct": perf.get("annualized_return_pct"),
            "benchmark": bench.get("benchmark") or prefs.get("preferred_benchmark") or "S&P 500",
            "benchmark_return_pct": bench.get("benchmark_return_pct"),
            "alpha_pct": bench.get("alpha_pct"),
            "concentration_risk": ph.get("concentration_risk") or {},
            "positions": positions,
            "sector_exposure": extras.get("sector_exposure") or {},
            "geographic_exposure": extras.get("geographic_exposure") or {},
            "dividend_analysis": extras.get("dividend_analysis") or {},
            "risk": risk if isinstance(risk, dict) and risk.get("var") else {},
            "news": (news or {}).get("articles") or [] if isinstance(news, dict) else [],
            "observations": ph.get("observations") or [],
            "narrative": narrative,
            "profile": {
                "name": user.get("name"),
                "age": user.get("age"),
                "risk_profile": user.get("risk_profile"),
                "country": user.get("country"),
                "preferred_benchmark": prefs.get("preferred_benchmark"),
            },
        }
        if not positions:
            portfolio_data["observations"] = [
                {"severity": "info", "text": ph.get("build_guidance") or "No positions on file yet."}
            ]
        return await asyncio.to_thread(
            self._report.generate_portfolio_report,
            user.get("name") or "Investor",
            portfolio_data,
            format,
        )

    # ---------- market ----------
    async def generate_market_report(
        self,
        tickers: list[str],
        format: str,
        prefetch: dict | None = None,
        narrative: str | None = None,
        report_type: str = "market",
    ) -> dict:
        clean = _dedupe_upper(tickers)
        if not clean:
            return {"format": format, "error": "no tickers supplied for market report"}
        pre = prefetch or {}
        market = pre.get("market")
        mdict = market.model_dump() if hasattr(market, "model_dump") else (market or {})
        news = pre.get("news") if isinstance(pre.get("news"), dict) else None

        snap_tasks = [asyncio.to_thread(self._yf.get_price_snapshot, t) for t in clean]
        fund_tasks = [asyncio.to_thread(self._yf.get_company_fundamentals, t) for t in clean]
        news_task = (
            FinancialNewsAgent(self._llm).run(clean, [], {}, sub_intent="ticker_news")
            if news is None else asyncio.sleep(0, result=news)
        )
        snapshots, fundamentals, news = await asyncio.gather(
            asyncio.gather(*snap_tasks, return_exceptions=True),
            asyncio.gather(*fund_tasks, return_exceptions=True),
            news_task,
        )
        snaps = [s for s in snapshots if isinstance(s, dict) and not s.get("error")]
        funds = [f for f in fundamentals if isinstance(f, dict) and not f.get("error")]
        if not narrative:
            obs = [o.get("text") for o in (mdict.get("observations") or []) if isinstance(o, dict)]
            narrative = " ".join(x for x in [mdict.get("comparison_note"), *obs[:2]] if x) or None
        return await asyncio.to_thread(
            self._report.generate_market_report,
            clean,
            snaps,
            (news or {}).get("articles") or [],
            format,
            None,
            report_type,
            funds,
            narrative,
        )

    # ---------- comparison ----------
    async def generate_comparison_report(
        self, tickers: list[str], format: str, prefetch: dict | None = None, narrative: str | None = None,
    ) -> dict:
        clean = _dedupe_upper(tickers)
        if len(clean) < 2:
            return {"format": format, "error": "comparison report needs at least 2 tickers", "supplied": clean}
        return await self.generate_market_report(
            clean, format, prefetch=prefetch, narrative=narrative, report_type="comparison",
        )

    # ---------- risk ----------
    async def generate_risk_report(
        self, user: dict, format: str, prefetch: dict | None = None, narrative: str | None = None,
    ) -> dict:
        pre = prefetch or {}
        risk_metrics = pre.get("risk")
        if not isinstance(risk_metrics, dict) or "var" not in risk_metrics:
            risk_metrics = await RiskAnalysisAgent(self._llm).run(user, sub_intent="full_risk")
        risk_metrics = dict(risk_metrics)
        risk_metrics["user_name"] = user.get("name")
        risk_metrics["narrative"] = narrative
        risk_metrics.setdefault("risk_profile", user.get("risk_profile"))
        recs = []
        beta = risk_metrics.get("portfolio_beta")
        if isinstance(beta, (int, float)) and beta > 1.2:
            recs.append(f"Portfolio beta is {beta:.2f}; adding lower-beta assets (bonds, staples) would damp drawdowns.")
        if risk_metrics.get("significant_correlations"):
            recs.append("Several holdings are highly correlated (>0.7) — they offer less diversification than their count suggests.")
        mdd = risk_metrics.get("max_drawdown_pct")
        if isinstance(mdd, (int, float)) and mdd < -20:
            recs.append(f"The 1-year max drawdown was {mdd:.1f}%; confirm you could hold through a similar fall.")
        recs.append("Re-run this analysis after any deposit or trade larger than 10% of portfolio value.")
        risk_metrics["recommendations"] = recs
        return await asyncio.to_thread(self._report.generate_risk_report, risk_metrics, format)

    # Convenience: news report builder reused by orchestration layers.
    async def collect_news(self, tickers: list[str], topics: list[str], user: dict) -> dict:
        return await FinancialNewsAgent(self._llm).run(tickers, topics, user)


def _dedupe_upper(tickers: list[str] | None) -> list[str]:
    out: list[str] = []
    for t in tickers or []:
        s = str(t or "").strip().upper()
        if s and s not in out:
            out.append(s)
    return out


async def run(
    report_type: str,
    user: dict,
    llm: LLMClient,
    tickers: list[str] | None = None,
    format: str = "markdown",
) -> dict:
    return await ReportGeneratorAgent(llm).run(report_type, user, tickers, format)
