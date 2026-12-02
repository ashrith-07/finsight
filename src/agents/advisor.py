"""Advisor agent — education, planning, calculators, product & support questions.

Replaces the old taxonomy stubs ("coming soon") for the classifier categories
that do not need live market data:

* ``financial_calculator`` / ``financial_planning`` — the fast LLM extracts the
  calculator + arguments as JSON (regex fallback when no LLM), the deterministic
  :class:`CalculatorMCPServer` computes the answer, and the synthesis step
  explains it. Numbers never come from the LLM.
* ``general_query`` / ``product_recommendation`` / ``customer_support`` /
  ``investment_strategy`` (without holdings) — no computation; the synthesis
  step answers from general financial knowledge with the investor profile.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.llm.base import LLMClient
from src.llm.mock_llm import MockLLMClient, SmartMockLLMClient
from src.logging_config import get_logger
from src.mcp.calculator_server import CalculatorMCPServer
from src.models import AgentResponse, Entity, ExecutionMetadata

logger = get_logger("agents.advisor")

CALC_AGENTS = frozenset({"financial_calculator", "financial_planning"})
ADVISOR_AGENTS = frozenset(
    {
        "financial_calculator",
        "financial_planning",
        "general_query",
        "product_recommendation",
        "customer_support",
        "investment_strategy",
        "predictive_analysis",
    }
)

ToolName = Literal[
    "compound_interest",
    "dca_projection",
    "loan_amortisation",
    "retirement_projection",
    "options_black_scholes",
    "none",
]


class CalcPlan(BaseModel):
    tool: ToolName = "none"
    args: dict[str, Any] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)


_PLANNER_PROMPT = """You map a personal-finance question to ONE calculator call. Reply with JSON only.

Tools and args (rates are PERCENT numbers, e.g. 7 for 7%):
- compound_interest: principal, annual_rate, years, compounds_per_year (default 12), monthly_contribution (default 0)
- dca_projection: monthly_amount, annual_return_pct, years, initial_investment (default 0)
- loan_amortisation: principal, annual_rate, years   (mortgages, car loans, EMIs)
- retirement_projection: current_age, retirement_age, current_savings, monthly_contribution, expected_annual_return, monthly_expenses_in_retirement
- options_black_scholes: stock_price, strike_price, time_to_expiry_days, volatility_pct, risk_free_rate (default 4.5), option_type ("call"|"put")
- none: the question is not a calculation.

Rules: only use numbers stated by the user or in INVESTOR PROFILE. For values the user did not give,
use a sensible default and list the arg name in "missing" (defaults: annual return 7, retirement age 65,
monthly expenses 4000). For options on a named ticker with no stock price given, put the strike as a
placeholder stock_price and list "stock_price" in missing (the live price is filled in for you). Convert "k"/"lakh"/"million" to plain numbers. Output: {"tool": ..., "args": {...}, "missing": [...]}"""

# Unit suffix needs a word boundary: the "m" in "500 monthly" is not "million".
_NUM = r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|lakhs|lakh|crore|cr|k|m)?\b"
# A money amount: not a percentage, a duration or an age.
_AMOUNT_RX = re.compile(
    r"(\$)?\s*(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|lakhs|lakh|crore|cr|k|m)?\b"
    r"(?!\s*(?:%|percent|pct|[- ]?(?:years?|yrs?|months?|mos?|days?|weeks?|y/?o)\b|-?year))"
)


def _amount(q: str) -> float | None:
    """Pick the money amount in a sentence: prefer $-prefixed / k-suffixed numbers,
    otherwise the largest plain number (so "30-year mortgage of 400000" → 400000)."""
    flagged: list[float] = []
    plain: list[float] = []
    for m in _AMOUNT_RX.finditer(q):
        try:
            v = float(m.group(2).replace(",", ""))
        except ValueError:
            continue
        unit = (m.group(3) or "").lower()
        v *= _MULT.get(unit, 1.0)
        prev = q[max(0, m.start() - 12):m.start()]
        if re.search(r"\b(?:age|aged|at)\s*$", prev) and not m.group(1):
            continue  # "retire at 60"
        (flagged if (m.group(1) or unit) else plain).append(v)
    if flagged:
        return flagged[0]
    return max(plain) if plain else None
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "lakh": 1e5, "lakhs": 1e5, "cr": 1e7, "crore": 1e7}


def _num(m: re.Match | None, group: int = 1) -> float | None:
    if not m:
        return None
    try:
        v = float(m.group(group).replace(",", ""))
    except (TypeError, ValueError):
        return None
    unit = (m.group(group + 1) or "").lower() if m.lastindex and m.lastindex > group else ""
    return v * _MULT.get(unit, 1.0)


def heuristic_plan(query: str, entities: Entity, user: dict) -> CalcPlan:
    """Deterministic planner used when the LLM is unavailable or returns garbage."""
    q = (query or "").lower()
    rate_m = re.search(r"([\d.]+)\s*%", q)
    if rate_m:
        rate: float | None = float(rate_m.group(1))  # typed percent: "0.5%" means 0.5%
    elif entities.rate is not None:
        rate = float(entities.rate)
        if rate < 1:  # classifier entities are decimals (0.07)
            rate *= 100
    else:
        rate = None
    yrs_m = re.search(r"(\d+)[\s-]*(?:years|year|yrs|yr)\b", q)
    years = int(yrs_m.group(1)) if yrs_m else entities.period_years
    amount = entities.amount or _amount(q)
    missing: list[str] = []

    if re.search(r"\b(call|put)\b", q) and re.search(r"\bstrike\b|black[\s-]?scholes", q):
        strike_m = re.search(r"strike(?:\s+(?:price\s+)?(?:of|at|=))?\s*\$?([\d,.]+)", q)
        days_m = re.search(r"(\d+)[\s-]*(day|week|month)s?\b", q)
        vol_m = re.search(r"([\d.]+)\s*%\s*(?:implied\s+)?(?:vol|volatility|iv)\b", q) or re.search(
            r"(?:vol|volatility|iv)\s*(?:of|at|=)?\s*([\d.]+)\s*%?", q)
        spot_m = re.search(r"(?:stock|spot|share|underlying)\s*(?:price)?\s*(?:of|at|=|is)?\s*\$([\d,.]+)", q)
        days = None
        if days_m:
            days = int(days_m.group(1)) * {"day": 1, "week": 7, "month": 30}[days_m.group(2)]
        strike = float(strike_m.group(1).replace(",", "").rstrip(".")) if strike_m else None
        spot = float(spot_m.group(1).replace(",", "").rstrip(".")) if spot_m else None
        vol = float(vol_m.group(1)) if vol_m else None
        return CalcPlan(
            tool="options_black_scholes",
            args={
                "stock_price": spot or strike or 100,
                "strike_price": strike or spot or 100,
                "time_to_expiry_days": days or 30,
                "volatility_pct": vol or 30,
                "risk_free_rate": 4.5,
                "option_type": "put" if re.search(r"\bput\b", q) else "call",
            },
            missing=[k for k, v in (("stock_price", spot), ("strike_price", strike),
                                    ("time_to_expiry_days", days), ("volatility_pct", vol)) if v is None],
        )
    if re.search(r"\b(mortgage|loan|emi|car loan|borrow)\b", q):
        if rate is None:
            missing.append("annual_rate")
        return CalcPlan(
            tool="loan_amortisation",
            args={"principal": amount or 300000, "annual_rate": rate or 6.5, "years": years or 30},
            missing=missing + ([] if amount else ["principal"]),
        )
    if re.search(r"\b(retire|retirement|fire)\b", q):
        age = user.get("age") or 35
        ra_m = re.search(r"retire (?:at|by) (\d{2})", q)
        savings = sum(
            float(p.get("quantity", 0) or 0) * float(p.get("avg_cost", 0) or 0) for p in user.get("positions") or []
        )
        monthly_m = re.search(_NUM + r"\s*(?:(?:a|per|/|each|every)\s*month|monthly)", q)
        return CalcPlan(
            tool="retirement_projection",
            args={
                "current_age": int(age),
                "retirement_age": int(ra_m.group(1)) if ra_m else 65,
                "current_savings": round(savings, 2),
                "monthly_contribution": _num(monthly_m) or 1000,
                "expected_annual_return": rate or 7,
                "monthly_expenses_in_retirement": 4000,
            },
            missing=["monthly_expenses_in_retirement"] + ([] if monthly_m else ["monthly_contribution"]),
        )
    monthly_m = re.search(_NUM + r"\s*(?:(?:a|per|/|each|every)\s*month|monthly)", q)
    if monthly_m or re.search(r"\b(sip|dca|dollar[- ]cost)\b", q):
        return CalcPlan(
            tool="dca_projection",
            args={"monthly_amount": _num(monthly_m) or amount or 500, "annual_return_pct": rate or 7, "years": years or 10},
            missing=([] if rate is not None else ["annual_return_pct"]) + ([] if years else ["years"]),
        )
    if amount or rate is not None or years:
        return CalcPlan(
            tool="compound_interest",
            args={"principal": amount or 10000, "annual_rate": rate or 7, "years": years or 10},
            missing=[k for k, v in (("principal", amount), ("annual_rate", rate), ("years", years)) if v is None],
        )
    return CalcPlan(tool="none")


def _trim_result(tool: str, res: dict) -> tuple[dict, list[dict]]:
    """Split a calculator payload into a compact summary + a chart series."""
    series: list[dict] = []
    if tool == "compound_interest":
        series = [{"x": r.get("year"), "y": r.get("value") or r.get("end_value") or r.get("balance")} for r in res.get("year_by_year") or []]
    elif tool == "dca_projection":
        rows = res.get("monthly_breakdown") or []
        series = [{"x": r.get("month"), "y": r.get("value") or r.get("portfolio_value")} for r in rows if (r.get("month") or 0) % 12 == 0]
    elif tool == "loan_amortisation":
        series = [{"x": r.get("month"), "y": r.get("balance") or r.get("remaining_balance")} for r in res.get("first_year_breakdown") or []]
    summary = {k: v for k, v in res.items() if not isinstance(v, list | dict)}
    return summary, [s for s in series if s.get("y") is not None]


_DECIMAL_RATE_ARGS = {
    "compound_interest": ("annual_rate",),
    "loan_amortisation": ("annual_rate",),
    "retirement_projection": ("expected_annual_return",),
    "options_black_scholes": ("risk_free_rate",),
}


class AdvisorAgent:
    """Handles the non-market-data intents; never raises."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._calc = CalculatorMCPServer()

    async def _plan(self, query: str, entities: Entity, user: dict) -> CalcPlan:
        if isinstance(self._llm, MockLLMClient | SmartMockLLMClient):
            return heuristic_plan(query, entities, user)
        profile = {
            "age": user.get("age"),
            "risk_profile": user.get("risk_profile"),
            "portfolio_cost_basis_usd": round(
                sum(float(p.get("quantity", 0) or 0) * float(p.get("avg_cost", 0) or 0) for p in user.get("positions") or []), 2
            ),
        }
        try:
            plan = await self._llm.complete(
                [
                    {"role": "system", "content": _PLANNER_PROMPT},
                    {"role": "user", "content": f"INVESTOR PROFILE: {profile}\nQUESTION: {query}"},
                ],
                response_model=CalcPlan,
                temperature=0.0,
                max_tokens=700,
            )
            if isinstance(plan, CalcPlan):
                return plan
        except Exception as e:
            logger.warning("advisor_plan_llm_failed", extra={"error": str(e)[:200]})
        return heuristic_plan(query, entities, user)

    @staticmethod
    async def _fill_spot(plan: CalcPlan, entities: Entity) -> None:
        """Price the option off the live underlying when a ticker is named and the
        user didn't give a spot price (the planner otherwise has to guess)."""
        tickers = [t for t in (entities.tickers or []) if t]
        if not tickers or "stock_price" not in (plan.missing or []):
            return
        from src.mcp import yfinance_mcp

        try:
            px = await asyncio.wait_for(asyncio.to_thread(yfinance_mcp.last_close, tickers[0]), timeout=8.0)
        except Exception:
            px = None
        if px:
            plan.args["stock_price"] = round(float(px), 2)
            plan.args["underlying"] = tickers[0]
            plan.missing = [m for m in plan.missing if m != "stock_price"]

    def _execute(self, plan: CalcPlan) -> dict:
        fn = getattr(self._calc, plan.tool, None)
        if fn is None:
            return {"error": f"Unknown calculator {plan.tool}"}
        import inspect

        allowed = set(inspect.signature(fn).parameters)
        args = {k: v for k, v in (plan.args or {}).items() if k in allowed}
        # The planner speaks percent; decimal-rate params get an unambiguous decimal.
        for k in _DECIMAL_RATE_ARGS.get(plan.tool, ()):
            if k in args:
                try:
                    args[k] = float(args[k]) / 100.0
                except (TypeError, ValueError):
                    args.pop(k)
        try:
            return fn(**args)
        except TypeError as e:
            return {"error": f"Missing inputs for {plan.tool}: {e}"}

    async def run(self, agent: str, intent: str, entities: Entity, user: dict, query: str) -> AgentResponse:
        start = time.perf_counter()
        result: dict[str, Any] = {"mode": "advice", "topic": agent}
        message = ""
        try:
            if agent in CALC_AGENTS:
                plan = await self._plan(query, entities, user)
                if plan.tool == "options_black_scholes":
                    await self._fill_spot(plan, entities)
                if plan.tool != "none":
                    raw = self._execute(plan)
                    summary, series = _trim_result(plan.tool, raw)
                    result = {
                        "mode": "calculator",
                        "topic": agent,
                        "calculation": {
                            "tool": plan.tool,
                            "inputs": {k: v for k, v in plan.args.items()},
                            "assumed": plan.missing,
                            "result": summary,
                            "series": series,
                        },
                    }
                    message = f"Ran {plan.tool.replace('_', ' ')}."
                    if raw.get("error"):
                        message = f"I couldn't run that calculation: {raw['error']}"
        except Exception:
            logger.exception("advisor_run_failed")
        ms = int(round((time.perf_counter() - start) * 1000))
        return AgentResponse(
            agent=agent,
            implemented=True,
            intent=intent,
            entities=entities,
            result=result,
            message=message,
            execution_metadata=ExecutionMetadata(
                agents_ran=["advisor"], timings={"advisor": ms}, wall_time_ms=ms, sequential_time_ms=ms
            ),
        )
