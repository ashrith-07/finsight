"""Grounded analyst synthesis — turns structured agent output into a streamed narrative.

The specialist agents compute every number deterministically (yfinance + numpy).
This module condenses that output into a small JSON *digest* and asks the strong
model to explain it in plain language — streaming tokens straight to the UI.

Guarantees:
* The LLM only sees (and is told to only use) numbers from the digest.
* If the provider is unavailable / rate-limited, :func:`fallback_narrative`
  produces a deterministic Markdown summary from the same digest, so the user
  always gets an answer.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from src.llm.base import LLMClient
from src.llm.mock_llm import MockLLMClient, SmartMockLLMClient
from src.logging_config import get_logger
from src.models import AgentResponse

logger = get_logger("synthesis")

_MAX_DIGEST_CHARS = 6500


def _r(v: Any, dp: int = 2) -> Any:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, dp) if f == f else None


def _dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _obs(items: Any, n: int = 4) -> list[str]:
    out: list[str] = []
    for o in items or []:
        o = _dump(o)
        text = o.get("text") if isinstance(o, dict) else str(o)
        if text and text not in out:
            out.append(str(text)[:260])
        if len(out) >= n:
            break
    return out


def _news(news: Any, n: int = 6) -> dict[str, Any]:
    news = _dump(news) or {}
    if not isinstance(news, dict):
        return {}
    arts = []
    for a in (news.get("articles") or [])[:n]:
        if isinstance(a, dict) and a.get("title"):
            arts.append({
                "title": str(a["title"])[:160],
                "source": a.get("source"),
                "date": str(a.get("published_date") or "")[:10],
                "sentiment": a.get("sentiment"),
            })
    out: dict[str, Any] = {"headlines": arts}
    if news.get("sentiment_counts"):
        out["sentiment_counts"] = news["sentiment_counts"]
    if news.get("overall_sentiment"):
        out["overall_sentiment"] = news["overall_sentiment"]
    return out


def _portfolio(ph: Any) -> dict[str, Any]:
    ph = _dump(ph) or {}
    if not isinstance(ph, dict) or not ph:
        return {}
    perf = ph.get("performance") or {}
    bench = ph.get("benchmark_comparison") or {}
    conc = ph.get("concentration_risk") or {}
    extras = ph.get("extras") or {}
    d: dict[str, Any] = {
        "analysis_type": ph.get("sub_intent") or "full_health_check",
        "observations": _obs(ph.get("observations"), 5),
    }
    if perf.get("current_value_total"):
        d["value_usd"] = _r(perf.get("current_value_total"), 0)
        # Focused modes (concentration / rebalance / tax-loss) don't compute returns
        # and carry 0 placeholders — never present those as real figures.
        if perf.get("cost_basis_total"):
            d["cost_basis_usd"] = _r(perf.get("cost_basis_total"), 0)
            d["total_return_since_purchase_pct"] = _r(perf.get("total_return_pct"))
            d["annualised_return_pct"] = _r(perf.get("annualized_return_pct"))
    if bench.get("benchmark_return_pct") and d["analysis_type"] in ("full_health_check", "benchmark_comparison"):
        d["benchmark"] = {
            "name": bench.get("benchmark"),
            "benchmark_total_return_same_period_pct": _r(bench.get("benchmark_return_pct")),
            "alpha_vs_benchmark_total_pct_points": _r(bench.get("alpha_pct")),
        }
    if conc.get("top_position_pct"):
        d["concentration"] = {
            "flag": conc.get("flag"),
            "top_position_pct": _r(conc.get("top_position_pct")),
            "top_3_pct": _r(conc.get("top_3_positions_pct")),
        }
    sec = (extras.get("sector_exposure") or {}).get("by_sector")
    if sec:
        d["sectors_pct"] = dict(list(sec.items())[:5])
    div = extras.get("dividend_analysis") or {}
    if div.get("annual_dividend_income"):
        d["dividends"] = {
            "annual_income_usd": _r(div.get("annual_dividend_income"), 0),
            "yield_pct": _r(div.get("portfolio_yield_pct")),
        }
    # Keys emitted by the focused portfolio modes (see agents/portfolio_health.py).
    for k in (
        "per_ticker_trades", "rebalance_trades", "drift", "target_allocation", "current_allocation",
        "total_trade_value_usd", "harvest_candidates", "total_unrealised_loss_usd", "estimated_tax_saving_usd",
        "tax_rate_assumed", "best_position", "worst_position", "unrealised_gains_usd", "unrealised_losses_usd",
        "ranked_positions", "comparisons", "top_sector",
    ):
        v = extras.get(k)
        if v not in (None, [], {}, ""):
            d[k] = v[:6] if isinstance(v, list) else v
    if not sec and extras.get("sector_breakdown"):
        sb = extras["sector_breakdown"]
        d["sectors_pct"] = dict(list(sb.items())[:5]) if isinstance(sb, dict) else sb[:5]
    if ph.get("build_guidance"):
        d["build_guidance"] = ph["build_guidance"]
    return d


def _risk(risk: Any) -> dict[str, Any]:
    risk = _dump(risk) or {}
    if not isinstance(risk, dict) or not risk:
        return {}
    d: dict[str, Any] = {"analysis_type": risk.get("sub_intent") or "full_risk"}
    if "portfolio_value" in risk and not float(risk.get("portfolio_value") or 0) > 0:
        # Empty portfolio: the risk payload is all zeros — don't quote "$0 VaR".
        d["note"] = "No priced positions, so portfolio risk metrics are not available."
        return d
    for k in ("portfolio_value", "max_drawdown_pct", "sharpe_ratio_annualised", "portfolio_beta",
              "annualised_volatility_pct", "focus_ticker", "position_weight_pct"):
        if risk.get(k) is not None:
            d[k] = _r(risk[k])
    if risk.get("var"):
        v = risk["var"]
        d["var_1d"] = {
            "95_usd": _r(v.get("one_day_95"), 0), "99_usd": _r(v.get("one_day_99"), 0),
            "95_pct": _r(v.get("one_day_95_pct")),
        }
    if risk.get("custom_scenario"):
        d["requested_scenario"] = risk["custom_scenario"]
    st = risk.get("stress_tests") or []
    if st:
        d["stress_model"] = "historical market shocks scaled by Blume-adjusted beta (linear estimate)"
        d["stress_tests"] = [
            {"scenario": s.get("scenario"), "market_move_pct": s.get("market_decline_pct"),
             "est_portfolio_move_pct": s.get("portfolio_loss_pct"), "est_pnl_usd": _r(s.get("portfolio_loss_usd"), 0)}
            for s in st[:6]
        ]
    corr = risk.get("significant_correlations") or {}
    if corr:
        d["high_correlations"] = dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:4])
    if risk.get("volatility_table"):
        d["volatility_table"] = risk["volatility_table"][:6]
    if risk.get("what_if_drops"):
        d["what_if_drops"] = risk["what_if_drops"]
    d["observations"] = _obs(risk.get("observations"), 3)
    return d


def _market(mr: Any) -> dict[str, Any]:
    mr = _dump(mr) or {}
    if not isinstance(mr, dict) or not mr:
        return {}
    snaps = []
    for s in mr.get("snapshots") or []:
        snaps.append({
            "ticker": s.get("ticker"), "price": _r(s.get("current_price")), "ccy": s.get("currency"),
            "day_pct": _r(s.get("day_change_pct")), "52w_high": _r(s.get("fifty_two_week_high")),
            "52w_low": _r(s.get("fifty_two_week_low")),
            "from_52w_high_pct": _r(s.get("distance_from_52w_high_pct")),
            "market_cap": s.get("market_cap"),
        })
    d: dict[str, Any] = {"analysis_type": mr.get("sub_intent"), "quotes": snaps}
    infos = [
        {"name": c.get("name"), "sector": c.get("sector"), "industry": c.get("industry")}
        for c in (mr.get("company_info") or []) if isinstance(c, dict)
    ]
    if infos:
        d["companies"] = infos
    if mr.get("comparison_note"):
        d["comparison_note"] = mr["comparison_note"]
    if mr.get("extras"):
        blob = json.dumps(mr["extras"], default=str)
        d["details"] = json.loads(blob[:1800]) if len(blob) <= 1800 else blob[:1800]
    d["observations"] = _obs(mr.get("observations"), 3)
    return d


def build_digest(response: AgentResponse, user: dict, query: str) -> dict[str, Any]:
    """Compact, LLM-friendly view of an :class:`AgentResponse` (≈1–1.5k tokens)."""
    result = _dump(response.result)
    digest: dict[str, Any] = {
        "agent": response.agent,
        "user_question": query,
        "investor": {
            "name": (user.get("name") or "").split(" ")[0] or None,
            "age": user.get("age"),
            "risk_profile": user.get("risk_profile"),
            "holdings": [p.get("ticker") for p in (user.get("positions") or [])][:15],
        },
    }
    if isinstance(result, dict):
        if "portfolio_health" in result:
            digest["portfolio"] = _portfolio(result.get("portfolio_health"))
        elif response.agent == "portfolio_health" and "performance" in result:
            digest["portfolio"] = _portfolio(result)
        if "risk_analysis" in result:
            digest["risk"] = _risk(result.get("risk_analysis"))
        if "market_research" in result:
            digest["market"] = _market(result.get("market_research"))
        if "market_news" in result:
            digest["news"] = _news(result.get("market_news"))
        if "report" in result:
            rep = result.get("report") or {}
            digest["report"] = {
                "type": result.get("report_type"), "filename": rep.get("filename"),
                "format": rep.get("format"), "error": rep.get("error"),
            }
            pre = result.get("prefetch") or {}
            if pre.get("portfolio"):
                digest["portfolio"] = _portfolio(pre.get("portfolio"))
            if pre.get("risk"):
                digest["risk"] = _risk(pre.get("risk"))
            if pre.get("market"):
                digest["market"] = _market(pre.get("market"))
        if "calculation" in result:
            digest["calculation"] = {k: v for k, v in result["calculation"].items() if k != "series"}
    blob = json.dumps(digest, default=str)
    if len(blob) > _MAX_DIGEST_CHARS:
        for k in ("news", "market", "risk"):
            if k in digest and len(json.dumps(digest, default=str)) > _MAX_DIGEST_CHARS:
                sub = digest[k]
                if isinstance(sub, dict):
                    for kk in ("details", "headlines", "stress_tests", "volatility_table"):
                        sub.pop(kk, None)
    return digest


_STYLE = {
    "portfolio_health": "Lead with the overall verdict on the portfolio, then performance vs benchmark, concentration and the single most important risk.",
    "risk_assessment": "Lead with the answer to the risk question (e.g. the requested scenario loss), then VaR, beta, drawdown and the worst stress scenario.",
    "market_research": "Lead with the price action, then the 1–2 most decision-relevant facts (52-week position, valuation, comparison).",
    "financial_news": "Summarise what is moving markets / the names asked about, grouped by theme, citing publishers.",
    "report_generator": "Confirm the report was generated and summarise its 3–4 key findings.",
    "investment_strategy": "Give balanced considerations for the decision (concentration, risk profile, valuation) — never a direct buy/sell instruction.",
    "predictive_analysis": "Explain that prices can't be predicted reliably, then give the current context and the factors to watch.",
}

SYSTEM_PROMPT = """You are Finsight, a senior financial analyst writing for a retail investor inside a wealth app.

Rules:
- Use ONLY the facts and numbers in DATA. Never invent prices, returns, dates or news. If something is missing, say it is unavailable.
- Answer the user's actual question first, in one bold headline sentence.
- Then 3–5 concise bullet points with specific numbers (format money like $12,345 and percents like +4.2%).
- Finish with a short "**What to consider:**" line tailored to the investor's risk profile.
- Plain English; explain any jargon in a few words. Markdown only (bold, bullets). Never nest bold markers. No tables, no headings.
- Never guarantee outcomes or give personalised buy/sell orders; frame as considerations.
- Do NOT add a legal disclaimer (the app shows one). Max ~170 words."""


ADVISOR_PROMPT = """You are Finsight, a friendly, precise financial educator and planning assistant inside a wealth app.

Rules:
- If DATA contains a "calculation", explain its result: lead with the key number in one bold sentence, then 3–4 bullets
  covering the inputs used, what drives the result, and any assumed inputs (listed in "assumed") the user should confirm.
  Use ONLY the calculation's numbers — never recompute or invent figures.
- Otherwise answer from general financial knowledge: clear, accurate, balanced.
  Do NOT state live prices, returns or news (you have no market data for this answer).
  NEVER compute projections or dollar outcomes yourself — instead invite the user to ask Finsight's calculator,
  e.g. *"How much will $300 a month grow to in 30 years at 7%?"*.
- Tailor to the investor's age and risk profile when relevant. Never promise returns or give personalised buy/sell orders.
- For questions about the Finsight app: it offers portfolio health checks, risk analysis (VaR, stress tests, beta),
  market research and quotes, financial news, calculators and downloadable PDF/Markdown reports.
- Markdown only (bold, bullets, short paragraphs). Never nest bold markers. Max ~200 words.
- Do NOT add a legal disclaimer (the app shows one)."""

_ADVISOR_AGENTS = {
    "financial_calculator", "financial_planning", "general_query", "product_recommendation",
    "customer_support", "investment_strategy", "predictive_analysis",
}


def _messages(digest: dict[str, Any], history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    style = _STYLE.get(str(digest.get("agent")), "")
    advisory = digest.get("agent") in _ADVISOR_AGENTS and not any(k in digest for k in ("portfolio", "risk", "market", "news"))
    base = ADVISOR_PROMPT if advisory else SYSTEM_PROMPT + ("\n\nFocus: " + style if style else "")
    msgs: list[dict[str, str]] = [{"role": "system", "content": base}]
    for h in (history or [])[-4:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:600]})
    msgs.append({
        "role": "user",
        "content": f"QUESTION: {digest.get('user_question')}\n\nDATA:\n{json.dumps(digest, default=str, separators=(',', ':'))}",
    })
    return msgs


async def stream_narrative(
    llm: LLMClient,
    digest: dict[str, Any],
    history: list[dict[str, str]] | None = None,
) -> AsyncIterator[str]:
    """Yield narrative chunks; falls back to :func:`fallback_narrative` on any failure."""
    if isinstance(llm, (MockLLMClient, SmartMockLLMClient)):
        yield fallback_narrative(digest)
        return
    emitted = False
    try:
        async for chunk in llm.stream(_messages(digest, history), temperature=0.3, max_tokens=900):
            emitted = True
            yield chunk
    except Exception as e:
        logger.warning("synthesis_stream_failed", extra={"error": str(e)[:240]})
        if not emitted:
            yield fallback_narrative(digest)
        return
    if not emitted:
        yield fallback_narrative(digest)


async def complete_narrative(llm: LLMClient, digest: dict[str, Any]) -> str:
    """Non-streaming variant (used for report executive summaries)."""
    if isinstance(llm, (MockLLMClient, SmartMockLLMClient)):
        return fallback_narrative(digest)
    out = await llm.complete(_messages(digest, None), temperature=0.3, max_tokens=900)
    return str(out or "").strip() or fallback_narrative(digest)


def _money(v: Any) -> str:
    try:
        return f"${float(v):,.0f}"
    except (TypeError, ValueError):
        return "n/a"


def _pct(v: Any) -> str:
    try:
        return f"{float(v):+.2f}%"
    except (TypeError, ValueError):
        return "n/a"


def _calc_lines(tool: str, r: dict[str, Any], assumed: list[str]) -> list[str]:
    """Plain-English summary of a calculator result (offline / fallback path)."""
    out: list[str] = []
    if tool == "dca_projection":
        out = [
            f"**Investing {_money(r.get('monthly_amount'))} a month for {r.get('years')} years at "
            f"{r.get('annual_return_pct')}% a year could grow to about {_money(r.get('final_value'))}.**",
            f"- You'd contribute {_money(r.get('total_invested'))}; growth adds {_money(r.get('total_gain'))} "
            f"({_pct(r.get('gain_pct'))} on what you put in).",
        ]
    elif tool == "compound_interest":
        out = [
            f"**{_money(r.get('principal'))} growing for {r.get('years')} years at "
            f"{float(r.get('annual_rate') or 0) * 100:.2f}% a year reaches about {_money(r.get('final_value'))}.**",
            f"- Total contributed {_money(r.get('total_contributed'))}; interest earned {_money(r.get('total_interest_earned'))}.",
        ]
    elif tool == "loan_amortisation":
        out = [
            f"**The monthly payment would be about ${float(r.get('monthly_payment') or 0):,.2f}.**",
            f"- Over {r.get('years')} years you'd pay {_money(r.get('total_paid'))} in total, "
            f"of which {_money(r.get('total_interest'))} is interest (paid off {r.get('payoff_date')}).",
        ]
    elif tool == "retirement_projection":
        gap = float(r.get("shortfall_or_surplus") or 0)
        out = [
            f"**At {r.get('retirement_age')} you're projected to have about "
            f"{_money(r.get('projected_savings_at_retirement'))} saved.**",
            f"- The 4% rule suggests {_money(r.get('target_capital_4pct_rule'))} to fund your planned spending; "
            f"that's a monthly {'surplus' if gap >= 0 else 'shortfall'} of {_money(abs(gap))}.",
            f"- To close the gap you'd need to invest about "
            f"{_money(r.get('recommended_monthly_contribution_to_hit_goal'))} a month.",
        ]
    elif tool == "options_black_scholes":
        out = [
            f"**The Black-Scholes value of this {r.get('option_type')} is about ${float(r.get('option_price') or 0):,.2f} per share.**",
            f"- Inputs: underlying ${float(r.get('stock_price') or 0):,.2f}, strike ${float(r.get('strike_price') or 0):,.2f}, "
            f"{r.get('time_to_expiry_days')} days to expiry, {r.get('volatility_pct')}% volatility.",
            f"- Delta {r.get('delta')}, theta {r.get('theta_per_day')} per day, vega {r.get('vega_per_1pct')} per 1% volatility.",
        ]
    if out and assumed:
        out.append(f"- Assumed: {', '.join(a.replace('_', ' ') for a in assumed)} — tell me your figures to refine this.")
    return out


def fallback_narrative(digest: dict[str, Any]) -> str:
    """Deterministic Markdown summary built from the digest (no LLM)."""
    agent = digest.get("agent")
    lines: list[str] = []
    p, r, m, n = digest.get("portfolio") or {}, digest.get("risk") or {}, digest.get("market") or {}, digest.get("news") or {}

    if agent == "report_generator" and digest.get("report"):
        rep = digest["report"]
        if rep.get("error"):
            lines.append(f"**The report could not be generated:** {rep['error']}")
        else:
            lines.append(f"**Your {rep.get('type') or ''} report is ready** — `{rep.get('filename')}`.")

    if p.get("build_guidance"):
        lines.append(f"**{p['build_guidance']}**")
    elif p.get("value_usd"):
        head = (
            f"**Your portfolio is worth {_money(p['value_usd'])}, a {_pct(p.get('total_return_since_purchase_pct'))} return on cost.**"
            if p.get("total_return_since_purchase_pct") is not None
            else f"**Your portfolio is worth {_money(p['value_usd'])}.**"
        )
        if not lines:
            lines.append(head)
        else:
            lines.append("- " + head.strip("*"))
        b = p.get("benchmark") or {}
        if b:
            lines.append(
                f"- Versus {b.get('name')}: {_pct(b.get('benchmark_total_return_same_period_pct'))} over the same period "
                f"({_pct(b.get('alpha_vs_benchmark_total_pct_points'))} difference)."
            )
        if p.get("estimated_tax_saving_usd") is not None:
            cands = p.get("harvest_candidates") or []
            lines.append(
                f"- {len(cands)} position(s) at a loss totalling {_money(abs(float(p.get('total_unrealised_loss_usd') or 0)))}; "
                f"harvesting could save roughly {_money(p['estimated_tax_saving_usd'])} in tax "
                f"(at an assumed {float(p.get('tax_rate_assumed') or 0) * 100:.0f}% rate)."
            )
        trades = p.get("per_ticker_trades") or []
        if trades:
            lines.append("- Suggested trades: " + "; ".join(
                f"{t.get('action', '').lower()} {_money(abs(float(t.get('dollar_amount') or 0)))} of {t.get('ticker')}"
                for t in trades[:4] if isinstance(t, dict)) + ".")
        for key, label in (("best_position", "Best performer"), ("worst_position", "Weakest performer")):
            bp = p.get(key)
            if isinstance(bp, dict) and bp.get("ticker"):
                lines.append(f"- {label}: {bp['ticker']} ({_pct(bp.get('pnl_pct'))}, {_money(bp.get('pnl_usd'))}).")
        dv = p.get("dividends") or {}
        if dv.get("annual_income_usd"):
            lines.append(
                f"- Dividends: about {_money(dv['annual_income_usd'])} a year "
                f"(≈{_money(float(dv['annual_income_usd']) / 12)} a month, {dv.get('yield_pct')}% yield)."
            )
        c = p.get("concentration") or {}
        if c:
            lines.append(f"- Concentration is **{c.get('flag')}** — largest holding {c.get('top_position_pct')}% of the portfolio.")
        for o in (p.get("observations") or [])[:2]:
            lines.append(f"- {o}")

    if r.get("requested_scenario"):
        s = r["requested_scenario"]
        lines.insert(0, (
            f"**If the market falls {abs(float(s.get('market_decline_pct', 0))):.0f}%, your portfolio would be expected to "
            f"move about {_pct(s.get('portfolio_loss_pct'))} ({_money(abs(float(s.get('portfolio_loss_usd') or 0)))}).**"
        ))
    if r.get("var_1d"):
        if not lines:
            lines.append(f"**Your portfolio's 1-day 95% Value-at-Risk is {_money(r['var_1d'].get('95_usd'))}.**")
        else:
            lines.append(f"- 1-day VaR: {_money(r['var_1d'].get('95_usd'))} (95%) / {_money(r['var_1d'].get('99_usd'))} (99%).")
        if r.get("portfolio_beta") is not None:
            lines.append(f"- Beta vs the S&P 500: {r['portfolio_beta']}; Sharpe ratio {r.get('sharpe_ratio_annualised')}; 1-year max drawdown {_pct(r.get('max_drawdown_pct'))}.")
    elif r.get("observations") and not p:
        lines += [f"- {o}" for o in r["observations"][:3]]

    if m.get("quotes"):
        q = m["quotes"]
        quotes = "; ".join(
            f"{x['ticker']} {x.get('ccy') or ''} {x.get('price')} ({_pct(x.get('day_pct'))})".replace("  ", " ")
            for x in q[:4] if x.get("price") is not None
        )
        if quotes:
            lines.append(f"**{quotes}.**" if not lines else f"- Quotes: {quotes}.")
        if m.get("comparison_note"):
            lines.append(f"- {m['comparison_note']}")
        for o in (m.get("observations") or [])[:2]:
            lines.append(f"- {o}")

    calc = digest.get("calculation") or {}
    if calc.get("result") and not calc["result"].get("error"):
        lines[:0] = _calc_lines(calc.get("tool") or "", calc["result"], calc.get("assumed") or [])
    elif calc.get("result", {}).get("error"):
        lines.insert(0, f"**I couldn't run that calculation:** {calc['result']['error']}")

    heads = n.get("headlines") or []
    if heads:
        if not lines:
            lines.append(f"**Here are the latest {len(heads)} headlines.**")
        for h in heads[:4]:
            meta = " · ".join(x for x in (h.get("source"), h.get("date")) if x)
            lines.append(f"- {h['title']}" + (f" _({meta})_" if meta else ""))

    if not lines and digest.get("agent") in _ADVISOR_AGENTS:
        lines.append(
            "I can help with portfolio health checks, risk analysis, market research, news, financial calculators "
            "and reports. The AI explanation service is temporarily unavailable (it may be rate-limited) — please try again in a minute, "
            "or ask a specific question such as *\"How is my portfolio doing?\"*."
        )
    if not lines:
        lines.append("I couldn't retrieve enough live data to answer that just now — please try again in a moment.")
    return "\n".join(lines)
