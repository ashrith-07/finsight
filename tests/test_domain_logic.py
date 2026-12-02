"""Deterministic domain logic: calculators, risk scenarios, advisor planning,
synthesis fallback, report rendering, routing helpers. No network, no LLM."""

from __future__ import annotations

import pytest

from src.agents.advisor import AdvisorAgent, CalcPlan, heuristic_plan
from src.agents.risk_analysis import RiskAnalysisAgent, _extract_custom_shock
from src.classifier import _fallback_extract_tickers
from src.llm.mock_llm import SmartMockLLMClient
from src.mcp.calculator_server import CalculatorMCPServer, _rate_decimal, _rate_percent
from src.models import AgentResponse, Entity
from src import synthesis

calc = CalculatorMCPServer()


# ── calculator ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("raw,expected", [(7, 0.07), (0.07, 0.07), (1, 0.01), (6.5, 0.065), (0, 0.0)])
def test_rate_decimal_accepts_percent_or_decimal(raw, expected):
    assert _rate_decimal(raw) == pytest.approx(expected)


def test_rate_percent():
    assert _rate_percent(0.08) == pytest.approx(8.0)
    assert _rate_percent(8) == pytest.approx(8.0)


def test_compound_interest_percent_and_decimal_agree():
    a = calc.compound_interest(10_000, 7, 10)
    b = calc.compound_interest(10_000, 0.07, 10)
    assert a["final_value"] == b["final_value"] > 19_000


def test_retirement_rejects_bad_ages():
    r = calc.retirement_projection(60, 55, 10_000, 500, 7, 3_000)
    assert "error" in r


def test_loan_payment_known_value():
    r = calc.loan_amortisation(300_000, 6.5, 30)
    assert r["monthly_payment"] == pytest.approx(1896.2, abs=0.5)


def test_black_scholes_at_expiry_is_intrinsic():
    r = calc.options_black_scholes(110, 100, 0, 25, option_type="call")
    assert r["option_price"] == pytest.approx(10.0, abs=1e-6)
    assert "error" in calc.options_black_scholes(110, 100, 30, 25, option_type="straddle")


def test_rebalance_requires_targets_summing_to_100():
    rows = [{"ticker": "AAA", "current_value": 600, "price": 10}, {"ticker": "BBB", "current_value": 400, "price": 10}]
    assert "error" in calc.portfolio_rebalance_trades(rows, {"AAA": 30, "BBB": 30}, 1000)
    ok = calc.portfolio_rebalance_trades(rows, {"aaa": 50, "bbb": 50}, 1000)
    assert "error" not in ok


# ── risk ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text,shock", [
    ("What happens if the market drops 20%?", -0.20),
    ("what if stocks fall by 35 percent", -0.35),
    ("a 10% crash", -0.10),
    ("How risky is my portfolio?", None),
])
def test_custom_shock_parser(text, shock):
    got = _extract_custom_shock(text)
    assert (got is None and shock is None) or got == pytest.approx(shock)


def test_stress_tests_use_adjusted_beta_and_custom_first():
    agent = RiskAnalysisAgent(SmartMockLLMClient())
    rows = agent._run_stress_tests(100_000, {}, beta=1.6, custom_shock=-0.2)
    assert rows[0]["is_custom"] and rows[0]["market_decline_pct"] == -20.0
    b_adj = 0.67 * 1.6 + 0.33
    assert rows[0]["beta_used"] == pytest.approx(b_adj, abs=0.01)
    assert rows[0]["portfolio_loss_pct"] == pytest.approx(-20 * b_adj, abs=0.05)
    assert all(r["portfolio_loss_pct"] >= -100 for r in rows)


# ── advisor ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("q,tool", [
    ("If I invest 500 a month at 8% for 20 years how much will I have", "dca_projection"),
    ("mortgage of 400k at 6.2% for 30 years monthly payment", "loan_amortisation"),
    ("can I retire at 55 if I save 2000 per month", "retirement_projection"),
    ("what will 10k grow to in 15 years at 7%", "compound_interest"),
    ("what is an index fund", "none"),
])
def test_heuristic_planner(q, tool):
    assert heuristic_plan(q, Entity(), {"age": 32, "positions": []}).tool == tool


def test_heuristic_planner_parses_amounts():
    p = heuristic_plan("mortgage of 400k at 6.2% for 30 years", Entity(), {})
    assert p.args == {"principal": 400_000.0, "annual_rate": 6.2, "years": 30}


async def test_advisor_runs_calculator_with_mock():
    agent = AdvisorAgent(SmartMockLLMClient())
    r = await agent.run("financial_calculator", "calc", Entity(), {"age": 30},
                        "If I invest $500 a month at 7% for 25 years how much will I have?")
    calc_out = r.result["calculation"]
    assert calc_out["tool"] == "dca_projection"
    assert calc_out["result"]["final_value"] == pytest.approx(405_036, rel=0.01)
    assert len(calc_out["series"]) >= 20


def test_advisor_converts_percent_rates_for_decimal_params():
    agent = AdvisorAgent(SmartMockLLMClient())
    out = agent._execute(CalcPlan(tool="loan_amortisation", args={"principal": 300_000, "annual_rate": 1, "years": 30}))
    assert out["annual_rate"] == pytest.approx(0.01)  # "1%" must not become 100%


async def test_advisor_education_has_no_calculation():
    r = await AdvisorAgent(SmartMockLLMClient()).run("general_query", "learn", Entity(), {}, "What is an ETF?")
    assert r.implemented and r.result["mode"] == "advice" and "calculation" not in r.result


# ── synthesis ───────────────────────────────────────────────────────────────
def _portfolio_response() -> AgentResponse:
    ph = {
        "performance": {"current_value_total": 120_000, "cost_basis_total": 100_000, "total_return_pct": 20.0, "annualized_return_pct": 8.0},
        "benchmark_comparison": {"benchmark": "S&P 500", "portfolio_return_pct": 20.0, "benchmark_return_pct": 25.0, "alpha_pct": -5.0},
        "concentration_risk": {"top_position_pct": 45.0, "top_3_positions_pct": 80.0, "flag": "high"},
        "observations": [{"severity": "warning", "text": "One holding is 45% of the book."}],
        "extras": {},
    }
    risk = {"var": {"one_day_95": 2500, "one_day_99": 4000, "one_day_95_pct": 2.1}, "portfolio_beta": 1.3,
            "max_drawdown_pct": -18.0, "sharpe_ratio_annualised": 0.9, "stress_tests": []}
    return AgentResponse(agent="portfolio_health", implemented=True, intent="health", entities=Entity(),
                         result={"portfolio_health": ph, "risk_analysis": risk, "market_news": {"articles": []}}, message="")


def test_digest_is_compact_and_grounded():
    d = synthesis.build_digest(_portfolio_response(), {"name": "Ada Lovelace", "risk_profile": "moderate", "positions": []}, "How am I doing?")
    assert d["portfolio"]["value_usd"] == 120_000
    assert d["risk"]["var_1d"]["95_usd"] == 2500
    assert d["investor"]["name"] == "Ada"


def test_fallback_narrative_uses_real_numbers():
    d = synthesis.build_digest(_portfolio_response(), {}, "How am I doing?")
    text = synthesis.fallback_narrative(d)
    assert "$120,000" in text and "+20.00%" in text and "high" in text


async def test_stream_narrative_with_mock_falls_back():
    d = synthesis.build_digest(_portfolio_response(), {}, "q")
    chunks = [c async for c in synthesis.stream_narrative(SmartMockLLMClient(), d)]
    assert "".join(chunks).startswith("**Your portfolio is worth $120,000")


# ── tickers ─────────────────────────────────────────────────────────────────
def test_fallback_ticker_extraction_handles_names_and_stopwords():
    got = _fallback_extract_tickers("Compare Apple and MSFT, also what about $TSLA? I want a PDF")
    assert {"AAPL", "MSFT", "TSLA"} <= set(got)
    assert "PDF" not in got and "I" not in got


# ── reports ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("fmt", ["markdown", "pdf"])
def test_portfolio_report_renders(tmp_path, fmt):
    from src.mcp.report_server import ReportMCPServer

    srv = ReportMCPServer(output_dir=tmp_path)
    data = {
        "base_currency": "USD", "current_value": 120_000, "cost_basis": 100_000, "total_return_pct": 20.0,
        "benchmark": "S&P 500", "benchmark_return_pct": 25.0, "alpha_pct": -5.0,
        "concentration_risk": {"top_position_pct": 45.0, "top_3_positions_pct": 80.0, "flag": "high"},
        "positions": [{"ticker": "AAPL", "quantity": 10, "avg_cost": 150, "currency": "USD", "current_price": 200,
                       "current_value": 2000, "weight_pct": 100, "unrealised_pnl_pct": 33.3}],
        "observations": [{"severity": "info", "text": "Test — with an em dash “quotes”."}],
        "narrative": "**Bold** summary with an em dash — and a bullet.\n- point one",
    }
    out = srv.generate_portfolio_report("Ada Lovelace", data, fmt)
    assert "error" not in out, out
    assert (tmp_path / out["filename"]).stat().st_size > 500
    assert out["url"].startswith("/reports/") and "AAPL" in out["content"]
