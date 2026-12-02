"""Report generation MCP toolkit. Produces Markdown or PDF artefacts under ``reports/``.

Every report is assembled as Markdown sections first; the PDF renderer walks the
same Markdown (headings, bullets, pipe tables, paragraphs) so both formats carry
identical content. fpdf2 core fonts are Latin-1 only, so text is transliterated
(em dashes, smart quotes, ₹/€ …) instead of crashing the render.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agno.tools import Toolkit
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from fpdf.fonts import FontFace

from src.logging_config import get_logger
from src.runtime_paths import reports_dir

logger = get_logger("mcp.report")

DISCLAIMER = (
    "This report is for informational purposes only and does not constitute "
    "investment advice. All data sourced from public market feeds. "
    "Please consult a qualified financial adviser before acting."
)

_TRANSLIT = {
    "—": "-", "–": "-", "−": "-", "‘": "'", "’": "'",
    "“": '"', "”": '"', "…": "...", "•": "-", "→": "->",
    "←": "<-", "↔": "<->", "≈": "~", "≥": ">=", "≤": "<=",
    "€": "EUR ", "₹": "INR ", " ": " ", "ρ": "rho", "×": "x",
    "✓": "v", "✗": "x", "▲": "+", "▼": "-",
}


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(text or "")).strip("_").lower()
    return s[:60] or "report"


def _f(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _fmt_money(v: Any, currency: str = "USD") -> str:
    f = _f(v)
    return f"{currency} {f:,.2f}" if f is not None else "—"


def _fmt_pct(v: Any, signed: bool = True) -> str:
    f = _f(v)
    if f is None:
        return "—"
    return f"{f:+.2f}%" if signed else f"{f:.2f}%"


def _fmt_num(v: Any, dp: int = 2) -> str:
    f = _f(v)
    return f"{f:,.{dp}f}" if f is not None else "—"


def _fmt_big(v: Any) -> str:
    f = _f(v)
    if f is None:
        return "—"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if abs(f) >= div:
            return f"{f / div:,.2f}{unit}"
    return f"{f:,.0f}"


def _latin1(text: str) -> str:
    s = str(text or "")
    for k, v in _TRANSLIT.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "ignore").decode("latin-1")


# Back-compat alias (older tests / callers import ``_ascii``).
_ascii = _latin1


def _md_inline_to_plain(text: str) -> str:
    """Strip Markdown emphasis/links for PDF output: ``[t](u)`` → ``t``."""
    s = re.sub(r"\[([^\]]+)\]\(([^)]*)\)", r"\1", text)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    return s


def _resolved_report_format(fmt: str, output_format: str | None) -> str:
    """LLM tool layers often emit ``output_format=``; Agno validates kwargs strictly."""
    raw = (output_format or fmt or "markdown").strip().lower()
    return "pdf" if raw == "pdf" else "markdown"


class _PDF(FPDF):
    title_text = "Finsight AI - Report"

    def header(self) -> None:
        self.set_fill_color(15, 23, 42)
        self.rect(0, 0, self.w, 14, style="F")
        self.set_xy(10, 4)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 10)
        self.cell(0, 6, "FINSIGHT AI", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(30, 41, 59)
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}  |  Informational only - not investment advice", align="C")


def _render_table(pdf: _PDF, rows: list[list[str]]) -> None:
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    pdf.set_font("Helvetica", "", 8.5)
    with pdf.table(
        text_align="LEFT",
        line_height=5.5,
        first_row_as_headings=True,
        headings_style=FontFace(emphasis="BOLD", fill_color=(241, 245, 249)),
        borders_layout="HORIZONTAL_LINES",
    ) as table:
        for r in rows:
            row = table.row()
            for cell in r:
                row.cell(_latin1(_md_inline_to_plain(cell)))
    pdf.ln(2)


def _write_pdf(file_path: Path, title: str, subtitle: str, sections: list[tuple[str, str]]) -> None:
    pdf = _PDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 17)
    pdf.multi_cell(0, 8, _latin1(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(0, 5, _latin1(subtitle), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(30, 41, 59)
    pdf.ln(3)

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(15, 118, 110)
        pdf.multi_cell(0, 7, _latin1(heading), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(30, 41, 59)
        table_buf: list[list[str]] = []
        for raw in (body or "").splitlines() + [""]:
            line = raw.rstrip()
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c or "--") for c in cells):
                    continue  # separator row
                table_buf.append(cells)
                continue
            if table_buf:
                _render_table(pdf, table_buf)
                table_buf = []
            if not line.strip():
                pdf.ln(1.5)
                continue
            text = _latin1(_md_inline_to_plain(line))
            if line.lstrip().startswith(("- ", "* ")):
                pdf.set_font("Helvetica", "", 9.5)
                pdf.set_x(pdf.l_margin + 3)
                pdf.multi_cell(0, 5, "- " + text.lstrip()[2:], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            elif line.startswith("### "):
                pdf.set_font("Helvetica", "B", 10)
                pdf.multi_cell(0, 6, text[4:], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            else:
                pdf.set_font("Helvetica", "", 9.5)
                pdf.multi_cell(0, 5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

    pdf.output(str(file_path))


def _table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(header) - 1))
    sep = ["---:" if a == "r" else (":---:" if a == "c" else "---") for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _obs_lines(observations: list[Any]) -> str:
    out = []
    for o in observations or []:
        if isinstance(o, dict):
            sev, text = str(o.get("severity") or "info").upper(), str(o.get("text") or "")
        else:
            sev, text = "INFO", str(o)
        if text.strip():
            out.append(f"- **{sev}** — {text.strip()}")
    return "\n".join(out) or "- No observations."


def _stress_lines(stress: list[dict], currency: str) -> str:
    if not stress:
        return "- No stress tests were run."
    rows = []
    for s in stress:
        rows.append([
            str(s.get("scenario") or "?").replace("_", " ").title(),
            _fmt_pct(s.get("market_decline_pct")),
            _fmt_pct(s.get("portfolio_loss_pct", s.get("impact_pct"))),
            _fmt_money(s.get("portfolio_loss_usd"), currency),
            _fmt_money(s.get("surviving_value"), currency),
        ])
    return _table(["Scenario", "Market move", "Portfolio move", "P&L", "Value after"], rows)


def _news_lines(news: list[dict], limit: int = 8) -> str:
    out = []
    for n in (news or [])[:limit]:
        title = str(n.get("title") or "").strip()
        if not title:
            continue
        url = n.get("url") or ""
        src = n.get("source") or ""
        date = str(n.get("published_date") or "")[:10]
        sent = n.get("sentiment")
        meta = " · ".join(x for x in (src, date, sent) if x)
        out.append(f"- [{title}]({url})" + (f" — {meta}" if meta else "") if url else f"- {title} — {meta}")
    return "\n".join(out) or "- No recent headlines were available."


class ReportMCPServer(Toolkit):
    """Generates Markdown / PDF reports for portfolio, market and risk workflows."""

    name = "report_mcp"

    def __init__(self, output_dir: Path | None = None) -> None:
        super().__init__(name="report_mcp", auto_register=False)
        self.OUTPUT_DIR = output_dir or reports_dir()
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.register(self.generate_portfolio_report)
        self.register(self.generate_market_report)
        self.register(self.generate_risk_report)

    # ---------- Portfolio ----------
    def generate_portfolio_report(
        self,
        user_name: str,
        portfolio_data: dict[str, Any],
        format: str = "markdown",
        output_format: str | None = None,
        report_type: str | None = None,
    ) -> dict:
        """Portfolio health report: summary, holdings, allocation, risk, news, observations."""
        _ = report_type
        d = portfolio_data or {}
        ccy = d.get("base_currency") or d.get("currency") or "USD"
        conc = d.get("concentration_risk") or {}
        top_w = conc.get("top_position_pct", conc.get("top_holding_weight_pct"))
        risk = d.get("risk") or {}
        profile = d.get("profile") or {}

        summary = [
            f"- **Portfolio value:** {_fmt_money(d.get('current_value'), ccy)}"
            + (f" (cost basis {_fmt_money(d.get('cost_basis'), ccy)})" if d.get("cost_basis") else ""),
            f"- **Total return:** {_fmt_pct(d.get('total_return_pct'))}"
            + (f" · annualised {_fmt_pct(d.get('annualized_return_pct'))}" if d.get("annualized_return_pct") is not None else ""),
            f"- **Benchmark ({d.get('benchmark') or 'S&P 500'}):** {_fmt_pct(d.get('benchmark_return_pct'))}"
            + (f" · alpha {_fmt_pct(d.get('alpha_pct'))}" if d.get("alpha_pct") is not None else ""),
            f"- **Concentration:** {str(conc.get('flag') or 'n/a').upper()} — top holding {_fmt_pct(top_w, signed=False)}"
            + (f", top 3 {_fmt_pct(conc.get('top_3_positions_pct'), signed=False)}" if conc.get("top_3_positions_pct") is not None else ""),
        ]
        if risk.get("var"):
            summary.append(
                f"- **1-day VaR (95%):** {_fmt_money(risk['var'].get('one_day_95'), ccy)} · "
                f"Sharpe {_fmt_num(risk.get('sharpe_ratio_annualised'))} · "
                f"beta {_fmt_num(risk.get('portfolio_beta'))}"
            )
        if d.get("narrative"):
            summary += ["", str(d["narrative"]).strip()]

        sections: list[tuple[str, str]] = [("Executive Summary", "\n".join(summary))]

        if profile:
            sections.append((
                "Investor Profile",
                "\n".join(
                    f"- **{k.replace('_', ' ').title()}:** {v}"
                    for k, v in profile.items() if v not in (None, "", [])
                ),
            ))

        positions = d.get("positions") or []
        if positions:
            rows = []
            for p in sorted(positions, key=lambda x: -(_f(x.get("current_value")) or 0)):
                rows.append([
                    p.get("ticker", "?"),
                    _fmt_num(p.get("quantity"), 2),
                    f"{_fmt_num(p.get('avg_cost'))} {p.get('currency') or ''}".strip(),
                    f"{_fmt_num(p.get('current_price'))} {p.get('currency') or ''}".strip(),
                    _fmt_money(p.get("current_value"), ccy),
                    _fmt_pct(p.get("weight_pct"), signed=False),
                    _fmt_pct(p.get("unrealised_pnl_pct")),
                ])
            sections.append((
                "Holdings",
                _table(["Ticker", "Qty", "Avg cost", "Last", f"Value ({ccy})", "Weight", "P&L"], rows),
            ))

        sector = (d.get("sector_exposure") or {}).get("by_sector") or {}
        geo = (d.get("geographic_exposure") or {}).get("by_country") or {}
        if sector or geo:
            parts = []
            if sector:
                parts.append("### By sector\n" + _table(
                    ["Sector", "Weight"], [[k, _fmt_pct(v, signed=False)] for k, v in sector.items()]
                ))
            if geo:
                parts.append("### By country\n" + _table(
                    ["Country", "Weight"], [[k, _fmt_pct(v, signed=False)] for k, v in geo.items()]
                ))
            sections.append(("Allocation", "\n\n".join(parts)))

        div = d.get("dividend_analysis") or {}
        if _f(div.get("annual_dividend_income")):
            sections.append((
                "Income",
                f"- Projected annual dividends: {_fmt_money(div.get('annual_dividend_income'), ccy)} "
                f"(~{_fmt_money(div.get('projected_monthly_income'), ccy)}/month)\n"
                f"- Portfolio yield: {_fmt_pct(div.get('portfolio_yield_pct'), signed=False)}",
            ))

        if risk:
            sections.append(("Risk Analysis", self._risk_body(risk, ccy)))

        if d.get("news"):
            sections.append(("Recent News", _news_lines(d.get("news") or [])))

        sections.append(("Key Observations", _obs_lines(d.get("observations") or [])))
        sections.append(("Disclaimer", DISCLAIMER))

        fmt = _resolved_report_format(format, output_format)
        return self._emit(
            f"Portfolio Health Report - {user_name}", sections, format=fmt,
            prefix=f"portfolio_{_slug(user_name)}",
        )

    # ---------- Market ----------
    def generate_market_report(
        self,
        tickers: list[str],
        snapshots: list[dict[str, Any]],
        news: list[dict[str, Any]],
        format: str = "markdown",
        output_format: str | None = None,
        report_type: str | None = None,
        fundamentals: list[dict[str, Any]] | None = None,
        narrative: str | None = None,
    ) -> dict:
        """Market research / comparison report for one or more tickers."""
        is_cmp = (report_type or "").startswith("compar") or len(tickers or []) >= 2
        title = ("Comparison Report - " if is_cmp else "Market Research Report - ") + (
            " vs ".join(tickers) if is_cmp else ", ".join(tickers or []) or "Overview"
        )
        snap_rows = []
        for s in snapshots or []:
            if not isinstance(s, dict) or s.get("current_price") is None:
                continue
            ccy = s.get("currency") or ""
            snap_rows.append([
                s.get("ticker", "?"),
                f"{_fmt_num(s.get('current_price'))} {ccy}".strip(),
                _fmt_pct(s.get("day_change_pct")),
                _fmt_num(s.get("fifty_two_week_high")),
                _fmt_num(s.get("fifty_two_week_low")),
                _fmt_big(s.get("market_cap")),
                _fmt_num(s.get("pe_ratio")),
            ])
        sections: list[tuple[str, str]] = []
        if narrative:
            sections.append(("Executive Summary", str(narrative).strip()))
        sections.append((
            "Market Snapshot",
            _table(["Ticker", "Price", "Day", "52w high", "52w low", "Mkt cap", "P/E"], snap_rows)
            if snap_rows else "- Live quotes were unavailable.",
        ))
        fund_rows = []
        for f in fundamentals or []:
            if not isinstance(f, dict) or f.get("error"):
                continue
            pm = _f(f.get("profit_margin"))
            roe = _f(f.get("roe"))
            rg = _f(f.get("revenue_growth"))
            fund_rows.append([
                f.get("ticker", "?"),
                str(f.get("sector") or "—"),
                _fmt_big(f.get("revenue")),
                f"{pm * 100:.1f}%" if pm is not None else "—",
                f"{rg * 100:+.1f}%" if rg is not None else "—",
                f"{roe * 100:.1f}%" if roe is not None else "—",
                _fmt_num(f.get("debt_to_equity")),
            ])
        if fund_rows:
            sections.append((
                "Fundamentals",
                _table(["Ticker", "Sector", "Revenue", "Net margin", "Rev growth", "ROE", "D/E"], fund_rows),
            ))
        tech = []
        for s in snapshots or []:
            px, hi, lo = _f(s.get("current_price")), _f(s.get("fifty_two_week_high")), _f(s.get("fifty_two_week_low"))
            if px and hi and lo and hi > lo:
                pos = (px - lo) / (hi - lo) * 100
                tech.append(
                    f"- **{s.get('ticker')}** trades {((px / hi) - 1) * 100:+.1f}% from its 52-week high "
                    f"and sits at {pos:.0f}% of its 52-week range."
                )
        if tech:
            sections.append(("Technical Position", "\n".join(tech)))
        sections.append(("Recent News", _news_lines(news or [], limit=10)))
        sections.append(("Disclaimer", DISCLAIMER))

        prefix = ("comparison_" if is_cmp else "market_") + (_slug("_".join(tickers)) if tickers else "overview")
        fmt = _resolved_report_format(format, output_format)
        return self._emit(title, sections, format=fmt, prefix=prefix)

    # ---------- Risk ----------
    @staticmethod
    def _risk_body(d: dict[str, Any], ccy: str) -> str:
        var = d.get("var") or {}
        lines = [
            f"- **1-day VaR:** {_fmt_money(var.get('one_day_95'), ccy)} at 95% · "
            f"{_fmt_money(var.get('one_day_99'), ccy)} at 99% ({var.get('method', 'historical simulation').replace('_', ' ')})",
            f"- **Max drawdown (1y):** {_fmt_pct(d.get('max_drawdown_pct'))}",
            f"- **Sharpe ratio:** {_fmt_num(d.get('sharpe_ratio_annualised'))}",
        ]
        if d.get("portfolio_beta") is not None:
            lines.append(f"- **Beta vs S&P 500:** {_fmt_num(d.get('portfolio_beta'))}")
        if d.get("annualised_volatility_pct") is not None:
            lines.append(f"- **Annualised volatility:** {_fmt_pct(d.get('annualised_volatility_pct'), signed=False)}")
        corr = d.get("significant_correlations") or {}
        if corr:
            pairs = sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:5]
            lines.append("- **Highly correlated pairs (>0.7):** " + ", ".join(
                f"{k.replace('__', '/')} {v:+.2f}" for k, v in pairs
            ))
        lines += ["", "### Stress tests", _stress_lines(d.get("stress_tests") or [], ccy)]
        return "\n".join(lines)

    def generate_risk_report(
        self,
        risk_data: dict[str, Any],
        format: str = "markdown",
        output_format: str | None = None,
        report_type: str | None = None,
    ) -> dict:
        """Risk report: VaR, drawdown, Sharpe, beta, stress tests, correlations, recommendations."""
        _ = report_type
        d = risk_data or {}
        ccy = d.get("currency", "USD")
        summary = [
            f"- **Portfolio value:** {_fmt_money(d.get('portfolio_value'), ccy)}",
            f"- **Risk profile:** {d.get('risk_profile') or 'n/a'}",
            f"- **Lookback:** {d.get('lookback_days') or '—'} trading days",
        ]
        if d.get("narrative"):
            summary += ["", str(d["narrative"]).strip()]
        sections = [
            ("Risk Summary", "\n".join(summary)),
            ("Risk Metrics", self._risk_body(d, ccy)),
        ]
        weights = d.get("position_weights_pct") or {}
        if weights:
            sections.append((
                "Position Weights",
                _table(["Ticker", "Weight"], [
                    [t, _fmt_pct(w, signed=False)] for t, w in sorted(weights.items(), key=lambda kv: -kv[1])
                ]),
            ))
        sections.append(("Key Observations", _obs_lines(d.get("observations") or [])))
        recs = d.get("recommendations") or []
        if recs:
            sections.append(("Recommendations", "\n".join(f"- {r}" for r in recs)))
        sections.append(("Disclaimer", DISCLAIMER))
        fmt = _resolved_report_format(format, output_format)
        name = d.get("user_name")
        return self._emit(
            f"Risk Analysis Report{' - ' + name if name else ''}", sections, format=fmt,
            prefix=f"risk_{_slug(name)}" if name else "risk",
        )

    # ---------- internals ----------
    def _emit(
        self,
        title: str,
        sections: list[tuple[str, str]],
        *,
        format: str,
        prefix: str,
    ) -> dict:
        fmt = (format or "markdown").lower()
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]  # same-second reports must not overwrite each other
        generated_at = now.isoformat(timespec="seconds").replace("+00:00", "Z")
        subtitle = f"Generated {now.strftime('%d %b %Y, %H:%M UTC')} by Finsight AI"

        md_parts = [f"# {title}", f"_{subtitle}_", ""]
        for heading, body in sections:
            md_parts += [f"## {heading}", body, ""]
        content = "\n".join(md_parts).rstrip() + "\n"

        ext = "pdf" if fmt == "pdf" else "md"
        filename = f"{prefix}_{ts}_{suffix}.{ext}"
        file_path = self.OUTPUT_DIR / filename
        base = {
            "format": "pdf" if ext == "pdf" else "markdown",
            "filename": filename,
            "file_path": str(file_path),
            "url": f"/reports/{filename}",
            "generated_at": generated_at,
            "title": title,
            "content": content,
        }
        try:
            if ext == "pdf":
                _write_pdf(file_path, title, subtitle, sections)
            else:
                file_path.write_text(content, encoding="utf-8")
        except Exception as e:
            logger.error("report_mcp write failed (%s): %s", file_path, e)
            return {**base, "error": str(e)}
        return base
