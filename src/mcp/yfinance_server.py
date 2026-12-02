"""yfinance-backed MCP toolkit. All tools return JSON-safe dicts; failures degrade to ``{"error": ...}``."""

from __future__ import annotations

import os
import threading
import time

import yfinance as yf
from agno.tools import Toolkit

from src.logging_config import get_logger
from src.market_units import history_currency, major_currency, minor_divisor
from src.ticker_sanitize import normalize_yfinance_ticker
from src.yfinance_throttle import yfinance_pause

logger = get_logger("mcp.yfinance")

_closes_cache: dict[tuple[str, str], tuple[float, list[float], str, list[str]]] = {}
_closes_locks: dict[tuple[str, str], threading.Lock] = {}
_closes_guard = threading.Lock()
_batch_lock = threading.Lock()


def _price_ttl() -> float:
    try:
        return max(0.0, float(os.environ.get("PRICE_CACHE_TTL_S", "120")))
    except ValueError:
        return 120.0


# LLM tool payloads must stay small (Groq context + TPM). Full-year dailies are huge.
_MAX_HISTORICAL_BARS = 56


def _cached_info(sym: str) -> dict:
    """Shared 30-minute ``Ticker.info`` cache (lives in the analytics toolkit)."""
    from src.mcp.portfolio_analytics_server import _ticker_info

    return _ticker_info(sym)


def _invalid_ticker_payload(raw: object) -> dict:
    return {
        "ticker": str(raw or "").strip() or "?",
        "error": "invalid ticker — pass exchange symbols only (e.g. AAPL, MSFT), not names or labels",
    }


def _safe_float(value) -> float | None:
    try:
        if value is None:
            return None
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f


def _safe_int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _truncate(text: str, n: int) -> str:
    s = str(text or "")
    return s[:n]


def _snapshot_from_fast_info(t: yf.Ticker, ticker: str) -> dict | None:
    """Lighter quote path — fewer full ``info`` / crumb issues on congested IPs."""
    try:
        fi = t.fast_info
        if fi is None:
            return None

        def pick(*keys: str):
            for k in keys:
                try:
                    v = fi[k]  # type: ignore[index]
                except Exception:
                    continue
                if v is not None:
                    return v
            return None

        raw_cur = pick("currency")
        div = minor_divisor(raw_cur)
        current = _safe_float(pick("last_price", "regular_market_price"))
        if current is None:
            return None
        current /= div
        prev_close = _safe_float(pick("previous_close", "regular_market_previous_close"))
        if prev_close is not None:
            prev_close /= div
        hi = _safe_float(pick("year_high", "fifty_two_week_high"))
        lo = _safe_float(pick("year_low", "fifty_two_week_low"))
        day_change_pct = None
        if prev_close not in (None, 0):
            day_change_pct = round((current - prev_close) / prev_close * 100, 4)
        return {
            "ticker": str(ticker).upper(),
            "currency": major_currency(raw_cur),
            "current_price": current,
            "previous_close": prev_close,
            "day_change_pct": day_change_pct,
            "volume": _safe_int(pick("last_volume", "regular_market_volume")),
            "market_cap": _safe_float(pick("market_cap")),
            "fifty_two_week_high": hi / div if hi is not None else None,
            "fifty_two_week_low": lo / div if lo is not None else None,
            "pe_ratio": _safe_float(pick("pe_ratio", "trailing_pe")),
            "beta": _safe_float(pick("beta")),
            "dividend_yield": _safe_float(pick("dividend_yield")),
        }
    except Exception:
        return None


def _snapshot_from_history(t: yf.Ticker, ticker: str) -> dict | None:
    try:
        hist = t.history(period="5d", interval="1d")
        if hist is None or hist.empty:
            return None
        raw_cur = history_currency(t)
        div = minor_divisor(raw_cur)
        row = hist.iloc[-1]
        prv = hist.iloc[-2] if len(hist) > 1 else row
        cur = _safe_float(row.get("Close"))
        prev_close = _safe_float(prv.get("Close"))
        if cur is None:
            return None
        cur /= div
        if prev_close is not None:
            prev_close /= div
        day_change_pct = None
        if prev_close not in (None, 0):
            day_change_pct = round((cur - prev_close) / prev_close * 100, 4)
        return {
            "ticker": str(ticker).upper(),
            "currency": major_currency(raw_cur),
            "current_price": cur,
            "previous_close": prev_close,
            "day_change_pct": day_change_pct,
            "volume": _safe_int(row.get("Volume")),
            "market_cap": None,
            "fifty_two_week_high": None,
            "fifty_two_week_low": None,
            "pe_ratio": None,
            "beta": None,
            "dividend_yield": None,
        }
    except Exception:
        return None


def _build_snapshot_dict(ticker: str, info: dict) -> dict:
    div = minor_divisor(info.get("currency"))

    def _px(*keys: str) -> float | None:
        for k in keys:
            v = _safe_float(info.get(k))
            if v is not None:
                return v / div
        return None

    current = _px("currentPrice", "regularMarketPrice")
    prev_close = _px("previousClose", "regularMarketPreviousClose")
    day_change_pct: float | None = None
    if current is not None and prev_close not in (None, 0):
        day_change_pct = round((current - prev_close) / prev_close * 100, 4)
    return {
        "ticker": ticker.upper(),
        "currency": major_currency(info.get("currency")),
        "current_price": current,
        "previous_close": prev_close,
        "day_change_pct": day_change_pct,
        "volume": _safe_int(
            info.get("volume") if info.get("volume") is not None
            else info.get("regularMarketVolume")
        ),
        "market_cap": _safe_float(info.get("marketCap")),
        "fifty_two_week_high": _px("fiftyTwoWeekHigh"),
        "fifty_two_week_low": _px("fiftyTwoWeekLow"),
        "pe_ratio": _safe_float(info.get("trailingPE") or info.get("forwardPE")),
        "beta": _safe_float(info.get("beta")),
        "dividend_yield": _safe_float(info.get("dividendYield")),
    }


class YFinanceMCPServer(Toolkit):
    """Wraps yfinance and exposes structured tools an Agno agent can call."""

    name = "yfinance_mcp"

    def __init__(self) -> None:
        # Disable auto-registration: tools we want exposed are listed explicitly below.
        super().__init__(name="yfinance_mcp", auto_register=False)
        self.register(self.get_price_snapshot)
        self.register(self.get_historical_prices)
        self.register(self.get_company_fundamentals)
        self.register(self.get_financial_statements)
        self.register(self.get_options_data)
        self.register(self.screen_stocks)

    def get_price_snapshot(self, ticker: str) -> dict:
        """Live price + key trading metrics for one ticker."""
        sym = normalize_yfinance_ticker(ticker)
        if sym is None:
            return _invalid_ticker_payload(ticker)
        try:
            t = yf.Ticker(sym)
            yfinance_pause()
            snap = _snapshot_from_fast_info(t, sym)
            if snap is not None and snap.get("current_price") is not None:
                # fast_info has no P/E, beta or yield — enrich from the cached ``.info``.
                info = _cached_info(sym)
                if info:
                    snap["pe_ratio"] = snap.get("pe_ratio") or _safe_float(
                        info.get("trailingPE") or info.get("forwardPE")
                    )
                    snap["beta"] = snap.get("beta") or _safe_float(info.get("beta"))
                    snap["dividend_yield"] = snap.get("dividend_yield") or _safe_float(
                        info.get("dividendYield")
                    )
                return snap

            yfinance_pause()
            info = t.info or {}
            if info and len(info) >= 5:
                return _build_snapshot_dict(sym, info)

            yfinance_pause()
            snap = _snapshot_from_history(t, sym)
            if snap is not None:
                return snap
            return {"ticker": sym, "error": "no data available"}
        except Exception as e:
            logger.warning("yfinance_mcp.get_price_snapshot(%s) failed: %s", sym, e)
            return {"ticker": sym, "error": str(e)}

    def get_historical_prices(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> dict:
        """OHLCV bars; ``period`` ∈ {1d,5d,1mo,3mo,6mo,1y,2y,5y}."""
        sym = normalize_yfinance_ticker(ticker)
        if sym is None:
            return {"ticker": str(ticker or ""), "period": period, "bars": [], "error": _invalid_ticker_payload(ticker)["error"]}
        yfinance_pause()
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(period=period, interval=interval)
            if hist is None or hist.empty:
                return {"ticker": sym, "period": period, "bars": [], "error": "no history"}
            raw_cur = history_currency(tk)
            div = minor_divisor(raw_cur)

            def _sc(v: object) -> float | None:
                f = _safe_float(v)
                return f / div if f is not None else None

            bars = []
            for idx, row in hist.iterrows():
                d = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
                bars.append(
                    {
                        "date": d,
                        "open": _sc(row.get("Open")),
                        "high": _sc(row.get("High")),
                        "low": _sc(row.get("Low")),
                        "close": _sc(row.get("Close")),
                        "volume": _safe_int(row.get("Volume")),
                    }
                )
            omitted = max(0, len(bars) - _MAX_HISTORICAL_BARS)
            if len(bars) > _MAX_HISTORICAL_BARS:
                bars = bars[-_MAX_HISTORICAL_BARS:]
            return {
                "ticker": sym,
                "period": period,
                "interval": interval,
                "currency": major_currency(raw_cur),
                "bars": bars,
                "bars_omitted_older": omitted,
            }
        except Exception as e:
            logger.warning("yfinance_mcp.get_historical_prices(%s) failed: %s", sym, e)
            return {"ticker": sym, "period": period, "bars": [], "error": str(e)}

    def fetch_closes(self, ticker: str, period: str = "1y") -> tuple[list[float], str, list[str]]:
        """Internal (not an LLM tool): full daily close series in **major** units.

        Returns ``(closes, currency, dates)``. Never truncated (unlike
        :meth:`get_historical_prices`), cached for ``PRICE_CACHE_TTL_S`` and
        de-duplicated across threads so parallel agents share one Yahoo request.
        """
        sym = normalize_yfinance_ticker(ticker)
        if sym is None:
            return [], "USD", []
        key = (sym, period)
        with _closes_guard:
            lock = _closes_locks.setdefault(key, threading.Lock())
        with lock:
            hit = _closes_cache.get(key)
            if hit and time.monotonic() - hit[0] < _price_ttl():
                return list(hit[1]), hit[2], list(hit[3])
            closes, cur, dates = self._fetch_closes_uncached(sym, period)
            if closes:
                _closes_cache[key] = (time.monotonic(), closes, cur, dates)
            return list(closes), cur, list(dates)

    @staticmethod
    def _fetch_closes_uncached(sym: str, period: str) -> tuple[list[float], str, list[str]]:
        for attempt in range(2):
            yfinance_pause()
            try:
                tk = yf.Ticker(sym)
                hist = tk.history(period=period, interval="1d", auto_adjust=True)
                if hist is None or hist.empty:
                    continue
                raw_cur = history_currency(tk)
                div = minor_divisor(raw_cur)
                closes: list[float] = []
                dates: list[str] = []
                for idx, v in hist["Close"].items():
                    f = _safe_float(v)
                    if f is None or f <= 0:
                        continue
                    closes.append(f / div)
                    dates.append(idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10])
                if closes:
                    return closes, major_currency(raw_cur), dates
            except Exception as e:
                logger.warning("yfinance_mcp.fetch_closes(%s) attempt %d failed: %s", sym, attempt + 1, e)
                time.sleep(0.6)
        return [], "USD", []

    def prefetch_closes(self, tickers: list[str], period: str = "1y") -> int:
        """Warm the close cache for many tickers with ONE batched Yahoo request.

        Only plain US symbols (no exchange suffix) are batched — their currency is
        unambiguously USD; suffixed listings (``HSBA.L``…) keep the per-ticker path
        so minor-unit conversion stays correct. Returns how many were cached.
        """
        syms: list[str] = []
        for t in tickers or []:
            sym = normalize_yfinance_ticker(t)
            if not sym or "." in sym or "=" in sym or sym.startswith("^"):
                continue
            hit = _closes_cache.get((sym, period))
            if hit and time.monotonic() - hit[0] < _price_ttl():
                continue
            if sym not in syms:
                syms.append(sym)
        if len(syms) < 2:
            return 0
        with _batch_lock:
            # Another thread may have just filled the cache while we waited.
            syms = [s for s in syms if not (
                (h := _closes_cache.get((s, period))) and time.monotonic() - h[0] < _price_ttl()
            )]
            if len(syms) < 2:
                return 0
            try:
                yfinance_pause()
                df = yf.download(
                    syms, period=period, interval="1d", auto_adjust=True,
                    group_by="ticker", threads=True, progress=False,
                )
            except Exception as e:
                logger.warning("yfinance_mcp.prefetch_closes batch failed: %s", e)
                return 0
            n = 0
            for sym in syms:
                try:
                    col = df[sym]["Close"] if sym in df.columns.get_level_values(0) else None
                except Exception:
                    col = None
                if col is None:
                    continue
                closes: list[float] = []
                dates: list[str] = []
                for idx, v in col.items():
                    f = _safe_float(v)
                    if f is None or f <= 0:
                        continue
                    closes.append(f)
                    dates.append(idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10])
                if len(closes) >= 2:
                    _closes_cache[(sym, period)] = (time.monotonic(), closes, "USD", dates)
                    n += 1
            return n

    def last_close(self, ticker: str) -> float | None:
        """Most recent close in major units (shares the 1y cache with risk analytics)."""
        closes, _, _ = self.fetch_closes(ticker, "1y")
        return closes[-1] if closes else None

    def get_company_fundamentals(self, ticker: str) -> dict:
        """Company-level fundamentals + descriptive metadata."""
        sym = normalize_yfinance_ticker(ticker)
        if sym is None:
            return _invalid_ticker_payload(ticker)
        try:
            info = _cached_info(sym)
            if not info or len(info) < 5:
                return {"ticker": sym, "error": "no data available"}

            return {
                "ticker": sym,
                "name": str(info.get("longName") or info.get("shortName") or sym),
                "pe_ratio": _safe_float(info.get("trailingPE")),
                "forward_pe": _safe_float(info.get("forwardPE")),
                "market_cap": _safe_float(info.get("marketCap")),
                "revenue_growth": _safe_float(info.get("revenueGrowth")),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "country": info.get("country"),
                "employee_count": _safe_int(info.get("fullTimeEmployees")),
                "revenue": _safe_float(info.get("totalRevenue")),
                "earnings": _safe_float(info.get("netIncomeToCommon")),
                "profit_margin": _safe_float(info.get("profitMargins")),
                "debt_to_equity": _safe_float(info.get("debtToEquity")),
                "current_ratio": _safe_float(info.get("currentRatio")),
                "roe": _safe_float(info.get("returnOnEquity")),
                "roa": _safe_float(info.get("returnOnAssets")),
                "description": _truncate(info.get("longBusinessSummary"), 500),
            }
        except Exception as e:
            logger.warning("yfinance_mcp.get_company_fundamentals(%s) failed: %s", sym, e)
            return {"ticker": sym, "error": str(e)}

    def get_financial_statements(self, ticker: str) -> dict:
        """Most-recent 4 fiscal years of revenue, net income, total assets, total debt."""
        sym = normalize_yfinance_ticker(ticker)
        if sym is None:
            return _invalid_ticker_payload(ticker)
        yfinance_pause()
        try:
            t = yf.Ticker(sym)
            financials = t.financials
            balance = t.balance_sheet

            def _row_last_n(df, label_candidates: list[str], n: int = 4) -> dict[str, float | None]:
                if df is None or getattr(df, "empty", True):
                    return {}
                # yfinance puts metric labels on the index, periods on columns (most recent first).
                label = next((c for c in label_candidates if c in df.index), None)
                if label is None:
                    return {}
                series = df.loc[label].iloc[:n]
                return {str(period): _safe_float(value) for period, value in series.items()}

            return {
                "ticker": sym,
                "revenue": _row_last_n(financials, ["Total Revenue", "TotalRevenue"]),
                "net_income": _row_last_n(financials, ["Net Income", "NetIncome"]),
                "total_assets": _row_last_n(balance, ["Total Assets", "TotalAssets"]),
                "total_debt": _row_last_n(
                    balance, ["Total Debt", "TotalDebt", "Long Term Debt"]
                ),
            }
        except Exception as e:
            logger.warning("yfinance_mcp.get_financial_statements(%s) failed: %s", sym, e)
            return {"ticker": sym, "error": str(e)}

    def get_options_data(self, ticker: str) -> dict:
        """Nearest-expiry options chain summary; safe defaults when unsupported."""
        sym = normalize_yfinance_ticker(ticker)
        if sym is None:
            return _invalid_ticker_payload(ticker)
        yfinance_pause()
        try:
            t = yf.Ticker(sym)
            expiries = list(t.options or ())
            if not expiries:
                return {"ticker": sym, "error": "no options listed"}

            nearest = expiries[0]
            chain = t.option_chain(nearest)
            calls = chain.calls if chain.calls is not None else None
            puts = chain.puts if chain.puts is not None else None

            call_oi = float(calls["openInterest"].dropna().sum()) if calls is not None else 0.0
            put_oi = float(puts["openInterest"].dropna().sum()) if puts is not None else 0.0
            put_call_ratio = round(put_oi / call_oi, 4) if call_oi > 0 else None

            iv_avg = None
            iv_values = []
            if calls is not None and "impliedVolatility" in calls.columns:
                iv_values.extend(calls["impliedVolatility"].dropna().tolist())
            if puts is not None and "impliedVolatility" in puts.columns:
                iv_values.extend(puts["impliedVolatility"].dropna().tolist())
            if iv_values:
                iv_avg = round(sum(iv_values) / len(iv_values), 4)

            return {
                "ticker": sym,
                "nearest_expiry": nearest,
                "put_call_ratio": put_call_ratio,
                "implied_volatility_avg": iv_avg,
                "total_open_interest": int(call_oi + put_oi),
                "expiries_available": len(expiries),
            }
        except Exception as e:
            logger.warning("yfinance_mcp.get_options_data(%s) failed: %s", sym, e)
            return {"ticker": sym, "error": str(e)}

    def screen_stocks(self, tickers: list[str]) -> list[dict]:
        """Sequential comparison metrics — parallel Yahoo calls trigger 429 / crumb errors."""
        clean: list[str] = []
        seen: set[str] = set()
        for t in tickers or []:
            sym = normalize_yfinance_ticker(t)
            if sym and sym not in seen:
                seen.add(sym)
                clean.append(sym)
        if not clean:
            return []
        clean = clean[:24]

        def _row(sym: str) -> dict:
            snap = self.get_price_snapshot(sym)
            return {
                "ticker": sym,
                "price": snap.get("current_price"),
                "pe_ratio": snap.get("pe_ratio"),
                "market_cap": snap.get("market_cap"),
                "day_change_pct": snap.get("day_change_pct"),
                "volume": snap.get("volume"),
                "beta": snap.get("beta"),
                "error": snap.get("error"),
            }

        rows = [_row(sym) for sym in clean]

        rows.sort(key=lambda r: (r.get("market_cap") or 0.0), reverse=True)
        return rows
