"""Spot FX → USD conversion with a short in-process cache.

``usd_per_unit({"EUR", "GBP"})`` → ``{"USD": 1.0, "EUR": 1.08, "GBP": 1.30}``.
Falls back to conservative static rates if Yahoo is unreachable so valuations
never collapse to zero.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterable

import yfinance as yf

from src.logging_config import get_logger
from src.yfinance_throttle import yfinance_pause

logger = get_logger("fx")

_TTL_S = 600.0
_cache: dict[str, tuple[float, float]] = {}
_lock = threading.Lock()

# Approximate USD per 1 unit — used only when live FX is unavailable.
_STATIC_USD_PER_UNIT: dict[str, float] = {
    "EUR": 1.08, "GBP": 1.27, "JPY": 1 / 150.0, "CHF": 1.12, "CAD": 0.73,
    "AUD": 0.66, "NZD": 0.60, "INR": 0.012, "HKD": 0.128, "SGD": 0.74,
    "CNY": 0.14, "SEK": 0.095, "NOK": 0.093, "DKK": 0.145, "ZAR": 0.055,
    "ILS": 0.27, "KRW": 0.00073, "BRL": 0.18, "MXN": 0.055, "TWD": 0.031,
}


def _fetch_rate(cur: str) -> float | None:
    try:
        yfinance_pause()
        hist = yf.Ticker(f"{cur}USD=X").history(period="5d")
        if hist is None or hist.empty:
            return None
        v = float(hist["Close"].dropna().iloc[-1])
        return v if v > 0 else None
    except Exception as e:
        logger.debug("fx fetch failed for %s: %s", cur, e)
        return None


def _rate(cur: str) -> float:
    now = time.monotonic()
    with _lock:
        hit = _cache.get(cur)
        if hit and now - hit[0] < _TTL_S:
            return hit[1]
    live = _fetch_rate(cur)
    rate = live if live is not None else _STATIC_USD_PER_UNIT.get(cur, 1.0)
    if live is None:
        logger.warning("fx_static_fallback", extra={"currency": cur, "rate": rate})
    with _lock:
        _cache[cur] = (now, rate)
    return rate


async def usd_per_unit(currencies: Iterable[str]) -> dict[str, float]:
    wanted = sorted({str(c or "USD").upper() for c in currencies} - {"USD"})
    rates = await asyncio.gather(*(asyncio.to_thread(_rate, c) for c in wanted))
    out = {"USD": 1.0}
    out.update(dict(zip(wanted, rates)))
    return out


def to_usd(amount: float, currency: str, rates: dict[str, float]) -> float:
    c = str(currency or "USD").upper()
    if c == "USD":
        return float(amount)
    return float(amount) * rates.get(c, _STATIC_USD_PER_UNIT.get(c, 1.0))
