"""Quote-unit normalisation for Yahoo Finance prices.

Yahoo quotes some listings in *minor* currency units — London (``.L``) in pence
(``GBp`` / ``GBX``), Johannesburg in cents (``ZAc``), Tel Aviv in agorot
(``ILA``). Treating those as major units overstates value 100×. Everything that
consumes a Yahoo price should pass it through :func:`to_major`.
"""

from __future__ import annotations

# Case-sensitive on purpose: "GBp" (pence) vs "GBP" (pounds).
_MINOR_UNITS: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 100.0),
    "GBX": ("GBP", 100.0),
    "GBx": ("GBP", 100.0),
    "ZAc": ("ZAR", 100.0),
    "ZAC": ("ZAR", 100.0),
    "ILA": ("ILS", 100.0),
    "ILa": ("ILS", 100.0),
}


def major_currency(currency: str | None) -> str:
    """ISO code of the major unit (``GBp`` → ``GBP``); upper-cases everything else."""
    if not currency:
        return "USD"
    c = str(currency).strip()
    if c in _MINOR_UNITS:
        return _MINOR_UNITS[c][0]
    return c.upper()


def minor_divisor(currency: str | None) -> float:
    if not currency:
        return 1.0
    return _MINOR_UNITS.get(str(currency).strip(), ("", 1.0))[1]


def to_major(price: float | None, currency: str | None) -> float | None:
    """Convert a Yahoo price to major currency units (pence → pounds, etc.)."""
    if price is None:
        return None
    return float(price) / minor_divisor(currency)


def history_currency(ticker_obj) -> str | None:
    """Listing currency from ``Ticker.history_metadata`` (populated by ``history()``)."""
    try:
        meta = getattr(ticker_obj, "history_metadata", None) or {}
        cur = meta.get("currency")
        return str(cur) if cur else None
    except Exception:
        return None
