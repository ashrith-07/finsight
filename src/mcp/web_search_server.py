"""Key-less news + market search MCP toolkit.

Primary source: **Google News RSS** (free, no key, fresh, real publisher + date).
Fallback: DuckDuckGo (``ddgs`` / ``duckduckgo_search``), which aggressively
rate-limits shared egress IPs and is therefore only used when RSS fails.

All results are cached in-process for ``NEWS_CACHE_TTL_S`` (default 300s) so a
burst of agents asking about the same ticker costs one upstream request.
"""

from __future__ import annotations

import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx
from agno.tools import Toolkit

from src.logging_config import get_logger

try:  # optional fallback
    from ddgs import DDGS  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    try:
        from duckduckgo_search import DDGS  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        DDGS = None  # type: ignore[assignment,misc]

logger = get_logger("mcp.web_search")

_MAX_NEWS_RESULTS = 12
_RSS_URL = "https://news.google.com/rss/search"
_UA = "Mozilla/5.0 (compatible; FinsightNews/1.0)"
_TAG_RX = re.compile(r"<[^>]+>")

_cache: dict[str, tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()


def _cache_ttl() -> float:
    import os

    try:
        return max(0.0, float(os.environ.get("NEWS_CACHE_TTL_S", "300")))
    except ValueError:
        return 300.0


def _cache_get(key: str) -> list[dict] | None:
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < _cache_ttl():
            return [dict(x) for x in hit[1]]
        return None


def _cache_set(key: str, value: list[dict]) -> None:
    with _cache_lock:
        if len(_cache) > 512:
            _cache.clear()
        _cache[key] = (time.monotonic(), [dict(x) for x in value])


def _clean(text: str, n: int) -> str:
    s = html.unescape(_TAG_RX.sub(" ", str(text or "")))
    s = re.sub(r"\s+", " ", s).strip()
    return s[:n] + ("…" if len(s) > n else "")


def _iso(pub: str) -> str:
    try:
        return parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat()
    except Exception:
        return str(pub or "")


_rss_lock = threading.Lock()
_rss_last = 0.0
_RSS_MIN_INTERVAL_S = 0.35


def _rss_get(q: str) -> httpx.Response:
    """Serialised + paced GET (Google answers bursts with 429); one retry on 429."""
    global _rss_last
    for attempt in range(2):
        with _rss_lock:
            wait = _RSS_MIN_INTERVAL_S - (time.monotonic() - _rss_last)
            if wait > 0:
                time.sleep(wait)
            _rss_last = time.monotonic()
        r = httpx.get(
            _RSS_URL,
            params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            headers={"User-Agent": _UA},
            timeout=8.0,
            follow_redirects=True,
        )
        if r.status_code != 429 or attempt == 1:
            return r
        time.sleep(1.5)
    return r


def _google_news(query: str, days: int, limit: int) -> list[dict]:
    """Google News RSS search → normalised article dicts (newest first)."""
    q = f"{query} when:{max(1, int(days))}d"
    r = _rss_get(q)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    out: list[dict] = []
    for it in root.iter("item"):
        title = str(it.findtext("title") or "")
        src_el = it.find("source")
        source = (src_el.text or "").strip() if src_el is not None else ""
        # Google appends " - Publisher" to every title; strip it for cleaner UI.
        if source and title.endswith(f" - {source}"):
            title = title[: -(len(source) + 3)]
        out.append(
            {
                "title": _clean(title, 200),
                "url": str(it.findtext("link") or ""),
                "snippet": _clean(it.findtext("description") or "", 300),
                "published_date": _iso(it.findtext("pubDate") or ""),
                "source": source[:80],
            }
        )
    out.sort(key=lambda a: a.get("published_date") or "", reverse=True)
    return out[:limit]


def _ddg_news(query: str, days: int, limit: int) -> list[dict]:
    if DDGS is None:
        return []
    tl = "d" if days <= 1 else "w" if days <= 7 else "m" if days <= 31 else "y"
    with DDGS() as ddg:
        raw = ddg.news(query, max_results=limit, timelimit=tl) or []
    out = []
    for item in raw:
        out.append(
            {
                "title": _clean(item.get("title") or "", 200),
                "url": item.get("url") or item.get("href") or "",
                "snippet": _clean(item.get("body") or item.get("excerpt") or "", 300),
                "published_date": item.get("date") or item.get("published") or "",
                "source": str(item.get("source") or "")[:80],
            }
        )
    return out


def _search(query: str, days: int = 7, limit: int = 8) -> list[dict]:
    query = (query or "").strip()
    if not query:
        return []
    limit = max(1, min(int(limit or 8), _MAX_NEWS_RESULTS))
    key = f"{query.lower()}|{days}|{limit}"
    cached = _cache_get(key)
    if cached is not None:
        return cached
    results: list[dict] = []
    try:
        results = _google_news(query, days, limit)
    except Exception as e:
        logger.warning("google_news_rss failed for %r: %s", query, e)
    if not results:
        try:
            results = _ddg_news(query, days, limit)
        except Exception as e:
            logger.warning("ddg_news fallback failed for %r: %s", query, e)
    if results:
        _cache_set(key, results)
    return results


class WebSearchMCPServer(Toolkit):
    """Financial news + market commentary search (Google News RSS → DuckDuckGo fallback)."""

    name = "web_search_mcp"

    def __init__(self) -> None:
        super().__init__(name="web_search_mcp", auto_register=False)
        self.register(self.search_financial_news)
        self.register(self.search_company_news)
        self.register(self.search_market_analysis)
        self.register(self.get_economic_events)

    def search_financial_news(self, query: str | None = None, max_results: int = 5) -> list[dict]:
        """Search recent financial news headlines (last 7 days) for a short query."""
        if not query or not isinstance(query, str) or not query.strip():
            return []
        q = query.strip()
        if not re.search(r"\b(stock|stocks|market|markets|shares|economy|fed|earnings)\b", q, re.I):
            q = f"{q} stocks"
        return _search(q, days=7, limit=max_results or 5)

    def search_company_news(
        self,
        company_name: str | None = None,
        ticker: str | None = None,
        days_back: int = 7,
    ) -> list[dict]:
        """Recent news for a single company by name and/or ticker symbol."""
        cn = (company_name or "").strip() if isinstance(company_name, str) else ""
        tk = (ticker or "").strip().upper() if isinstance(ticker, str) else ""
        if not cn and not tk:
            return []
        # Drop corporate suffixes so "Apple Inc." matches more headlines.
        short = re.sub(r"[,.]?\s+(Inc|Corp|Corporation|Ltd|plc|N\.V|Holdings|Co)\.?$", "", cn, flags=re.I)
        if short and tk and short.upper() != tk:
            q = f'("{short}" OR {tk}) stock'
        else:
            q = f"{tk or short} stock"
        return _search(q, days=max(1, int(days_back or 7)), limit=8)

    def search_market_analysis(self, topic: str | None = None) -> list[dict]:
        """Analyst commentary / outlook articles for a topic (last 30 days)."""
        if not topic or not isinstance(topic, str) or not topic.strip():
            return []
        year = datetime.now(timezone.utc).year
        return _search(f"{topic.strip()} market outlook {year}", days=30, limit=5)

    def get_economic_events(self) -> list[dict]:
        """Week-ahead macro calendar coverage (Fed, CPI, jobs, earnings)."""
        return _search("economic calendar week ahead Fed CPI jobs report earnings", days=7, limit=6)
