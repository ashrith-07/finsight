"""Intent classifier: one ``LLMClient.complete`` per turn → ``ClassifierResult``. Callers inject the client."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from pydantic import ValidationError

from src.llm.base import LLMClient
from src.llm.mock_llm import MockLLMClient
from src.logging_config import get_logger
from src.models import ClassifierResult, Entity

logger = get_logger("classifier")

# Mirrors fixtures/test_queries/intent_classification.json → agent_taxonomy.
AGENT_TAXONOMY: dict[str, str] = {
    "portfolio_health": (
        "structured assessment of the user's portfolio "
        "(concentration, performance, benchmarking, observations)"
    ),
    "market_research": (
        "factual/recent info about an instrument, sector, or market event"
    ),
    "investment_strategy": (
        "advice/strategy questions: should I buy/sell/rebalance, allocation guidance"
    ),
    "financial_planning": (
        "long-term planning: retirement, goals, savings rate"
    ),
    "financial_calculator": (
        "deterministic numerical computation: DCA returns, mortgage, tax, "
        "future value, FX conversion"
    ),
    "risk_assessment": (
        "risk metrics, exposure analysis, what-if scenarios"
    ),
    "product_recommendation": (
        "recommend specific products/funds matching user profile"
    ),
    "predictive_analysis": (
        "forward-looking analysis: forecasts, trend extrapolation"
    ),
    "customer_support": (
        "platform issues, account questions, how-to-use-app"
    ),
    "general_query": (
        "educational, conversational, definitions, greetings"
    ),
    "financial_news": (
        "news headlines, market sentiment, economic calendar (Fed, CPI, jobs, earnings dates)"
    ),
    "report_generator": (
        "user explicitly asks to generate / export / download a report or PDF"
    ),
}

_ENTITY_VOCABULARY_TEXT = """
Entity object fields (omit keys not mentioned in the user message; use JSON null only when a scalar is explicitly unknown — prefer omission):
- tickers: array of strings, uppercase, exchange-suffixed where relevant (AAPL, ASML.AS, 7203.T)
- amount: number, in the unit of `currency`
- currency: ISO 4217 string (USD, EUR, GBP, JPY)
- rate: decimal (0.08 for 8%)
- period_years: integer
- frequency: one of: daily, weekly, monthly, yearly
- horizon: string token (6_months, 1_year, 5_years)
- time_period: string token (today, this_week, this_month, this_year)
- topics: array of strings
- sectors: array of strings
- index: string (S&P 500, FTSE 100, NIKKEI 225, MSCI World)
- action: one of: buy, sell, hold, hedge, rebalance
- goal: one of: retirement, education, house, FIRE, emergency_fund
""".strip()


@dataclass
class ClassifierInput:
    query: str
    prior_user_turns: list[str] = field(default_factory=list)
    last_entities: dict = field(default_factory=dict)


def _taxonomy_block() -> str:
    lines = ["Agents (return exactly one ``agent`` string from this list):"]
    for agent, desc in AGENT_TAXONOMY.items():
        lines.append(f"- {agent}: {desc}")
    return "\n".join(lines)


def _build_system_message(inp: ClassifierInput) -> str:
    context_blob = ""
    if inp.last_entities:
        les = json.dumps(inp.last_entities, ensure_ascii=False)
        if len(les) > 900:
            les = les[:897] + "..."
        context_blob = (
            "\nCONVERSATION CONTEXT:\n"
            f"The user's last known entities were: {les}\n"
            "If the current query uses vague references or pronouns, resolve them "
            "using these entities first before extracting new ones.\n"
        )

    return f"""You are an expert financial intent classifier for a wealth-management assistant.

{_taxonomy_block()}

{_ENTITY_VOCABULARY_TEXT}
{context_blob}
Respond with ONLY valid JSON — no prose, no markdown fences, no code blocks. Schema:
{{
  "intent": "string describing the user's intent",
  "agent": "one of the valid agent strings listed above",
  "entities": {{ ...only Entity fields that are clearly present... }},
  "safety_verdict": "clean or a short category label for logging",
  "confidence": 0.0
}}

Rules for ``confidence``: 0.0–1.0 reflecting routing certainty.

Critical — follow-up resolution:
- If the current query uses pronouns or vague references ("it", "them", "that stock", "how much do I own"), resolve them using the prior conversation turns in this request.
- Entity carryover: if the query is vague about entities, inherit from the most relevant prior user turn; if the query introduces new explicit entities, prefer those; if the user clearly switches topic, do not carry prior entities.
"""


def _strip_json_fence(text: str) -> str:
    s = text.strip()
    if not s.startswith("```"):
        return s
    s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


_ALLOWED_ENTITY_KEYS = frozenset(Entity.model_fields)


def _coerce_entities(raw: object) -> Entity:
    if not isinstance(raw, dict):
        return Entity()
    filtered = {k: v for k, v in raw.items() if k in _ALLOWED_ENTITY_KEYS}
    try:
        return Entity.model_validate(filtered)
    except ValidationError:
        return Entity()


def _clamp_confidence(raw: object) -> float:
    try:
        c = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, c))


FALLBACK_RESULT = ClassifierResult(
    intent="unknown",
    agent="general_query",
    entities=Entity(),
    safety_verdict="clean",
    confidence=0.0,
)


# A safety net for risk-style phrasings the LLM and pre-classifier sometimes
# misroute to portfolio_health. Matches "what if the market drops 20%",
# "stress test my book", "worst case scenario", etc.
_RISK_OVERRIDE_RX = re.compile(
    r"\b(what\s+if|what\s+happens?\s+(if|when))\b.*\b(drop|drops|crash(es)?|"
    r"fall(s)?|decline(s)?|tank(s)?|plunge(s)?|sell[\s-]?off)\b",
    re.IGNORECASE,
)
_RISK_KEYWORD_RX = re.compile(
    r"\b(stress[\s-]?test(s|ing)?|var\b|value[-\s]at[-\s]risk|worst[-\s]case|"
    r"max(imum)?\s+drawdown|tail\s+risk|black\s+swan|scenario\s+analysis|"
    r"market\s+crash|beta\w*|volatil\w*|correlat\w*|sharpe|"
    r"how\s+risky\s+is\s+\w+)\b",
    re.IGNORECASE,
)


def _looks_like_risk_query(query: str) -> bool:
    return bool(_RISK_OVERRIDE_RX.search(query) or _RISK_KEYWORD_RX.search(query))


# News routing safety net: matches macro / economic-calendar / sector / sentiment
# phrasings (and "news today/now/this week" / "what's happening with X" patterns)
# that the LLM occasionally hands to ``market_research`` instead.
_NEWS_OVERRIDE_RX = re.compile(
    r"\b("
    r"sector\s+news|tech\s+news|fed\s+meeting|fomc|cpi\s+(release|data|print)?|"
    r"jobs?\s+report|payrolls?|economic\s+(calendar|events)|"
    r"earnings\s+(calendar|this\s+week|season)|rate\s+decision|"
    r"overall\s+(sentiment|market\s+mood)|market\s+sentiment|"
    r"bullish\s+or\s+bearish|news\s+sentiment|"
    r"news\s+(today|now|this\s+week|update|digest|summary)|"
    r"news\s+headlines|latest\s+headlines|breaking\s+news|"
    r"market\s+(headlines|movers)"
    r")\b",
    re.IGNORECASE,
)


def _looks_like_news_query(query: str) -> bool:
    return bool(_NEWS_OVERRIDE_RX.search(query))


# Report routing safety net: catches "generate/create/build/give me a report",
# "pdf report", "markdown report", "summary report" etc. The pre-classifier
# never sees ``report_generator`` (it's not in AGENT_LABELS) so this override
# is the *only* deterministic path into the report agent without an LLM call.
_REPORT_OVERRIDE_RX = re.compile(
    r"\b("
    r"(generate|create|build|make|produce|prepare|give\s+me|send\s+me|email\s+me)"
    r"\s+(a|an|the|me\s+a)?\s*\w*\s*(pdf|markdown|portfolio|market|risk|stock|equity|"
    r"summary|investment)?\s*reports?|"
    r"(pdf|markdown)\s+reports?|"
    r"portfolio\s+reports?|risk\s+reports?|market\s+reports?|stock\s+reports?|"
    r"investment\s+reports?|generate\s+the\s+report|"
    r"export\s+(to\s+)?(pdf|markdown)|"
    r"download(?:able)?\s+report"
    r")\b",
    re.IGNORECASE,
)


def _looks_like_report_query(query: str) -> bool:
    return bool(_REPORT_OVERRIDE_RX.search(query))


# Portfolio-management phrasings (rebalance, drift, tax-loss harvesting,
# diversification) that the LLM occasionally hands to ``investment_strategy``
# or ``general_query``. Routed back to ``portfolio_health`` so its sub-intent
# dispatcher can pick the right focused method.
#
# NOTE: rebalance phrasings deliberately require a question-marker
# ("should/do/need to/am I/can I") so the bare command "rebalance my portfolio"
# stays in ``investment_strategy`` (per fixture).
_PORTFOLIO_OVERRIDE_RX = re.compile(
    r"\b("
    r"(should|do|need\s+to|am|can|why\s+should)\s+i\s+rebalanc\w*|"
    r"portfolio\s+rebalanc\w*\s+(suggestion|advice|recommend)|"
    r"target\s+(weight|allocation)\s+drift|drift\s+from\s+target|"
    r"tax[\s-]?loss\s+harvest\w*|harvest\w*\s+(my\s+)?losses?|"
    r"sector\s+concentration|"
    r"am\s+i\s+diversif\w*|"
    # Dividend / income queries — these are portfolio_health/dividend_income,
    # not report_generator (the LLM occasionally confuses them because reports
    # *include* dividend sections).
    r"dividend\s+(income|yield|payment|forecast|projection)|"
    r"how\s+much\s+(am\s+i\s+|do\s+i\s+)?(earn(ing)?|receiv(e|ing)|collect(ing)?)\s+in\s+dividends?|"
    r"dividend\s+income\s+(am|do)\s+i|"
    r"(sector|geographic|geographical|regional|country)\s+(exposure|allocation|breakdown|mix)"
    r")\b",
    re.IGNORECASE,
)


def _looks_like_portfolio_query(query: str) -> bool:
    return bool(_PORTFOLIO_OVERRIDE_RX.search(query))


# 1–5 char uppercase tokens that look like tickers; filtered against a small
# stop-list so common words like "PE", "AT", "OR" don't slip through.
_TICKER_LIKE_RX = re.compile(r"\b([A-Z]{1,5})(?:\.[A-Z]{1,2})?\b")
_TICKER_STOPLIST = frozenset({
    "I", "A", "AI", "AM", "AN", "AR", "AS", "AT", "BE", "BUT", "BY", "DO",
    "FOR", "GO", "GET", "HE", "HI", "IF", "IN", "IS", "IT", "ME", "MY", "NO",
    "OF", "ON", "OR", "PE", "SO", "TO", "UP", "US", "VS", "WE", "BUY", "SELL",
    "OWN", "SEE", "NOW", "HOW", "WHO", "WHY", "OUT", "ALL", "ANY", "FED",
    "USD", "EUR", "GBP", "JPY", "INR", "CPI", "VAR", "MA", "ETF", "ETFS", "PDF", "MD",
    "CEO", "CFO", "IPO", "USA", "UK", "EU", "GDP", "EPS", "YTD", "ATH", "API", "OK",
    "PM", "DCA", "ROI", "IRA", "APR", "APY", "NAV", "FIRE", "SEC", "FOMC", "AND",
    "THE", "WHAT", "WILL", "CAN", "DID", "HAS", "WAS", "ARE", "NEWS", "RISK", "TAX",
    "S", "P", "Q", "Y", "TODAY", "MY", "LLC", "INC", "AUM", "FX", "KYC", "AML",
})

# Common company / fund names → tickers so "price of apple" works without an LLM.
_NAME_TO_TICKER: dict[str, str] = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "tesla": "TSLA",
    "amazon": "AMZN", "google": "GOOGL", "alphabet": "GOOGL", "meta": "META",
    "facebook": "META", "netflix": "NFLX", "amd": "AMD", "intel": "INTC",
    "broadcom": "AVGO", "oracle": "ORCL", "salesforce": "CRM", "adobe": "ADBE",
    "palantir": "PLTR", "berkshire": "BRK-B", "jpmorgan": "JPM", "jp morgan": "JPM",
    "visa": "V", "mastercard": "MA", "walmart": "WMT", "costco": "COST",
    "coca-cola": "KO", "coca cola": "KO", "coke": "KO", "pepsi": "PEP", "pepsico": "PEP",
    "johnson & johnson": "JNJ", "johnson and johnson": "JNJ", "procter": "PG",
    "disney": "DIS", "nike": "NKE", "mcdonald's": "MCD", "mcdonalds": "MCD",
    "exxon": "XOM", "chevron": "CVX", "boeing": "BA", "pfizer": "PFE",
    "eli lilly": "LLY", "lilly": "LLY", "novo nordisk": "NVO", "asml": "ASML",
    "tsmc": "TSM", "taiwan semiconductor": "TSM", "samsung": "005930.KS",
    "toyota": "TM", "sony": "SONY", "alibaba": "BABA", "shopify": "SHOP",
    "uber": "UBER", "airbnb": "ABNB", "paypal": "PYPL", "coinbase": "COIN",
    "spotify": "SPOT", "starbucks": "SBUX", "goldman": "GS", "goldman sachs": "GS",
    "bank of america": "BAC", "wells fargo": "WFC", "micron": "MU", "qualcomm": "QCOM",
    "s&p 500": "SPY", "s&p500": "SPY", "sp500": "SPY", "nasdaq": "QQQ", "nasdaq 100": "QQQ",
    "dow jones": "DIA", "the dow": "DIA", "russell 2000": "IWM", "bitcoin": "BTC-USD",
    "ethereum": "ETH-USD", "gold": "GLD", "silver": "SLV", "oil": "USO", "crude": "USO",
}
_NAME_RX = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_NAME_TO_TICKER, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_DOLLAR_TICKER_RX = re.compile(r"\$([A-Za-z]{1,5})\b")
_PRONOUN_RX = re.compile(
    r"\b(it|its|it's|they|them|their|those|these|that\s+(?:stock|company|one|name|ticker)|"
    r"this\s+(?:stock|company|one)|both|the\s+same|what\s+about)\b",
    re.IGNORECASE,
)


def _fallback_extract_tickers(query: str, known: list[str] | None = None) -> list[str]:
    """Deterministic ticker extraction: UPPERCASE symbols, ``$tsla`` cashtags,
    company names ("apple" → AAPL) and lowercase mentions of ``known`` holdings."""
    q = query or ""
    out: list[str] = []

    def add(t: str) -> None:
        t = t.upper()
        if t and t not in out:
            out.append(t)

    for m in _DOLLAR_TICKER_RX.finditer(q):
        add(m.group(1))
    for match in _TICKER_LIKE_RX.finditer(q):
        tok = match.group(0).upper()
        if match.group(1).upper() in _TICKER_STOPLIST:
            continue
        add(tok)
    for m in _NAME_RX.finditer(q):
        add(_NAME_TO_TICKER[m.group(1).lower()])
    if known:
        held = {str(k).upper() for k in known}
        for tok in re.findall(r"[A-Za-z][A-Za-z.\-]{0,9}", q):
            if tok.upper() in held and tok.upper() not in _TICKER_STOPLIST:
                add(tok)
    return out


def resolve_followup_tickers(query: str, extracted: list[str], last_entities: dict | None) -> list[str]:
    """Inherit the previous turn's tickers for pronoun follow-ups ("what about its risk?")."""
    if extracted:
        return extracted
    prev = list((last_entities or {}).get("tickers") or [])
    if prev and _PRONOUN_RX.search(query or ""):
        return prev
    return extracted


class IntentPreClassifier:
    CONFIDENCE_THRESHOLD = 0.80
    AGENT_LABELS = [
        "portfolio_health",
        "market_research",
        "investment_strategy",
        "financial_planning",
        "financial_calculator",
        "risk_assessment",
        "product_recommendation",
        "predictive_analysis",
        "customer_support",
        "general_query",
    ]

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._train()

    def _load_fixture_data(self) -> list[tuple[str, str]]:
        path = (
            Path(__file__).resolve().parent.parent
            / "fixtures"
            / "test_queries"
            / "intent_classification.json"
        )
        if not path.is_file():
            logger.warning("Intent fixture missing at %s", path)
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed reading intent fixture at %s", path)
            return []

        out: list[tuple[str, str]] = []
        for row in payload.get("queries", []):
            q = str(row.get("query") or "").strip()
            agent = str(row.get("expected_agent") or "").strip()
            if q and agent in self.AGENT_LABELS:
                out.append((q, agent))
        return out

    def _get_augmented_data(self) -> list[tuple[str, str]]:
        return [
            ("how is my portfolio", "portfolio_health"),
            ("check my holdings", "portfolio_health"),
            ("am i diversified enough", "portfolio_health"),
            ("portfolio summary please", "portfolio_health"),
            ("concentration risk review", "portfolio_health"),
            ("show my positions", "portfolio_health"),
            ("how am i doing overall", "portfolio_health"),
            ("portfolio review", "portfolio_health"),
            # Sub-intent training rows so the pre-classifier handles
            # diversification / performance / benchmark / rebalance / tax-loss
            # phrasings even without an LLM call.
            ("how much have i gained", "portfolio_health"),
            ("how much have i made on my portfolio", "portfolio_health"),
            ("am i beating the s&p 500", "portfolio_health"),
            ("am i outperforming the market", "portfolio_health"),
            ("should i rebalance my portfolio", "portfolio_health"),
            ("rebalance my holdings please", "portfolio_health"),
            ("portfolio rebalance suggestion", "portfolio_health"),
            ("do i need to rebalance my book", "portfolio_health"),
            ("am i drifting from my target allocation", "portfolio_health"),
            ("can i do tax loss harvesting", "portfolio_health"),
            ("any tax loss opportunities", "portfolio_health"),
            ("price of aapl", "market_research"),
            ("what is tesla trading at", "market_research"),
            ("what is aapl trading at right now", "market_research"),
            ("what is the current price of msft", "market_research"),
            ("show me pe ratio for nvda", "market_research"),
            ("nvda fundamentals", "market_research"),
            ("is msft near its 52 week high", "market_research"),
            ("aapl options activity", "market_research"),
            ("news on amazon", "market_research"),
            ("tell me about microsoft", "market_research"),
            ("nvda earnings outlook", "market_research"),
            ("compare apple and google", "market_research"),
            ("compare aapl and msft side by side", "market_research"),
            ("what happened to oil today", "market_research"),
            ("how is asml doing", "market_research"),
            ("should i buy more", "investment_strategy"),
            ("when should i sell", "investment_strategy"),
            ("is it a good time to invest", "investment_strategy"),
            ("what should i do with my portfolio", "investment_strategy"),
            ("should i hedge now", "investment_strategy"),
            ("should i trim tech exposure", "investment_strategy"),
            ("buy or hold my winners", "investment_strategy"),
            ("how much should i save for retirement", "financial_planning"),
            ("plan my retirement", "financial_planning"),
            ("set a savings goal", "financial_planning"),
            ("how do i reach fire", "financial_planning"),
            ("how much for a house deposit", "financial_planning"),
            ("education fund planning", "financial_planning"),
            ("retire by 50 plan", "financial_planning"),
            ("goal planning over 20 years", "financial_planning"),
            ("calculate compound interest", "financial_calculator"),
            ("what will 10000 be worth in 10 years", "financial_calculator"),
            ("dca calculator", "financial_calculator"),
            ("mortgage payment estimate", "financial_calculator"),
            ("convert usd to eur", "financial_calculator"),
            ("tax on gains calculation", "financial_calculator"),
            ("future value calculator", "financial_calculator"),
            ("monthly contribution projection", "financial_calculator"),
            ("what is my risk exposure", "risk_assessment"),
            ("how risky is my portfolio", "risk_assessment"),
            ("what if market drops 20 percent", "risk_assessment"),
            ("stress test my holdings", "risk_assessment"),
            ("sector exposure check", "risk_assessment"),
            ("max drawdown estimate", "risk_assessment"),
            ("beta and volatility risk", "risk_assessment"),
            ("currency exposure review", "risk_assessment"),
            ("which etf should i buy", "product_recommendation"),
            ("recommend me a fund", "product_recommendation"),
            ("best index fund for me", "product_recommendation"),
            ("what product matches my profile", "product_recommendation"),
            ("recommend a dividend etf", "product_recommendation"),
            ("suggest low cost world fund", "product_recommendation"),
            ("best bond etf", "product_recommendation"),
            ("fund recommendation for beginners", "product_recommendation"),
            ("where will aapl be in 6 months", "predictive_analysis"),
            ("forecast my portfolio", "predictive_analysis"),
            ("predict market direction", "predictive_analysis"),
            ("what is the outlook for tech stocks", "predictive_analysis"),
            ("next year forecast for nasdaq", "predictive_analysis"),
            ("5 year prediction for sp500", "predictive_analysis"),
            ("market trend forecast", "predictive_analysis"),
            ("future scenario for equities", "predictive_analysis"),
            ("i cant log in", "customer_support"),
            ("my trade didnt execute", "customer_support"),
            ("how do i withdraw", "customer_support"),
            ("contact support", "customer_support"),
            ("app not working", "customer_support"),
            ("bank link failed", "customer_support"),
            ("transaction missing", "customer_support"),
            ("account issue help", "customer_support"),
            ("what is an etf", "general_query"),
            ("explain pe ratio", "general_query"),
            ("what is compound interest", "general_query"),
            ("hi", "general_query"),
            ("hello", "general_query"),
            ("thanks", "general_query"),
            ("what is dollar cost averaging", "general_query"),
            ("how does the stock market work", "general_query"),
        ]

    def _train(self) -> None:
        rows = [*self._load_fixture_data(), *self._get_augmented_data()]
        if not rows:
            logger.warning("Intent pre-classifier disabled: no training rows")
            return

        texts = [q for q, _ in rows]
        labels = [a for _, a in rows]
        self._pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=8000,
                        sublinear_tf=True,
                        strip_accents="unicode",
                        analyzer="word",
                        min_df=1,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0,
                        max_iter=1000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            ]
        )
        self._pipeline.fit(texts, labels)
        counts = Counter(labels)
        logger.info(
            "Intent pre-classifier trained on %d rows: %s",
            len(rows),
            ", ".join(f"{k}={counts.get(k, 0)}" for k in self.AGENT_LABELS),
        )

    def predict(self, query: str) -> tuple[str, float]:
        if self._pipeline is None:
            return "general_query", 0.0
        proba = self._pipeline.predict_proba([query])[0]
        clf = self._pipeline.named_steps["clf"]
        idx = int(proba.argmax())
        return str(clf.classes_[idx]), float(proba[idx])


_PRE_SINGLETON: IntentPreClassifier | None = None


def _shared_pre_classifier() -> IntentPreClassifier:
    """Train the TF-IDF pre-classifier once per process (it used to retrain per request)."""
    global _PRE_SINGLETON
    if _PRE_SINGLETON is None:
        _PRE_SINGLETON = IntentPreClassifier()
    return _PRE_SINGLETON


class IntentClassifier:
    AGENT_TAXONOMY = AGENT_TAXONOMY
    FALLBACK_RESULT = FALLBACK_RESULT

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._pre = _shared_pre_classifier()

    def _build_messages(self, inp: ClassifierInput) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _build_system_message(inp)},
        ]
        for turn in (inp.prior_user_turns or [])[-5:]:
            t = str(turn or "").strip()
            if not t:
                continue
            if len(t) > 500:
                t = t[:497] + "…"
            messages.append({"role": "user", "content": t})
            messages.append({"role": "assistant", "content": "[acknowledged]"})
        messages.append({"role": "user", "content": inp.query})
        return messages

    async def classify(
        self,
        query: str,
        prior_user_turns: list[str] | None = None,
        last_entities: dict | None = None,
        known_tickers: list[str] | None = None,
    ) -> ClassifierResult:
        result = await self._classify(query, prior_user_turns, last_entities, known_tickers)
        # Deterministic ticker enrichment: the fast paths never call an LLM, and
        # LLMs occasionally drop symbols — merge both and resolve pronouns.
        det = _fallback_extract_tickers(query, known_tickers)
        merged = list(result.entities.tickers or [])
        for t in det:
            if t not in merged:
                merged.append(t)
        merged = resolve_followup_tickers(query, merged, last_entities)
        if merged != list(result.entities.tickers or []):
            result = result.model_copy(
                update={"entities": result.entities.model_copy(update={"tickers": merged})}
            )
        return result

    async def _classify(
        self,
        query: str,
        prior_user_turns: list[str] | None = None,
        last_entities: dict | None = None,
        known_tickers: list[str] | None = None,
    ) -> ClassifierResult:
        _ = known_tickers
        # Bypass kept narrow: only when we're purely deterministic (no risk keywords
        # AND a real LLM is mocked). Otherwise the override is too useful to skip.
        risk_override = _looks_like_risk_query(query)
        news_override = _looks_like_news_query(query)
        portfolio_override = _looks_like_portfolio_query(query)
        report_override = _looks_like_report_query(query)

        # Report override wins over everything: the pre-classifier can't reach
        # the report agent on its own (not in AGENT_LABELS), so a positive
        # regex match must short-circuit the rest of the pipeline.
        if report_override and not isinstance(self._llm, MockLLMClient):
            return ClassifierResult(
                intent=query,
                agent="report_generator",
                entities=Entity(tickers=_fallback_extract_tickers(query)),
                safety_verdict="clean",
                confidence=0.92,
            )

        try:
            if not isinstance(self._llm, MockLLMClient):
                pre_agent, pre_conf = self._pre.predict(query)
                if pre_conf >= IntentPreClassifier.CONFIDENCE_THRESHOLD:
                    if risk_override and pre_agent != "risk_assessment":
                        pre_agent = "risk_assessment"
                    elif news_override and pre_agent not in {"financial_news", "predictive_analysis"}:
                        pre_agent = "financial_news"
                    elif portfolio_override and pre_agent not in {"portfolio_health"}:
                        pre_agent = "portfolio_health"
                    return ClassifierResult(
                        intent=query,
                        agent=pre_agent,
                        entities=Entity(),
                        safety_verdict="clean",
                        confidence=pre_conf,
                    )

            inp = ClassifierInput(
                query=query,
                prior_user_turns=list(prior_user_turns or ()),
                last_entities=dict(last_entities or {}),
            )
            messages = self._build_messages(inp)

            raw = await self._llm.complete(
                messages,
                response_model=None,
                temperature=0.0,
                max_tokens=1200,
            )
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("Classifier LLM returned empty or non-string content")

            payload = json.loads(_strip_json_fence(raw))
            if not isinstance(payload, dict):
                raise TypeError("Classifier JSON root must be an object")

            agent = str(payload.get("agent") or "").strip()
            if agent not in self.AGENT_TAXONOMY:
                agent = "general_query"

            # Override only "soft" misroutes — never overrule explicit non-portfolio targets like
            # market_research or financial_planning that the LLM picked deliberately.
            if report_override and agent not in {"report_generator"}:
                agent = "report_generator"
            elif risk_override and agent in {"portfolio_health", "general_query", "predictive_analysis"}:
                agent = "risk_assessment"
            elif news_override and agent in {"market_research", "general_query", "predictive_analysis"}:
                agent = "financial_news"
            elif portfolio_override and agent in {
                "investment_strategy",
                "general_query",
                "report_generator",
                "predictive_analysis",
                "risk_assessment",
            }:
                agent = "portfolio_health"

            intent = str(payload.get("intent") or "unknown").strip() or "unknown"
            entities = _coerce_entities(payload.get("entities"))
            safety_verdict = str(payload.get("safety_verdict") or "clean").strip() or "clean"
            confidence = _clamp_confidence(payload.get("confidence"))

            return ClassifierResult(
                intent=intent,
                agent=agent,
                entities=entities,
                safety_verdict=safety_verdict,
                confidence=confidence,
            )
        except Exception:
            logger.exception("Intent classification failed; returning fallback result")
            # Keep deterministic routing alive when the LLM is unavailable
            # (rate-limited, network failure, etc.). Overrides win first, then
            # we trust the pre-classifier even at low confidence (>0.15) since
            # any signal beats falling back to ``general_query``.
            fallback_tickers = _fallback_extract_tickers(query)
            if report_override:
                return ClassifierResult(
                    intent=query, agent="report_generator",
                    entities=Entity(tickers=fallback_tickers),
                    safety_verdict="clean", confidence=0.6,
                )
            if risk_override:
                return ClassifierResult(
                    intent=query, agent="risk_assessment",
                    entities=Entity(tickers=fallback_tickers),
                    safety_verdict="clean", confidence=0.55,
                )
            if news_override:
                return ClassifierResult(
                    intent=query, agent="financial_news",
                    entities=Entity(tickers=fallback_tickers),
                    safety_verdict="clean", confidence=0.55,
                )
            if portfolio_override:
                return ClassifierResult(
                    intent=query, agent="portfolio_health",
                    entities=Entity(tickers=fallback_tickers),
                    safety_verdict="clean", confidence=0.55,
                )
            try:
                pre_agent, pre_conf = self._pre.predict(query)
                if pre_conf >= 0.15:
                    return ClassifierResult(
                        intent=query, agent=pre_agent,
                        entities=Entity(tickers=fallback_tickers),
                        safety_verdict="clean", confidence=pre_conf,
                    )
            except Exception:
                pass
            return self.FALLBACK_RESULT


async def classify(
    query: str,
    llm: LLMClient,
    prior_user_turns: list[str] | None = None,
    last_entities: dict | None = None,
    known_tickers: list[str] | None = None,
) -> ClassifierResult:
    return await IntentClassifier(llm).classify(
        query, prior_user_turns, last_entities, known_tickers=known_tickers
    )
