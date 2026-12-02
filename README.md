---
title: FinSight
emoji: 📈
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: true
---

# Finsight AI: multi-agent financial intelligence

Finsight is a FastAPI service with a web UI. You ask one question in plain English ("How is my portfolio doing?", "What if the market drops 25%?", "Price a 30-day AAPL call at 360"). It answers with a short streamed explanation, and below it the live figures, charts and tables the explanation is based on.

> **Live demo:** [Hugging Face Space](https://huggingface.co/spaces/ashrithr07/finsight)

Live market data comes from Yahoo Finance and news from web search.

**The LLM never computes numbers.** It classifies the question, picks a calculator, and explains results that deterministic code has already computed, so every figure in an answer can be traced to the data panel below it.

---

## How a question is answered

```
POST /chat ─► safety guard ─► classifier ─► orchestrator ─► synthesis ─► SSE stream
              (regex + ML)    (fast LLM)    (parallel        (strong LLM,
                                             agents, numpy)   grounded digest)
```

1. **Safety guard** ([src/safety.py](src/safety.py)). A high-precision regex prefilter plus a TF-IDF + logistic-regression model block these requests:
   - insider trading
   - market manipulation
   - money laundering
   - sanctions evasion
   - guaranteed-return demands
   - fraud and account takeover

   Educational and protective questions ("what is insider trading?", "how do scammers steal identities?") are allowed. A regression suite guards against false positives.

2. **Classifier** ([src/classifier.py](src/classifier.py)). Uses the fast model and resolves follow-ups ("what about Microsoft?" → MSFT, "compare them") from session context. Returns an agent, entities (tickers, amounts, rates, periods) and a confidence score.

3. **Orchestrator** ([src/orchestrator.py](src/orchestrator.py)). Runs the relevant agents concurrently with `asyncio.gather`. Each one is deterministic yfinance/numpy code:

   | Agent | What it computes |
   |---|---|
   | `portfolio_health` | Value, return on cost, CAGR, benchmark alpha over the same holding period, concentration, sector / geography / dividends, rebalance trades, tax-loss candidates |
   | `risk_analysis` | Historical VaR (95/99), beta vs SPY, volatility, Sharpe, max drawdown, correlations, and stress tests scaled by a Blume-adjusted beta |
   | `market_research` | Quotes, 52-week range, fundamentals, technical levels, options activity, multi-ticker comparison. Pence and cents listings are converted to major units |
   | `news` | Ticker, market, sector and macro headlines with keyword sentiment |
   | `advisor` | Financial calculators (compound growth, DCA, mortgage/loan, retirement, Black-Scholes). The LLM only plans which tool to run and with what arguments; a regex planner takes over when the LLM is unavailable. Options are priced off the live underlying |
   | `report_generator` | Portfolio / risk / market / comparison reports as **PDF or Markdown**, with an LLM-written executive summary |

4. **Synthesis** ([src/synthesis.py](src/synthesis.py)). Builds a compact digest of the computed results and has the strong model stream a short analyst-style answer that may only cite numbers from that digest. If the LLM is unavailable or rate-limited, a deterministic summary is produced from the same digest instead, so the user always gets an answer.

### SSE contract (`POST /chat`)

```
progress*  →  meta  →  result  →  delta*  →  done
```

| Event | Payload |
|---|---|
| `progress` | `{stage, label}`, a pipeline step for the UI |
| `meta` | `{agent, intent, confidence, entities, models}`; blocked queries send `{blocked: true, category}` instead |
| `result` | Full `AgentResponse` JSON (the structured data behind the cards) |
| `delta` | JSON-encoded string chunk of the narrative, so whitespace and newlines are preserved |
| `done` | `{timings_ms: {safety, classify, agents, synthesis, total}}` |
| `error` | Error message; the stream then ends |

---

## Models

Groq is the default provider, with two tiers that each have their own rate-limit budget:

| Tier | Default | Used for |
|---|---|---|
| fast | `openai/gpt-oss-20b` | Intent classification, calculator planning |
| strong | `openai/gpt-oss-120b` | Streamed narrative, report executive summaries |

- **Fail-over.** On a 429 the client switches immediately to the other model. If both are limited, it waits once for up to `GROQ_MAX_RATE_WAIT_S` before falling back to the deterministic summary.
- **Retired model ids** (such as `llama-3.3-70b-versatile`) are ignored with a warning.
- **Provider precedence:** `GROQ_API_KEY` → `OPENAI_API_KEY` → offline mode. Offline mode needs no key; every endpoint works and narratives are deterministic.

> **Free-tier note:** Groq's free tier allows about 8K tokens per minute per model. One chat turn uses roughly 3–5K tokens, so sustained traffic needs a paid Groq tier.

---

## Quick start

```bash
git clone https://github.com/ashrith-07/finsight.git
cd finsight
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # optional: add GROQ_API_KEY for live AI narratives
uvicorn src.main:app --reload
```

Open <http://localhost:8000>.

**Docker / Hugging Face Spaces:** `docker build -t finsight . && docker run -p 7860:7860 --env GROQ_API_KEY=... finsight`

### The web UI

The UI ([frontend/](frontend/)) is plain HTML, CSS and JS with no build step.

- **Layout**
  - Sidebar with an investor-profile picker: five sample profiles or your own custom JSON.
  - A holdings summary in the sidebar, and live service status.
- **Streaming answers**
  - Step-by-step progress while the agents run.
  - A Stop button.
  - Copy and regenerate actions on each answer.
- **Tabbed result cards**
  - Overview, Holdings, Allocation, Risk (including stress-scenario bars), Quotes with the 52-week range, News with a sentiment bar, Calculation with a projection chart, and Report download.
  - Charts have tooltips and a crosshair.
- **Design**
  - Light and dark themes.
  - Responsive down to phone widths.
  - Keyboard accessible, and no `innerHTML` for untrusted text.

---

## API

Every endpoint is also listed at `GET /docs` (OpenAPI) and `GET /docs-custom`.

| Area | Endpoints |
|---|---|
| Chat | `POST /chat` (SSE), `POST /session/{id}/reset` |
| Portfolio | `POST /portfolio/{health, concentration, performance, benchmark, rebalance, tax-loss, sector-exposure, dividends}` with body `{user, query?}` |
| Market | `POST /market/{snapshot, fundamentals, technical, compare, options, screen}` with body `{tickers}` |
| Risk | `POST /risk/{full, var, stress-test, correlation, volatility}` with body `{user, query?}`; `query` may contain a scenario such as "drops 25%" |
| News | `POST /news/{tickers, market, sentiment, economic-calendar, sector}` |
| Calculators | `POST /calculate/{compound-interest, dca, retirement, options-price, loan}`; invalid input returns 400 |
| Reports | `POST /report/{portfolio, market, risk}` with `format: "pdf" \| "markdown"`; `GET /api/reports`, `DELETE /api/reports/{file}` |
| System | `GET /health`, `/status` (LLM mode and data sources), `/ready`, `/metrics`, `/agents`, `/users` |

A user profile looks like this:

```json
{
  "name": "Alex Chen", "age": 28, "risk_profile": "aggressive", "base_currency": "USD",
  "positions": [{"ticker": "AAPL", "quantity": 120, "avg_cost": 145.3, "currency": "USD", "purchased_at": "2022-03-15"}],
  "preferences": {"preferred_benchmark": "S&P 500"}
}
```

`purchased_at` is needed for the "same period" benchmark comparison. Without it, the comparison is reported as unavailable rather than estimated.

---

## Configuration

All variables are optional; see [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Enables live LLM features |
| `GROQ_MODEL` / `GROQ_STRONG_MODEL` | `openai/gpt-oss-20b` / `openai/gpt-oss-120b` | Fast and strong tiers |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for the gpt-oss models |
| `GROQ_MAX_RATE_WAIT_S` | `4` | Longest wait for a rate-limit window when all models are limited |
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_STRONG_MODEL` | — | Alternative provider |
| `PIPELINE_TIMEOUT` | `75` | Seconds per `/chat` request |
| `FINSIGHT_AGENT_REACT` / `FINSIGHT_USE_AGNO_TEAM` | `0` | Opt-in Agno tool-calling loops / coordinate-mode Team (token-heavy) |
| `YFINANCE_MIN_INTERVAL_S` | `0.25` | Yahoo request spacing |
| `PRICE_CACHE_TTL_S` / `NEWS_CACHE_TTL_S` | `120` / `300` | Data caches |
| `DATA_DIR`, `REPORTS_DIR`, `REPORT_RETENTION_HOURS`, `REPORT_MAX_TOTAL_MB`, `REPORT_MAX_FILES` | — | Report storage and retention |
| `CORS_ORIGINS` | same-origin | Comma-separated allowed origins |

---

## Tests

```bash
pytest -q        # 87 tests, ~10 s, no API key or network needed
```

| File | Covers |
|---|---|
| `test_api.py` | SSE event order, blocked queries, validation, session reset, calculators, static assets |
| `test_domain_logic.py` | Calculator maths, stress tests and adjusted beta, advisor planning, digest and fallback narrative, ticker extraction, report rendering |
| `test_regressions.py` | Safety false positives, report-request detection, option routing, number parsing, risk sub-intent routing, placeholder-free digests |
| `test_safety_pairs.py`, `test_classifier_routing.py` | Guard and router matrices |
| `test_llm_config.py` | Provider precedence, model tiers, retired-model handling |

---

## Design decisions

- **Deterministic numbers, LLM language.** Figures come from numpy over Yahoo prices; the model only explains them. This rules out hallucinated returns or VaR, and keeps each answer to about two model calls.
- **Grounded fallback everywhere.** Rate limits, timeouts and missing keys all degrade to a summary built from the same data, never to an error.
- **Honest gaps.** Missing data is reported as unavailable, not filled with defaults: a benchmark without purchase dates, an empty portfolio's risk, a ticker with no quote.
- **Parallel by default.** Agents and data prefetches run concurrently. Batched `yf.download`, short TTL caches and a request throttle keep cold answers at about 5–9 s and warm ones at about 2 s.
- **Agno is opt-in.** The Agno Team and per-agent tool loops are still available behind flags, but the default path does not need them.

## Repository layout

| Path | Role |
|---|---|
| `src/main.py` | FastAPI app, `/chat` SSE pipeline, REST endpoints, metrics |
| `src/orchestrator.py`, `src/router.py` | Intent → agent routing, parallel execution, report flow |
| `src/synthesis.py` | Digest builder, grounded narrative prompts, deterministic fallback |
| `src/agents/` | Portfolio, risk, market, news, advisor and report agents |
| `src/mcp/` | Tool servers: yfinance, calculators, portfolio analytics, web search, reports |
| `src/llm/` | Groq / OpenAI / mock clients, model tiers and fail-over |
| `src/safety.py`, `src/classifier.py` | Compliance guard and intent classifier |
| `src/fx.py`, `src/market_units.py` | FX conversion and minor-unit (pence/cents) normalisation |
| `frontend/` | Web UI (`index.html`, `assets/app.css`, `assets/app.js`) |
| `fixtures/` | Sample investor profiles and labelled queries |
| `tests/` | pytest suite |

---

*Finsight provides information and education, not personalised investment advice.*
