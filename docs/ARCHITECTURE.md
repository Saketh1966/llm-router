# System Architecture — LLMRouter

## High-Level Request Lifecycle

Every `POST /v1/chat/completions` request traverses an instrumented pipeline where each stage emits a timed span into the request trace:

1. **Auth & Tenant Context (`auth.py`)**: Resolves the `Authorization: Bearer <key>` (or default local demo key when auth is optional) to a tenant policy containing RPM/TPM limits and daily/monthly USD budget caps.
2. **Rate Limiter (`rate_limiter.py`)**: Evaluates dual token buckets (Requests-Per-Minute and estimated Tokens-Per-Minute). Rejects excess traffic with HTTP `429` and standard `Retry-After` / `X-RateLimit-*` headers.
3. **Budget Guard (`budget.py`)**: Checks accumulated spend for the tenant against configured hard limits. Rejects over-budget calls with HTTP `402` and flags soft warnings above 80% utilization.
4. **PII Redaction (`pii.py`)**: Scans message payloads for emails, phone numbers, US SSNs, Luhn-validated credit card numbers, IPv4 addresses, and secret tokens (`sk-...`, `ghp_...`, JWTs). Replaces matches with deterministic placeholders (`[REDACTED_EMAIL_1]`) and records entity counts without storing raw PII.
5. **Semantic Cache (`semantic_cache.py`)**:
   - **L1 Exact Lookup**: SHA-256 hash of `(routing_mode, normalized_messages, temperature<=0.2)` for O(1) microsecond hits.
   - **L2 Vector Similarity**: Projects prompt text into a normalized 384-dimensional local hashed n-gram embedding (or configured embedding endpoint) and computes cosine similarity against unexpired entries (`threshold >= 0.92`).
6. **Intelligent Router (`routing.py`)**:
   - Extracts prompt features (token count, code/AST markers, math/reasoning cues, JSON/tool constraints) to estimate complexity $q_{\text{req}} \in [0, 1]$.
   - Filters candidate models by health (`circuit_breaker != OPEN`), context window fit, and capability requirements.
   - Scores eligible candidates according to strategy (`cost`, `latency`, `quality`, `balanced`/`auto`) using live EWMA latency $L_m$, price $C_m$, and capability tier $Q_m$.
7. **Resilient Dispatcher (`resilience.py` + `providers.py`)**:
   - Executes the primary model with per-attempt timeout and jittered exponential backoff for transient errors (`429`, `500`, `502`, `503`, timeouts).
   - Updates the provider's circuit breaker state machine (`CLOSED` -> `OPEN` -> `HALF_OPEN`) and automatically cascades to the next ranked fallback candidate on failure.
8. **Accounting & Telemetry (`telemetry.py` + `storage.py`)**:
   - Computes exact prompt/completion token counts (`tiktoken` fallback to heuristic), calculates USD cost, updates tenant spend and EWMA latency, stores trace spans in SQLite/SQLAlchemy, and increments Prometheus counters/histograms.

## Module Layout

```text
llm-router/
├── llm_router/
│   ├── __init__.py
│   ├── config.py           # Pydantic settings & YAML provider loader
│   ├── models.py           # OpenAI-compatible & gateway API schemas
│   ├── storage.py          # SQLite/SQLAlchemy persistence (traces, budgets, benchmarks)
│   ├── tokenizer.py        # tiktoken-backed token & cost estimator
│   ├── pii.py              # Luhn + regex PII detection & redaction
│   ├── rate_limiter.py     # Async token-bucket RPM & TPM limiter
│   ├── budget.py           # Tenant USD budget enforcement & spend tracking
│   ├── semantic_cache.py   # L1 exact + L2 cosine semantic cache
│   ├── resilience.py       # Circuit breaker state machine & jittered backoff
│   ├── routing.py          # Complexity extractor & multi-objective model scorer
│   ├── providers.py        # OpenAI-compat, Anthropic, Ollama & OfflineSim adapters
│   ├── telemetry.py        # Trace collector & Prometheus exporter
│   ├── gateway.py          # Orchestrates the full instrumented pipeline
│   └── main.py             # FastAPI application, endpoints & static SPA mount
├── frontend/               # React + TypeScript + Vite observability dashboard
├── configs/providers.yaml  # Default provider & pricing catalog
├── benchmarks/             # Reproducible overhead, cache & failover benchmarks
├── tests/                  # Unit, integration, API, resilience & security tests
└── docs/                   # PRD, Architecture & Interview Guide
```

## Design Trade-offs
- **SQLite (WAL mode) default vs. mandatory Postgres/Redis**: Zero-setup local execution with SQLAlchemy makes onboarding instant while keeping the storage interface cleanly swappable for Postgres/Redis in multi-replica deployments.
- **Local deterministic hashed n-gram embeddings vs. mandatory neural embedding server**: Ensures semantic caching runs sub-millisecond on CPU with zero external API keys or large model downloads, while allowing drop-in replacement with OpenAI/Ollama `/v1/embeddings`.
- **In-process token buckets & circuit breakers**: Eliminates network hop latency (~0.1ms overhead) for single-node gateways; multi-node clusters would move state to Redis Lua scripts.
