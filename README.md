<p align="center">
  <img src="assets/banner.svg" alt="LLMRouter Banner" width="100%" />
</p>

<h1 align="center">LLMRouter</h1>

<p align="center">
  <strong>Self-hosted, OpenAI-compatible AI Model Gateway with multi-objective intelligent routing, local two-tier semantic caching, circuit breakers, PII redaction, and a real-time observability console.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React-18%20%2B%20TypeScript-3178C6?logo=react&logoColor=white" alt="React TypeScript" />
  <img src="https://img.shields.io/badge/Tests-11%2F11%20Passing-22c55e" alt="Tests Passing" />
  <img src="https://img.shields.io/badge/License-MIT-22c55e" alt="MIT License" />
</p>

---

## Dashboard Preview

<p align="center">
  <img src="assets/dashboard_overview.png" alt="LLMRouter Real-Time Observability Console" width="100%" />
</p>

*Real-time observability console capturing 50 live gateway requests, semantic cache hits, P95 latency, PII redactions, and cost savings.*

---

## Problem Statement

Production AI applications calling LLM APIs directly hit four recurring failures:
- **Cost & Latency Misallocation**: Routing simple classification or extraction prompts to frontier reasoning models inflates spend by 10x–40x.
- **Single-Provider Fragility**: Upstream `429` rate limits and `5xx` outages break user-facing SLAs without automated circuit breakers and fallback chains.
- **Compliance & Budget Blind Spots**: Sensitive PII (`emails`, `SSNs`, `credit cards`, `sk-*` keys) and runaway token loops reach third-party endpoints unchecked.
- **Fragmented Telemetry**: Teams lack unified span-level traces explaining model selection, cache hits, retries, and per-tenant USD attribution.

## Key Features

- **Drop-In OpenAI-Compatible API**: `POST /v1/chat/completions` (JSON + SSE `stream: true`), `POST /v1/embeddings`, and `GET /v1/models`.
- **Multi-Objective Intelligent Routing**: Scores eligible providers using prompt complexity estimation, live **EWMA latency**, and token pricing across `balanced`, `cost`, `latency`, `quality`, and explicit model modes.
- **Two-Tier Local Semantic Cache**: L1 SHA-256 exact lookup + L2 384-d cosine similarity vector cache with TTL eviction—runs sub-millisecond on CPU with zero external embedding API keys.
- **Resilience & Fault Injection**: Per-provider 3-state circuit breakers (`CLOSED` / `OPEN` / `HALF_OPEN`), equal-jitter exponential backoff, automatic fallback cascades, and live fault-injection controls.
- **Enterprise Governance**: Dual token-bucket **RPM & TPM** rate limiting (`X-RateLimit-*`, `429 Retry-After`), per-tenant **USD daily budget caps** (`402`), and **Luhn-validated PII & secret redaction**.
- **Full Observability**: SQLAlchemy trace + span waterfall persistence, Prometheus `/metrics`, live React/TypeScript dashboard (dark/light mode), and reproducible benchmarks.
- **Zero-Cost Offline Demo Mode**: Built-in `OfflineSim` models (`sim-fast`, `sim-balanced`, `sim-reasoning`, explicitly tagged `is_simulated: true`) plus plug-and-play support for **Ollama**, **OpenAI**, and **Anthropic**.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / OpenAI SDK"] --> Auth["Bearer Auth & Tenant Resolver"]
    Auth --> RL["Dual Token Bucket<br/>(RPM + TPM)"]
    RL --> Budget["USD Budget Guard"]
    Budget --> PII["Luhn + Regex<br/>PII & Secret Redactor"]
    PII --> Cache{"2-Tier Cache<br/>L1 SHA-256 / L2 Cosine"}
    Cache -- Hit --> Trace["Trace & Prometheus<br/>Telemetry"]
    Cache -- Miss --> Router["Intelligent Router<br/>(Complexity + EWMA + Cost)"]
    Router --> CB["Circuit Breaker &<br/>Jittered Backoff"]
    CB --> Providers["Providers<br/>OfflineSim | Ollama | OpenAI | Anthropic"]
    Providers --> Trace
    Trace --> Client
```

---

## Technology Stack

- **Backend**: Python 3.11+, FastAPI, Pydantic v2, `httpx`, SQLAlchemy 2.0 (SQLite default / PostgreSQL-ready), `tiktoken`, NumPy, `prometheus-client`, PyYAML
- **Frontend**: React 18, TypeScript, Vite, Lucide Icons
- **Testing & QA**: Pytest, FastAPI `TestClient`, Ruff, GitHub Actions CI

---

## Quick Start

### 1. Local Python + Built Frontend (Zero External API Keys Required)

```bash
git clone https://github.com/Saketh1966/llm-router.git
cd llm-router

# Backend setup
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# Build frontend dashboard
cd frontend
npm install
npm run build
cd ..

# Start gateway + dashboard
uvicorn llm_router.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser for the observability console, or `http://127.0.0.1:8000/docs` for interactive Swagger API docs.

### 2. Docker

```bash
docker compose up --build
```

---

## Environment Configuration

Copy `.env.example` to `.env` to customize limits or enable external/local providers:

| Variable | Default | Description |
|---|---|---|
| `LLMROUTER_API_KEYS` | `sk-demo-local` | Comma-separated gateway Bearer keys |
| `LLMROUTER_DATABASE_URL` | `sqlite:///./llmrouter.db` | SQLAlchemy DB URL (SQLite or PostgreSQL) |
| `LLMROUTER_ENABLE_PII_REDACTION` | `true` | Redact PII & secrets before upstream dispatch |
| `LLMROUTER_ENABLE_SEMANTIC_CACHE` | `true` | Enable L1 exact + L2 cosine semantic cache |
| `LLMROUTER_CACHE_SIMILARITY_THRESHOLD` | `0.90` | Minimum cosine similarity for L2 cache hit |
| `LLMROUTER_DEFAULT_RPM` / `TPM` | `120` / `200000` | Default per-tenant rate limits |
| `LLMROUTER_DEFAULT_DAILY_BUDGET_USD` | `10.0` | Default daily spend cap per tenant |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | *(blank)* | Optional external provider keys |

Enable external/local providers in [`configs/providers.yaml`](configs/providers.yaml) by setting `enabled: true` and providing the corresponding environment variable or running Ollama locally.

---

## API Reference & Usage Examples

### Send an Auto-Routed Completion

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-demo-local" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "routing_strategy": "balanced",
    "messages": [
      {"role": "user", "content": "Explain circuit breakers and contact ops@acme.io on failures."}
    ]
  }'
```

### Python Example

See [`examples/openai_sdk_demo.py`](examples/openai_sdk_demo.py).

### Key Control-Plane Endpoints

- `GET /api/v1/health` — Gateway & healthy provider summary
- `GET /api/v1/metrics/summary` — Aggregated latency, cache hit rate, cost savings, and provider traffic
- `GET /api/v1/traces` — Recent requests with span-level waterfall timings
- `GET/PATCH /api/v1/providers` — Inspect EWMA latency, trip/reset circuit breakers, inject simulated faults
- `GET/DELETE /api/v1/cache` — Inspect or flush semantic cache entries
- `GET/PUT /api/v1/tenants` — Manage tenant RPM/TPM limits and daily USD budgets
- `POST /api/v1/benchmarks/run` — Trigger reproducible benchmark run
- `GET /metrics` — Prometheus scrape endpoint

---

## Measured Benchmark Results

Executed via `python benchmarks/run_benchmarks.py` (100 routed completion iterations + 20 cached hit iterations against local `OfflineSim` simulated upstream providers; see [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py)):

| Metric | Measured Value | Notes |
|---|---|---|
| **Gateway Overhead (P50)** | **0.453 ms** | Rate limit + budget + PII scan + cache lookup + routing |
| **Gateway Overhead (P95)** | **0.571 ms** | In-process Python/NumPy critical path |
| **Cache Miss Avg E2E** | **24.894 ms** | Includes simulated upstream latency |
| **Semantic Cache Hit Avg** | **0.252 ms** | **98.82x speedup** over simulated upstream |
| **Routed vs Baseline Cost** | **$0.001483 vs $0.056352** | **97.37% simulated cost reduction** vs always-reasoning baseline |

*Note: Upstream LLM latencies and token costs in `OfflineSim` mode are deterministic local simulations clearly marked `is_simulated: true` in API responses.*

---

## Testing

```bash
pytest -v
```

Test coverage (`tests/`):
- `test_pii.py`: Email, SSN, phone, IPv4, secret tokens, and Luhn credit card checksum validation
- `test_resilience_and_routing.py`: Circuit breaker `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` transitions, jittered backoff bounds, and complexity-aware routing
- `test_semantic_cache.py`: L1 exact hit, L2 cosine paraphrase hit, unrelated prompt miss, and TTL expiration
- `test_gateway_api.py`: Full HTTP integration for completions, SSE streaming, embeddings, Prometheus `/metrics`, fault-injected fallback, `429` rate limits, `402` budget caps, and benchmarks

---

## Design Trade-offs, Limitations & Roadmap

- **Trade-offs**: Defaults to SQLite + in-process token buckets/cache for zero-dependency single-node deployment; horizontal multi-replica clusters should switch `LLMROUTER_DATABASE_URL` to PostgreSQL and move rate-limit/cache state to Redis.
- **Known Limitations**: Built-in local embeddings use feature-hashed unigrams/bigrams/char-trigrams (fast on CPU, captures lexical overlap rather than deep synonym semantics without plugging in a dense embedding endpoint).
- **Roadmap**: Redis distributed token buckets, OpenTelemetry OTLP exporter, streaming SSE cache replay, and configurable per-route prompt templates.

---

## Documentation & Interview Prep

- [Product Requirements Document](docs/PRD.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Comprehensive Interview Guide (30+ Q&A)](docs/INTERVIEW_GUIDE.md)

## Contributing & License

Contributions welcome—see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Released under the [MIT License](LICENSE).
