# Product Requirements Document (PRD) — LLMRouter

## 1. Problem Statement
Engineering teams building AI applications face four recurring production bottlenecks when calling LLM providers directly:
1. **Vendor Lock-in & Fragmented SDKs**: Switching between OpenAI, Anthropic, Google Gemini, or local Ollama/vLLM models requires rewriting client code and normalizing response schemas.
2. **Unpredictable Cost & Latency**: Sending simple classification or summarization prompts to frontier reasoning models wastes 10x–40x budget, while single-provider outages break user-facing SLAs.
3. **Compliance & Governance Gaps**: Developers accidentally send PII (emails, API keys, SSNs, credit cards) to third-party APIs without redaction, rate limits, or per-tenant spend caps.
4. **Lack of Observability**: Teams lack request-level trace spans showing why a model was chosen, whether semantic caching hit, how many fallback retries occurred, and exact token-level cost attribution.

## 2. Target Users
- **AI/ML Platform Engineers**: Need a self-hosted, OpenAI-compatible gateway with intelligent routing, circuit breakers, semantic caching, and Prometheus/trace observability.
- **Backend & Full-Stack Developers**: Want a drop-in `base_url` replacement (`POST /v1/chat/completions`) that handles retries, fallbacks, and local/cloud model abstraction transparently.
- **Engineering Managers & FinOps Leads**: Need per-key/tenant budgets, rate limiting, PII redaction audits, and cost-vs-latency analytics.

## 3. Existing Solutions & Differentiator
| Solution | Strengths | Gaps Addressed by LLMRouter |
|---|---|---|
| LiteLLM Proxy | Broad provider adapters | Heavy config surface; lacks built-in local zero-dependency semantic cache + live circuit-breaker fault-injection console + multi-objective complexity/EWMA-latency routing |
| OpenRouter | Hosted multi-model marketplace | Managed SaaS (data leaves VPC, platform markup, no local-first offline mode or custom PII redaction pipeline) |
| Portkey / Helicone | Strong SaaS observability | Cloud-hosted commercial tiers; self-hosting requires complex multi-service stacks |

**LLMRouter Differentiator**: A lightweight, self-hostable, zero-external-dependency-capable Python/FastAPI + React/TypeScript AI gateway that combines **multi-objective intelligent routing** (prompt complexity + EWMA latency + cost), **local CPU-friendly semantic caching**, **per-provider circuit breakers with jittered exponential backoff**, **checksum-verified PII redaction**, **token-bucket rate limiting & budget enforcement**, and a **real-time observability & fault-injection dashboard**—with a built-in deterministic offline simulation provider for reproducible testing and zero-cost demos.

## 4. Functional Requirements
1. **OpenAI-Compatible Gateway API**: `POST /v1/chat/completions` (streaming SSE + non-streaming), `POST /v1/embeddings`, `GET /v1/models`.
2. **Configurable Providers**: OpenAI-compatible HTTP endpoints, Anthropic Messages adapter, Ollama/local OpenAI-compatible endpoints, and built-in `offline-sim` models (`sim-fast`, `sim-balanced`, `sim-reasoning`) clearly tagged as simulated.
3. **Routing Strategies**: `auto` (multi-objective utility scoring), `cost`, `latency` (EWMA-tracked), `quality`, and explicit `model` override, plus ordered fallback chains.
4. **Resilience**: Per-provider circuit breaker (`CLOSED` / `OPEN` / `HALF_OPEN`), exponential backoff with full jitter, configurable timeouts, and automatic fallback.
5. **Semantic Cache**: Exact hash fast-path + cosine similarity lookup on normalized local embeddings (with optional external embeddings), TTL eviction, and cache hit/miss metrics.
6. **Governance**: Token-bucket RPM/TPM rate limiting (`X-RateLimit-*` headers), daily/monthly USD budget caps per API key, and Luhn/regex PII redaction before upstream dispatch.
7. **Observability & Benchmarking**: Request trace spans stored in SQLite (PostgreSQL-ready via SQLAlchemy), Prometheus `/metrics`, live dashboard, and reproducible benchmark runner.
