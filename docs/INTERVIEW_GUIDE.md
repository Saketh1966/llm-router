# Interview Preparation Guide — LLMRouter

## 1. Beginner-Level Explanation
Imagine a company builds a chatbot, a code reviewer, and a support classifier. If the app calls OpenAI directly everywhere, every prompt—even `"Classify this ticket as billing or tech"`—goes to an expensive model, fails when that API has an outage, and leaks user emails if someone forgets to scrub inputs.

**LLMRouter** sits between your applications and all LLM providers (OpenAI, Anthropic, local Ollama, or simulated demo models) as a single drop-in OpenAI-compatible gateway (`POST /v1/chat/completions`). For every request, it checks rate limits and budgets, redacts PII/secrets, looks up similar past answers in a semantic cache, picks the best model for the prompt's complexity and cost/latency budget, automatically retries or fails over if a provider goes down, and records a span-by-span trace in a live observability dashboard.

---

## 2. Complete System Walkthrough
1. **Ingress & Tenant Resolution**: FastAPI receives `POST /v1/chat/completions`, validates the `Bearer` API key (`llm_router/gateway.py:resolve_tenant`), and parses the OpenAI schema (`ChatCompletionRequest`).
2. **Rate Limiting (`rate_limiter.py`)**: Dual token buckets (Requests-Per-Minute and Tokens-Per-Minute) refill continuously at `limit / 60.0` per second. Exceeding either returns HTTP `429` with `Retry-After` and `X-RateLimit-*` headers.
3. **Budget Guard (`budget.py`)**: Checks accumulated daily USD spend against the tenant's hard cap, returning HTTP `402` if exceeded and flagging warnings at >= 80%.
4. **PII & Secret Redaction (`pii.py`)**: Scans messages for `sk-`/`ghp_`/JWT secrets, emails, SSNs, Luhn-verified credit cards, phone numbers, and IPv4 addresses, substituting typed placeholders (`[REDACTED_EMAIL_1]`).
5. **Two-Tier Semantic Cache (`semantic_cache.py`)**:
   - **L1 Exact**: SHA-256 hash of `(scope, canonical_messages)`.
   - **L2 Semantic**: 384-d L2-normalized hashed word/bigram/trigram projection compared via cosine similarity (`threshold >= 0.90`).
6. **Intelligent Routing (`routing.py`)**: Extracts prompt complexity $c \in [0, 1]$, filters out disabled providers, missing keys, context-overflowing models, or `OPEN` circuit breakers, then scores remaining candidates according to strategy (`balanced`, `cost`, `latency`, `quality`, or explicit override).
7. **Resilient Dispatch (`resilience.py` + `providers.py`)**: Calls the top candidate with jittered exponential backoff on transient HTTP codes (`408, 429, 500, 502, 503, 504`), updates the per-provider circuit breaker (`CLOSED` -> `OPEN` -> `HALF_OPEN`), and cascades to fallback candidates on failure.
8. **Accounting & Telemetry (`tokenizer.py`, `storage.py`, `telemetry.py`)**: Counts tokens via `tiktoken`, computes USD cost vs. a reasoning-tier baseline, saves timed `TraceSpan` records in SQLite/SQLAlchemy, updates Prometheus counters/histograms, and serves the React dashboard.

---

## 3. Technology Stack Explained
- **FastAPI + Pydantic v2**: High-throughput async Python HTTP framework with strict request/response validation and automatic OpenAPI docs.
- **httpx (`AsyncClient`)**: Connection-pooled non-blocking HTTP client for upstream OpenAI-compatible, Anthropic, and Ollama APIs.
- **SQLAlchemy 2.0 + SQLite**: ORM persistence for request traces, JSON span waterfalls, and tenant policies—swap `LLMROUTER_DATABASE_URL` to PostgreSQL without code changes.
- **NumPy**: Vectorized cosine similarity and L2 normalization for the 384-d local semantic cache.
- **tiktoken**: Fast BPE tokenization (`cl100k_base`) for accurate pre-flight token estimation and post-flight cost accounting.
- **Prometheus (`prometheus_client`)**: Exposes `/metrics` with isolated `CollectorRegistry` counters, gauges, and histograms.
- **React 18 + TypeScript + Vite**: Type-safe SPA dashboard with zero bloat, light/dark theme tokens, live trace waterfall, and fault-injection controls.

---

## 4. Algorithms & Mathematical Foundations
1. **Multi-Objective Utility Scoring**:
   Given prompt complexity $c \in [0, 1]$, normalized cost $\tilde{C}_m \in [0, 1]$, normalized EWMA latency $\tilde{L}_m \in [0, 1]$, and quality tier $Q_m \in [0, 1]$:
   $$w_q = 0.25 + 0.55c, \quad w_c = 0.45(1 - 0.6c), \quad w_l = 0.30(1 - 0.4c)$$
   $$S(m) = w_q Q_m + w_c(1 - \tilde{C}_m) + w_l(1 - \tilde{L}_m) - 0.35\max(0, Q_m - (c + 0.35))$$
   The final term penalizes over-provisioning expensive reasoning models on trivial prompts.
2. **EWMA Latency Tracking**:
   $$L_t = \alpha \cdot \ell_t + (1 - \alpha) L_{t-1}, \quad \alpha = 0.3$$
   Smooths transient spikes while adapting quickly to sustained degradation.
3. **Token Bucket Rate Limiting**:
   Tokens refill continuously: $B(t) = \min\left(C, B(t_0) + (t - t_0)\frac{C}{60}\right)$, allowing controlled bursts up to $C$ while bounding long-run rate.
4. **Equal-Jitter Exponential Backoff**:
   $$\Delta_k = \min(\text{cap}, \text{base} \cdot 2^k) \cdot U(0.5, 1.0)$$
   Prevents synchronized retry storms ("thundering herd") when an upstream provider recovers.
5. **Hashed N-Gram Cosine Semantic Cache**:
   Feature hashing (`blake2b` signed projection into $\mathbb{R}^{384}$) maps word unigrams, bigrams, and char 3-grams to unit vectors $\hat{v} = v / \|v\|_2$, reducing semantic lookup to a dot product $\hat{q} \cdot \hat{v} \ge \tau$.
6. **Luhn Checksum Validation**:
   Prevents false-positive redaction of 13–19 digit order/tracking IDs by verifying $\sum d'_i \equiv 0 \pmod{10}$ before redacting as a credit card.

---

## 5. Database & API Design
- **Tables (`storage.py`)**:
  - `request_traces`: Indexed on `timestamp`, `tenant_id`, `selected_provider`; stores token counts, USD cost, baseline cost, overhead, total latency, complexity, and serialized `spans_json`.
  - `tenant_policies`: Persists per-key `rpm_limit`, `tpm_limit`, and `daily_budget_usd`.
- **OpenAI Endpoints**: `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE `stream: true`), `POST /v1/embeddings`.
- **Control Plane Endpoints**: `GET /api/v1/health`, `GET /api/v1/metrics/summary`, `GET /api/v1/traces`, `GET/PATCH /api/v1/providers`, `GET/DELETE /api/v1/cache`, `GET/PUT /api/v1/tenants`, `POST /api/v1/benchmarks/run`, `GET /metrics`.

---

## 6. Architectural Decisions, Alternatives & Trade-offs
| Decision | Alternative | Trade-off |
|---|---|---|
| SQLite + SQLAlchemy default | Mandatory Postgres + Redis | Zero-setup local start and sub-ms trace writes; multi-replica horizontal scaling requires switching `LLMROUTER_DATABASE_URL` to Postgres and moving token buckets to Redis Lua. |
| Local hashed n-gram 384-d embeddings | External embedding API / ONNX sentence-transformers | Sub-millisecond CPU inference with zero downloads or API keys; captures lexical/morphological paraphrases well, though deep synonym paraphrases benefit from plugging in a neural encoder. |
| Equal-jitter backoff + per-provider breaker | Global retry queue | Keeps gateway stateless-per-request and bounded in tail latency; doesn't queue offline batch jobs. |

---

## 7. Actual Bugs Encountered & Solutions
1. **Cache key mismatch during TTL eviction (`semantic_cache.py`)**:
   - *Symptom*: Storing `scoped_key` on `entry.key` while indexing `_exact` by `raw_hash` meant `_evict_expired()` popped `scoped_key` from `_exact`, leaking expired references.
   - *Fix*: Separated `CacheEntry.raw_hash` and `CacheEntry.scope` as explicit dataclass fields so exact eviction and semantic scope filtering use unambiguous keys.
2. **`model="auto"` overriding configured `default_strategy` (`routing.py`)**:
   - *Symptom*: Passing `model="auto"` with `default_strategy="quality"` evaluated `strategy="auto"` instead of `"quality"`, failing `test_intelligent_routing_strategies`.
   - *Fix*: Treated `model="auto"` as a signal to inherit `default_strategy` unless an explicit `routing_strategy` or strategy-named model (`cost`, `latency`, `quality`, `balanced`) is supplied.
3. **Windows SQLite file lock on temporary benchmark DB cleanup (`gateway.py`)**:
   - *Symptom*: `benchmarks/run_benchmarks.py` raised `PermissionError: [WinError 32]` when cleaning up `TemporaryDirectory` on Windows because SQLAlchemy's connection pool kept `bench.db` open.
   - *Fix*: Added `self.storage.engine.dispose()` to `LLMGateway.shutdown()`.

---

## 8. 30+ Project-Specific Interview Questions & Answers

1. **Q: Why build an AI gateway instead of calling OpenAI/Anthropic SDKs directly from microservices?**
   A: Centralizing routing, retries, fallbacks, PII redaction, token accounting, and rate limits prevents every service from reimplementing resilience and governance inconsistently, and lets teams swap models without redeploying callers.
2. **Q: How do you avoid adding noticeable latency on the critical path?**
   A: All gateway stages (token bucket, regex+Luhn PII scan, L1 SHA-256 + L2 NumPy dot-product cache, heuristic router) run in-process in ~0.5 ms P50 (`0.46 ms` measured in `benchmarks/run_benchmarks.py`).
3. **Q: Explain the three states of your Circuit Breaker.**
   A: `CLOSED` forwards requests normally; after `failure_threshold` consecutive failures it transitions to `OPEN` and immediately rejects/skips the provider for `recovery_timeout_seconds`; after cooldown it enters `HALF_OPEN`, allowing `half_open_max_calls` probe requests—success closes it, failure re-opens it.
4. **Q: Why use jittered exponential backoff instead of fixed-delay retries?**
   A: Fixed retries synchronize failing clients into retry waves that prolong outages. Multiplying the capped exponential delay by `U(0.5, 1.0)` spreads retries evenly over time.
5. **Q: Which HTTP status codes do you treat as retryable vs non-retryable?**
   A: `408, 429, 500, 502, 503, 504` and network timeouts are retryable; `400, 401, 403, 404` fail immediately without wasting retries or tripping transient circuit health unnecessarily.
6. **Q: How does `LLMRouter` route between `fast`, `balanced`, and `reasoning` tiers?**
   A: `estimate_prompt_complexity` computes a `[0, 1]` score from token length, reasoning keywords, code/SQL markers, tool definitions, JSON format flags, and conversation depth, then shifts weights between quality, cost, and EWMA latency.
7. **Q: How do you prevent expensive models from being selected on trivial `"hello"` prompts?**
   A: The `balanced` objective includes an overkill penalty `-0.35 * max(0, quality - (complexity + 0.35))` alongside dynamic cost/latency weights.
8. **Q: Why track latency with EWMA instead of a simple global mean?**
   A: A global mean reacts too slowly to sudden provider slowdowns. EWMA (`alpha=0.3`) decays old observations exponentially so routing shifts away from degraded endpoints within a handful of requests.
9. **Q: Why implement a two-tier cache (exact + semantic) instead of semantic-only?**
   A: Exact SHA-256 lookup is $O(1)$ and avoids embedding computation on repeated identical prompts (e.g., system health/classification templates), while L2 catches minor phrasing variations.
10. **Q: Why skip caching when `temperature > 0.4` or `tools` are present?**
    A: High-temperature requests explicitly ask for stochastic diversity, and tool-use turns often depend on dynamic multi-turn tool outputs where stale cached responses could break state machines.
11. **Q: How does `compute_local_embedding` work without PyTorch or an external API?**
    A: It extracts normalized word unigrams, bigrams, and character trigrams, hashes each with `blake2b` into signed indices of a 384-d float32 vector (feature hashing / Weinberger trick), and L2-normalizes so cosine similarity equals the dot product.
12. **Q: What are the limitations of feature-hashed n-gram embeddings for caching?**
    A: They excel at lexical overlap and minor edits (`gateway` vs `gateways`) in <0.5 ms, but cannot match pure synonyms with zero shared subwords (e.g., `"automobile"` vs `"car"`). Swapping `compute_local_embedding` for an ONNX/dense embedder is a one-function change.
13. **Q: How does your PII redactor avoid false positives on random 16-digit numbers?**
    A: It runs the Luhn mod-10 checksum (`_passes_luhn`) on candidate card digit sequences before redacting.
14. **Q: Why redact PII *before* the semantic cache lookup?**
    A: Redacting first ensures sensitive raw PII never enters cache entries, never gets returned across cache hits, and never reaches trace storage or upstream providers.
15. **Q: How does your rate limiter enforce both RPM and TPM?**
    A: It maintains two synchronized token buckets per tenant under an `asyncio.Lock`—one consuming 1 token per request (refilling at `rpm / 60`), and one consuming `prompt_tokens + max_tokens` (refilling at `tpm / 60`).
16. **Q: Why enforce budget limits in USD in addition to TPM?**
    A: A reasoning model can cost 40x more per token than a fast model; TPM alone cannot cap financial exposure across mixed-model routing.
17. **Q: How do you handle `stream=True` OpenAI SSE requests?**
    A: `stream_chat_completion` yields `data: {json}\n\n` `chat.completion.chunk` frames ending with `finish_reason: "stop"` and `data: [DONE]\n\n`, preserving client compatibility.
18. **Q: How would you adapt the gateway for multi-instance horizontal scaling behind a load balancer?**
    A: Point `LLMROUTER_DATABASE_URL` to PostgreSQL and replace the in-memory `TokenBucketRateLimiter`, `BudgetManager`, `CircuitBreaker`, and `SemanticCache` backends with Redis (atomic Lua token buckets + RediSearch/Qdrant vector cache).
19. **Q: Why isolate Prometheus metrics in a custom `CollectorRegistry`?**
    A: Using the global default registry causes `ValueError: Duplicated timeseries` when multiple `create_app()` instances are constructed during parallel or sequential pytest runs.
20. **Q: How do you verify fallback and circuit-breaker behavior deterministically in CI?**
    A: `ProviderDispatcher` exposes runtime fault injection (`simulate_failure_rate`, `simulate_extra_latency_ms`) via `PATCH /api/v1/providers/{id}`, allowing automated tests and live demos to trigger real failovers and breaker trips without calling paid APIs.
21. **Q: How do you calculate `cost_saved_usd` honestly without exaggerating?**
    A: Every request computes its actual cost from `tiktoken` counts and compares it against the highest-cost enabled provider (`_baseline_cost`) for the exact same token count, storing both values per trace.
22. **Q: What happens if all providers' circuits open simultaneously?**
    A: `IntelligentRouter` returns an empty candidate list, the gateway logs a `503` trace span, and returns HTTP `503 Service Unavailable` immediately (fail-fast) rather than hanging until client timeout.
23. **Q: How does Anthropic adapter differ from OpenAI-compatible providers?**
    A: Anthropic `/v1/messages` separates top-level `system` prompts from `messages`, requires `x-api-key` + `anthropic-version` headers, and returns `content` block arrays and `input_tokens`/`output_tokens` usage fields.
24. **Q: How are upstream API keys protected from leaks?**
    A: `ProviderConfig` stores only `api_key_env` (the variable name, never the secret) in YAML, resolves keys lazily from `os.environ`, and never writes secrets to traces or frontend APIs.
25. **Q: Why use `yaml.safe_load` when loading `providers.yaml`?**
    A: `yaml.load` with unsafe loaders permits arbitrary Python object instantiation; `yaml.safe_load` followed by Pydantic `model_validate` prevents config-injection RCE.
26. **Q: How do you handle context-window limits during routing?**
    A: Candidates where `prompt_tokens + max_tokens > p.max_context_tokens` are filtered out before scoring, preventing upstream 400 context-length errors.
27. **Q: What happens when a client passes `X-Routing-Strategy: cost` header vs `model="gpt-4o-mini"`?**
    A: `routing_strategy` overrides the scoring objective (`cost`), while an explicit `model` matching a provider ID/model name puts that provider first with enabled fallbacks ranked behind it.
28. **Q: How does the span waterfall in the React UI work?**
    A: Each pipeline stage records `start_ms` and `duration_ms` relative to request `t_start = perf_counter()`. The UI renders horizontal bars positioned by `(start_ms / total_latency_ms) * 100%`.
29. **Q: Why use SQLite WAL / connection disposal and `check_same_thread=False`?**
    A: FastAPI runs async endpoints alongside sync threadpool handlers; `check_same_thread=False` allows SQLAlchemy sessions safely across threads, and `engine.dispose()` cleanly releases file locks on shutdown.
30. **Q: If you added semantic streaming cache hits, how would you implement it?**
    A: Check cache before starting the stream; on hit, replay the cached `content` through the same chunked SSE generator at zero upstream token cost.

---

## 9. Two-Minute Project Explanation
> "I built **LLMRouter**, an open-source, OpenAI-compatible AI model gateway written in Python, FastAPI, React, and TypeScript. Instead of letting services call LLM providers directly with hardcoded keys and fixed expensive models, applications point their `base_url` to LLMRouter.
>
> Every request flows through an instrumented pipeline: dual token-bucket rate limiting for RPM and TPM, per-tenant USD budget guards, Luhn-verified PII and secret redaction, and a two-tier local semantic cache combining SHA-256 exact matches with 384-dimensional cosine similarity. For cache misses, a multi-objective router scores eligible models using prompt complexity, live EWMA latency, and token pricing, while per-provider circuit breakers and jittered exponential backoff automatically handle failovers.
>
> All spans, token costs, and circuit states are persisted in SQLAlchemy and visualized in a real-time React observability dashboard with a live playground and fault-injection console. In local 100-iteration benchmarks, the gateway adds ~0.46 ms P50 overhead and achieves ~93x speedup on cached responses."

## 10. Five-Minute Technical Deep Dive
Walk through: (1) Problem & single-gateway architecture (`docs/ARCHITECTURE.md`), (2) Request lifecycle & `TraceSpan` instrumentation (`gateway.py`), (3) Multi-objective utility scoring & EWMA latency (`routing.py`), (4) Two-tier feature-hashed semantic cache (`semantic_cache.py`), (5) Circuit breaker state machine + jittered backoff + fault-injection testing (`resilience.py`, `providers.py`), (6) Governance (dual token buckets, USD caps, Luhn PII redaction), and (7) Scaling trade-offs (SQLite/in-process vs Postgres/Redis cluster).

---

## 11. Suggested Truthful Resume Bullets
- Engineered **LLMRouter**, an open-source OpenAI-compatible AI model gateway (FastAPI, SQLAlchemy, React, TypeScript) supporting multi-provider routing, automatic fallbacks, and real-time span observability.
- Implemented multi-objective routing combining prompt complexity scoring, EWMA latency tracking, and token pricing with per-provider circuit breakers (`CLOSED`/`OPEN`/`HALF_OPEN`) and equal-jitter exponential backoff.
- Built a CPU-friendly two-tier semantic cache (SHA-256 exact + 384-d cosine vector lookup), achieving **0.46 ms P50 gateway overhead** and **93x cache-hit speedup** in 100-iteration local benchmarks.
- Added enterprise governance controls including Luhn-validated PII/secret redaction, dual token-bucket RPM/TPM rate limiting, per-tenant USD budget enforcement, and Prometheus `/metrics`.
