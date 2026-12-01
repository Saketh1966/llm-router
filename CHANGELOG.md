# Changelog

## [0.1.0] - 2026-12-01
### Added
- OpenAI-compatible `/v1/chat/completions` (streaming & non-streaming), `/v1/embeddings`, and `/v1/models` endpoints.
- Multi-objective intelligent routing (`balanced`, `cost`, `latency`, `quality`, explicit model override) with EWMA latency tracking.
- Two-tier local semantic cache (L1 exact SHA-256 + L2 384-d cosine vector lookup with TTL).
- Per-provider circuit breakers (`CLOSED` / `OPEN` / `HALF_OPEN`), equal-jitter exponential backoff, and automatic fallback chains.
- Luhn-validated PII and secret redaction, token-bucket RPM/TPM rate limiting, and per-tenant USD budget guards.
- SQLAlchemy trace & span storage, Prometheus `/metrics`, reproducible benchmark suite, and React + TypeScript observability console.
