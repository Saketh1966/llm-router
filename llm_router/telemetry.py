"""Prometheus telemetry metrics collector with isolated registry support."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class GatewayMetrics:
    """Prometheus metrics for gateway traffic, cache hits, tokens, cost, and circuit state."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "llmrouter_requests_total",
            "Total gateway completion requests",
            ["provider", "strategy", "status", "cache_hit"],
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "llmrouter_tokens_total",
            "Total prompt and completion tokens processed",
            ["provider", "kind"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "llmrouter_cost_usd_total",
            "Accumulated estimated USD cost",
            ["provider"],
            registry=self.registry,
        )
        self.request_latency_ms = Histogram(
            "llmrouter_request_latency_ms",
            "End-to-end gateway request latency in milliseconds",
            ["provider"],
            buckets=(2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000),
            registry=self.registry,
        )
        self.circuit_state_gauge = Gauge(
            "llmrouter_circuit_breaker_state",
            "Circuit breaker state (0=closed, 1=half_open, 2=open)",
            ["provider"],
            registry=self.registry,
        )

    def observe_request(
        self,
        provider: str,
        strategy: str,
        status_code: int,
        cache_hit: bool,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: float,
    ) -> None:
        self.requests_total.labels(
            provider=provider,
            strategy=strategy,
            status=str(status_code),
            cache_hit=str(cache_hit).lower(),
        ).inc()
        self.tokens_total.labels(provider=provider, kind="prompt").inc(prompt_tokens)
        self.tokens_total.labels(provider=provider, kind="completion").inc(completion_tokens)
        if cost_usd > 0:
            self.cost_usd_total.labels(provider=provider).inc(cost_usd)
        self.request_latency_ms.labels(provider=provider).observe(latency_ms)

    def set_circuit_state(self, provider: str, state: str) -> None:
        code = {"closed": 0, "half_open": 1, "open": 2}.get(state, 0)
        self.circuit_state_gauge.labels(provider=provider).set(code)

    def export_prometheus(self) -> bytes:
        return generate_latest(self.registry)
