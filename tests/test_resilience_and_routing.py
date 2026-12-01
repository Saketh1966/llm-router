"""Unit tests for circuit breaker state machine, backoff, and multi-objective routing."""

import time

from llm_router.config import default_catalog
from llm_router.models import ChatCompletionRequest, ChatMessage
from llm_router.resilience import CircuitBreaker, compute_backoff_seconds
from llm_router.routing import IntelligentRouter, LatencyTracker


def test_circuit_breaker_transitions() -> None:
    cb = CircuitBreaker("p1", failure_threshold=2, recovery_timeout_seconds=0.15, half_open_max_calls=1)
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.snapshot().state == "closed"
    cb.record_failure()
    assert cb.snapshot().state == "open"
    assert cb.allow_request() is False

    time.sleep(0.18)
    assert cb.allow_request() is True
    assert cb.snapshot().state == "half_open"
    # Second concurrent probe blocked while half-open in flight
    assert cb.allow_request() is False
    cb.record_success()
    assert cb.snapshot().state == "closed"


def test_backoff_bounds() -> None:
    for attempt in range(4):
        d = compute_backoff_seconds(attempt, base=0.05, cap=0.2)
        assert 0.0 <= d <= 0.2


def test_intelligent_routing_strategies() -> None:
    catalog = default_catalog()
    providers = catalog.providers
    breakers = {p.id: CircuitBreaker(p.id) for p in providers}
    tracker = LatencyTracker()
    router = IntelligentRouter(tracker)

    simple_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Say hello in one word.")],
    )
    decision_simple = router.rank_candidates(simple_req, providers, breakers)
    assert decision_simple.candidates[0].id == "sim-fast"

    complex_req = ChatCompletionRequest(
        model="auto",
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Prove step-by-step why this distributed consensus algorithm preserves safety "
                    "and compare latency trade-offs:\n```python\ndef commit_log():\n    pass\n```"
                ),
            )
        ],
    )
    decision_complex = router.rank_candidates(complex_req, providers, breakers, default_strategy="quality")
    assert decision_complex.candidates[0].id == "sim-reasoning"

    # When primary circuit is open, it is excluded from candidates
    breakers["sim-fast"].trip()
    decision_after_trip = router.rank_candidates(simple_req, providers, breakers)
    assert all(c.id != "sim-fast" for c in decision_after_trip.candidates)
