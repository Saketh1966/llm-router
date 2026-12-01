"""Unit tests for L1 exact and L2 semantic vector cache."""

import time

from llm_router.models import ChatChoice, ChatCompletionResponse, ChatMessage, UsageInfo
from llm_router.semantic_cache import SemanticCache, compute_local_embedding


def _dummy_response(text: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-test",
        model="sim-fast",
        choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=text))],
        usage=UsageInfo(prompt_tokens=10, completion_tokens=8, total_tokens=18),
    )


def test_exact_and_semantic_cache_hits_and_ttl() -> None:
    cache = SemanticCache(similarity_threshold=0.80, ttl_seconds=60)
    msgs1 = [ChatMessage(role="user", content="How does token bucket rate limiting work in API gateways?")]
    assert cache.lookup(msgs1, scope="auto").hit is False

    cache.store(msgs1, _dummy_response("Token bucket refills at a constant rate."), scope="auto")

    # Exact hit
    exact = cache.lookup(msgs1, scope="auto")
    assert exact.hit is True
    assert exact.layer == "exact"

    # Near-duplicate semantic paraphrase hit
    msgs_para = [ChatMessage(role="user", content="How does token bucket rate limiting work in an API gateway?")]
    sem = cache.lookup(msgs_para, scope="auto")
    assert sem.hit is True
    assert sem.layer == "semantic"
    assert sem.similarity is not None and sem.similarity >= 0.80

    # Unrelated prompt must miss
    unrelated = [ChatMessage(role="user", content="Explain quantum harmonic oscillator ladder operators.")]
    assert cache.lookup(unrelated, scope="auto").hit is False


def test_embedding_normalization_and_expiration() -> None:
    vec = compute_local_embedding("Consistent hashing distributes keys across ring partitions.")
    assert abs(float((vec**2).sum()) - 1.0) < 1e-4

    cache = SemanticCache(similarity_threshold=0.90, ttl_seconds=1)
    msgs = [ChatMessage(role="user", content="Short TTL prompt")]
    cache.store(msgs, _dummy_response("cached"), scope="auto")
    assert cache.lookup(msgs, scope="auto").hit is True
    time.sleep(1.1)
    assert cache.lookup(msgs, scope="auto").hit is False
