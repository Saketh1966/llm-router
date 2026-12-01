"""Pydantic models for OpenAI-compatible APIs and gateway observability."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single message in a chat completion conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]]
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request with optional routing metadata."""

    model: str = "auto"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=32768)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    response_format: dict[str, Any] | None = None
    user: str | None = None

    # Optional LLMRouter extensions (standard clients can pass via headers or extra_body)
    routing_strategy: Literal["auto", "balanced", "cost", "latency", "quality"] | None = None
    bypass_cache: bool = False
    redact_pii: bool | None = None


class UsageInfo(BaseModel):
    """Token accounting breakdown."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatChoice(BaseModel):
    """Single completion choice."""

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length", "tool_calls"] = "stop"


class GatewayMetadata(BaseModel):
    """Gateway routing, resilience, cache, and cost telemetry attached to responses."""

    request_id: str
    selected_provider: str
    selected_model: str
    strategy_used: str
    complexity_score: float
    cache_hit: bool
    cache_layer: Literal["none", "exact", "semantic"] = "none"
    cache_similarity: float | None = None
    fallback_attempts: int = 0
    pii_redacted_count: int = 0
    estimated_cost_usd: float
    baseline_cost_usd: float
    cost_saved_usd: float
    gateway_overhead_ms: float
    upstream_latency_ms: float
    total_latency_ms: float
    is_simulated: bool = False


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo
    x_gateway: GatewayMetadata | None = None


class EmbeddingRequest(BaseModel):
    """OpenAI-compatible embedding request."""

    input: str | list[str]
    model: str = "local-minihash-384"


class EmbeddingData(BaseModel):
    """Single embedding vector item."""

    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    """OpenAI-compatible embedding response."""

    object: Literal["list"] = "list"
    data: list[EmbeddingData]
    model: str
    usage: UsageInfo


class TraceSpan(BaseModel):
    """Single timed execution span inside a gateway request."""

    name: str
    start_ms: float
    duration_ms: float
    status: Literal["ok", "skipped", "error", "hit"] = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)


class RequestTraceRecord(BaseModel):
    """Persisted trace summary for observability dashboard."""

    request_id: str
    timestamp: float
    tenant_id: str
    requested_model: str
    selected_provider: str
    selected_model: str
    strategy: str
    status_code: int
    cache_hit: bool
    cache_layer: str
    fallback_count: int
    pii_redacted_count: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    baseline_cost_usd: float
    gateway_overhead_ms: float
    total_latency_ms: float
    complexity_score: float
    is_simulated: bool
    error_message: str | None = None
    spans: list[TraceSpan] = Field(default_factory=list)


class TenantPolicyUpdate(BaseModel):
    """API payload to update tenant rate limits and USD budget."""

    rpm_limit: int = Field(ge=1, le=100000)
    tpm_limit: int = Field(ge=100, le=100000000)
    daily_budget_usd: float = Field(ge=0.01, le=100000.0)


class ProviderPatchRequest(BaseModel):
    """API payload to toggle provider enablement or simulated fault injection."""

    enabled: bool | None = None
    simulate_failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    simulate_extra_latency_ms: float | None = Field(default=None, ge=0.0, le=5000.0)
    circuit_action: Literal["reset", "trip"] | None = None


class BenchmarkRunRequest(BaseModel):
    """Request parameters for gateway benchmark execution."""

    iterations: int = Field(default=60, ge=10, le=500)
    warmup_iterations: int = Field(default=5, ge=0, le=50)
