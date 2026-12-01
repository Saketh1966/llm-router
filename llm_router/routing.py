"""Intelligent multi-objective routing engine with EWMA latency tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llm_router.config import ProviderConfig
from llm_router.models import ChatCompletionRequest
from llm_router.resilience import CircuitBreaker
from llm_router.tokenizer import count_messages_tokens, extract_text

_CODE_CUES = re.compile(
    r"(```|def\s+\w+|class\s+\w+|function\s+\w+|SELECT\s+.+\s+FROM|import\s+\w+|traceback|stack\s*trace)",
    re.IGNORECASE,
)
_REASONING_CUES = re.compile(
    r"\b(prove|derive|step[- ]by[- ]step|theorem|architecture|trade-?off|compare|analyze|optimize|algorithm|complexity|root cause|debug)\b",
    re.IGNORECASE,
)


@dataclass
class RoutingDecision:
    """Selected candidate list ordered by preference, plus diagnostic scores."""

    strategy: str
    complexity_score: float
    prompt_tokens: int
    candidates: list[ProviderConfig]
    scores: dict[str, float]


def estimate_prompt_complexity(request: ChatCompletionRequest, prompt_tokens: int) -> float:
    """Estimate prompt difficulty in [0.0, 1.0] from structural & semantic signals."""
    full_text = "\n".join(extract_text(m.content) for m in request.messages)
    score = 0.15

    # Token length contribution
    if prompt_tokens > 1500:
        score += 0.30
    elif prompt_tokens > 400:
        score += 0.18
    elif prompt_tokens > 100:
        score += 0.08

    # Reasoning & technical cues
    reasoning_hits = len(_REASONING_CUES.findall(full_text))
    score += min(0.28, reasoning_hits * 0.09)

    # Code / SQL presence
    if _CODE_CUES.search(full_text):
        score += 0.20

    # Structured output / tool-calling constraints
    if request.tools:
        score += 0.15
    if request.response_format:
        score += 0.08

    # Multi-turn context depth
    if len(request.messages) >= 5:
        score += 0.08

    return round(min(1.0, score), 3)


class LatencyTracker:
    """Tracks live exponentially weighted moving average (EWMA) latency per provider."""

    def __init__(self, alpha: float = 0.3) -> None:
        self._alpha = alpha
        self._ewma_ms: dict[str, float] = {}

    def observe(self, provider_id: str, latency_ms: float) -> None:
        if provider_id not in self._ewma_ms:
            self._ewma_ms[provider_id] = latency_ms
        else:
            prev = self._ewma_ms[provider_id]
            self._ewma_ms[provider_id] = self._alpha * latency_ms + (1.0 - self._alpha) * prev

    def get_ms(self, provider: ProviderConfig) -> float:
        return self._ewma_ms.get(provider.id, provider.base_latency_ms)


class IntelligentRouter:
    """Ranks eligible models according to strategy, live latency, cost, and prompt complexity."""

    def __init__(self, latency_tracker: LatencyTracker) -> None:
        self.latency_tracker = latency_tracker

    def rank_candidates(
        self,
        request: ChatCompletionRequest,
        providers: list[ProviderConfig],
        breakers: dict[str, CircuitBreaker],
        default_strategy: str = "balanced",
    ) -> RoutingDecision:
        prompt_tokens = count_messages_tokens(request.messages)
        complexity = estimate_prompt_complexity(request, prompt_tokens)

        requested = request.model.strip()
        if request.routing_strategy:
            strategy = request.routing_strategy
        elif requested in {"balanced", "cost", "latency", "quality"}:
            strategy = requested
        else:
            strategy = default_strategy

        # Eligible: enabled, context fits, tool/json support if needed, circuit allows
        eligible: list[ProviderConfig] = []
        for p in providers:
            if not p.enabled:
                continue
            if p.provider_type != "offline_sim" and p.api_key_env and not p.resolve_api_key():
                continue
            if prompt_tokens + (request.max_tokens or 256) > p.max_context_tokens:
                continue
            if request.tools and not p.supports_tools:
                continue
            if request.response_format and not p.supports_json:
                continue
            breaker = breakers.get(p.id)
            if breaker and not breaker.allow_request():
                continue
            eligible.append(p)

        # If explicit model ID or model_name is requested, put matching provider first
        explicit_match = [p for p in eligible if p.id == requested or p.model_name == requested]
        if explicit_match:
            others = [p for p in eligible if p not in explicit_match]
            ordered = explicit_match + sorted(others, key=lambda x: x.priority)
            return RoutingDecision(
                strategy="explicit",
                complexity_score=complexity,
                prompt_tokens=prompt_tokens,
                candidates=ordered,
                scores={p.id: 1.0 if p in explicit_match else 0.5 for p in ordered},
            )

        if not eligible:
            return RoutingDecision(
                strategy=strategy,
                complexity_score=complexity,
                prompt_tokens=prompt_tokens,
                candidates=[],
                scores={},
            )

        max_cost = max((p.input_cost_per_1m + p.output_cost_per_1m) for p in eligible) or 1.0
        max_lat = max(self.latency_tracker.get_ms(p) for p in eligible) or 1.0

        scores: dict[str, float] = {}
        for p in eligible:
            norm_cost = (p.input_cost_per_1m + p.output_cost_per_1m) / max_cost
            norm_lat = self.latency_tracker.get_ms(p) / max_lat
            quality = p.quality_score

            if strategy == "cost":
                # Minimize cost while ensuring a quality floor matching prompt complexity
                floor_penalty = max(0.0, (complexity * 0.85) - quality) * 2.5
                score = (1.0 - norm_cost) * 0.75 + quality * 0.25 - floor_penalty
            elif strategy == "latency":
                score = (1.0 - norm_lat) * 0.80 + quality * 0.20
            elif strategy == "quality":
                score = quality * 0.85 + (1.0 - norm_lat) * 0.15
            else:
                # "auto" / "balanced": dynamically weight quality vs cost/latency by prompt complexity
                w_q = 0.25 + 0.55 * complexity
                w_c = 0.45 * (1.0 - 0.6 * complexity)
                w_l = 0.30 * (1.0 - 0.4 * complexity)
                # Penalize over-provisioning expensive reasoning models on trivial prompts
                overkill_penalty = max(0.0, quality - (complexity + 0.35)) * 0.35
                score = w_q * quality + w_c * (1.0 - norm_cost) + w_l * (1.0 - norm_lat) - overkill_penalty

            scores[p.id] = round(score, 4)

        ranked = sorted(eligible, key=lambda p: (-scores[p.id], p.priority))
        return RoutingDecision(
            strategy=strategy,
            complexity_score=complexity,
            prompt_tokens=prompt_tokens,
            candidates=ranked,
            scores=scores,
        )
