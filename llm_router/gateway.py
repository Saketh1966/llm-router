"""Core LLMRouter gateway orchestrating routing, caching, resilience, and governance."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator

from llm_router.budget import BudgetManager
from llm_router.config import GatewaySettings, LoadedCatalog, ProviderConfig, load_catalog
from llm_router.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    GatewayMetadata,
    RequestTraceRecord,
    TraceSpan,
    UsageInfo,
)
from llm_router.pii import PIIRedactor
from llm_router.providers import ProviderCallError, ProviderDispatcher, ProviderResponse
from llm_router.rate_limiter import TokenBucketRateLimiter
from llm_router.resilience import CircuitBreaker, compute_backoff_seconds
from llm_router.routing import IntelligentRouter, LatencyTracker
from llm_router.semantic_cache import SemanticCache, compute_local_embedding
from llm_router.storage import TraceStorage
from llm_router.telemetry import GatewayMetrics
from llm_router.tokenizer import calculate_cost_usd, count_messages_tokens, count_text_tokens


class GatewayError(Exception):
    """Structured HTTP error emitted by gateway governance or dispatch stages."""

    def __init__(self, status_code: int, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.headers = headers or {}


class LLMGateway:
    """Stateful coordinator combining routing, caching, resilience, governance, and tracing."""

    def __init__(self, settings: GatewaySettings | None = None, catalog: LoadedCatalog | None = None) -> None:
        self.settings = settings or GatewaySettings()
        self.catalog = catalog or load_catalog(self.settings.config_path)
        self.providers: list[ProviderConfig] = list(self.catalog.providers)

        self.storage = TraceStorage(self.settings.database_url)
        self.metrics = GatewayMetrics()
        self.pii = PIIRedactor()
        self.rate_limiter = TokenBucketRateLimiter(
            default_rpm=self.settings.default_rpm,
            default_tpm=self.settings.default_tpm,
        )
        self.budget = BudgetManager(default_daily_budget_usd=self.settings.default_daily_budget_usd)
        self.cache = SemanticCache(
            similarity_threshold=self.settings.cache_similarity_threshold,
            ttl_seconds=self.settings.cache_ttl_seconds,
        )
        self.latency_tracker = LatencyTracker()
        self.router = IntelligentRouter(self.latency_tracker)
        self.dispatcher = ProviderDispatcher(timeout_seconds=self.catalog.routing.request_timeout_seconds)

        cb_cfg = self.catalog.circuit_breaker
        self.breakers: dict[str, CircuitBreaker] = {
            p.id: CircuitBreaker(
                provider_id=p.id,
                failure_threshold=cb_cfg.failure_threshold,
                recovery_timeout_seconds=cb_cfg.recovery_timeout_seconds,
                half_open_max_calls=cb_cfg.half_open_max_calls,
            )
            for p in self.providers
        }

        self._hydrate_persistence()

    def _hydrate_persistence(self) -> None:
        for pol in self.storage.load_tenant_policies():
            self.rate_limiter.set_limits(pol.tenant_id, pol.rpm_limit, pol.tpm_limit)
            self.budget.set_budget(pol.tenant_id, pol.daily_budget_usd)
        for tenant_id, spend in self.storage.load_tenant_spend_totals().items():
            self.budget.load_spend(tenant_id, spend)

    async def shutdown(self) -> None:
        await self.dispatcher.close()
        self.storage.engine.dispose()

    def _baseline_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Compute reference cost against highest-priced enabled reasoning model."""
        reasoning = [p for p in self.providers if p.enabled]
        if not reasoning:
            return 0.0
        ref = max(reasoning, key=lambda p: p.input_cost_per_1m + p.output_cost_per_1m)
        return calculate_cost_usd(
            prompt_tokens, completion_tokens, ref.input_cost_per_1m, ref.output_cost_per_1m
        )

    def resolve_tenant(self, authorization: str | None) -> str:
        """Validate bearer token and return tenant identifier."""
        valid_keys = self.settings.parsed_api_keys()
        if not authorization:
            # Allow seamless local demo using default key if configured
            if "sk-demo-local" in valid_keys:
                return "sk-demo-local"
            raise GatewayError(401, "Missing Authorization Bearer API key")
        parts = authorization.strip().split(" ", 1)
        token = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else authorization.strip()
        if token not in valid_keys:
            raise GatewayError(401, "Invalid gateway API key")
        return token

    async def handle_chat_completion(
        self,
        request: ChatCompletionRequest,
        tenant_id: str,
    ) -> tuple[ChatCompletionResponse, dict[str, str]]:
        """Execute full instrumented gateway pipeline for a chat completion request."""
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        t_start = time.perf_counter()
        spans: list[TraceSpan] = []

        def _rel_ms() -> float:
            return round((time.perf_counter() - t_start) * 1000.0, 3)

        est_prompt_tokens = count_messages_tokens(request.messages)

        # 1. Rate Limit
        s0 = _rel_ms()
        rl = await self.rate_limiter.acquire(tenant_id, est_prompt_tokens + (request.max_tokens or 256))
        spans.append(
            TraceSpan(
                name="rate_limit",
                start_ms=s0,
                duration_ms=round(_rel_ms() - s0, 3),
                status="ok" if rl.allowed else "error",
                attributes={"rpm_remaining": rl.rpm_remaining, "tpm_remaining": rl.tpm_remaining},
            )
        )
        rl_headers = {
            "X-RateLimit-Limit-Requests": str(rl.rpm_limit),
            "X-RateLimit-Remaining-Requests": str(rl.rpm_remaining),
            "X-RateLimit-Limit-Tokens": str(rl.tpm_limit),
            "X-RateLimit-Remaining-Tokens": str(rl.tpm_remaining),
        }
        if not rl.allowed:
            rl_headers["Retry-After"] = str(max(1, int(rl.retry_after_seconds)))
            self._record_failed_trace(
                req_id, tenant_id, request.model, "rate_limiter", "none", "rate_limit", 429,
                est_prompt_tokens, 0, _rel_ms(), 0.0, rl.reason or "Rate limit exceeded", spans
            )
            raise GatewayError(429, rl.reason or "Rate limit exceeded", headers=rl_headers)

        # 2. Budget Check
        s0 = _rel_ms()
        budget_status = await self.budget.check_and_reserve(tenant_id)
        spans.append(
            TraceSpan(
                name="budget_guard",
                start_ms=s0,
                duration_ms=round(_rel_ms() - s0, 3),
                status="ok" if not budget_status.exceeded else "error",
                attributes={
                    "spent_usd": budget_status.spent_usd,
                    "limit_usd": budget_status.daily_limit_usd,
                },
            )
        )
        if budget_status.exceeded:
            self._record_failed_trace(
                req_id, tenant_id, request.model, "budget_guard", "none", "budget", 402,
                est_prompt_tokens, 0, _rel_ms(), 0.0, "Tenant daily USD budget exceeded", spans
            )
            raise GatewayError(402, "Tenant daily USD budget exceeded", headers=rl_headers)

        # 3. PII Redaction
        s0 = _rel_ms()
        should_redact = (
            request.redact_pii if request.redact_pii is not None else self.settings.enable_pii_redaction
        )
        working_messages = request.messages
        pii_count = 0
        pii_entities: dict[str, int] = {}
        if should_redact:
            redaction = self.pii.redact_messages(request.messages)
            working_messages = redaction.messages
            pii_count = redaction.redacted_count
            pii_entities = redaction.entity_counts
        spans.append(
            TraceSpan(
                name="pii_redaction",
                start_ms=s0,
                duration_ms=round(_rel_ms() - s0, 3),
                status="ok" if should_redact else "skipped",
                attributes={"redacted_count": pii_count, "entities": pii_entities},
            )
        )
        sanitized_request = request.model_copy(update={"messages": working_messages})

        # 4. Semantic Cache Lookup
        s0 = _rel_ms()
        cache_enabled = (
            self.settings.enable_semantic_cache
            and not request.bypass_cache
            and request.temperature <= 0.4
            and not request.tools
        )
        cache_scope = request.routing_strategy or request.model
        if cache_enabled:
            lookup = self.cache.lookup(working_messages, scope=cache_scope)
        else:
            lookup = None
        if lookup and lookup.hit and lookup.response is not None:
            spans.append(
                TraceSpan(
                    name="semantic_cache",
                    start_ms=s0,
                    duration_ms=round(_rel_ms() - s0, 3),
                    status="hit",
                    attributes={"layer": lookup.layer, "similarity": lookup.similarity},
                )
            )
            cached_resp = lookup.response
            total_ms = _rel_ms()
            p_tok = cached_resp.usage.prompt_tokens
            c_tok = cached_resp.usage.completion_tokens
            baseline_usd = self._baseline_cost(p_tok, c_tok)
            cached_resp.id = req_id
            cached_resp.created = int(time.time())
            cached_resp.x_gateway = GatewayMetadata(
                request_id=req_id,
                selected_provider="semantic-cache",
                selected_model=cached_resp.model,
                strategy_used=cache_scope,
                complexity_score=0.0,
                cache_hit=True,
                cache_layer=lookup.layer,  # type: ignore[arg-type]
                cache_similarity=lookup.similarity,
                fallback_attempts=0,
                pii_redacted_count=pii_count,
                estimated_cost_usd=0.0,
                baseline_cost_usd=baseline_usd,
                cost_saved_usd=baseline_usd,
                gateway_overhead_ms=round(total_ms, 3),
                upstream_latency_ms=0.0,
                total_latency_ms=round(total_ms, 3),
                is_simulated=cached_resp.x_gateway.is_simulated if cached_resp.x_gateway else False,
            )
            self._persist_trace(
                req_id=req_id,
                tenant_id=tenant_id,
                requested_model=request.model,
                selected_provider="semantic-cache",
                selected_model=cached_resp.model,
                strategy=cache_scope,
                status_code=200,
                cache_hit=True,
                cache_layer=lookup.layer,
                fallback_count=0,
                pii_count=pii_count,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=0.0,
                baseline_cost_usd=baseline_usd,
                overhead_ms=total_ms,
                total_ms=total_ms,
                complexity=0.0,
                is_simulated=cached_resp.x_gateway.is_simulated if cached_resp.x_gateway else False,
                spans=spans,
            )
            rl_headers["X-LLMRouter-Cache"] = f"HIT-{lookup.layer.upper()}"
            return cached_resp, rl_headers

        spans.append(
            TraceSpan(
                name="semantic_cache",
                start_ms=s0,
                duration_ms=round(_rel_ms() - s0, 3),
                status="ok" if cache_enabled else "skipped",
                attributes={"hit": False},
            )
        )

        # 5. Intelligent Routing
        s0 = _rel_ms()
        decision = self.router.rank_candidates(
            sanitized_request,
            self.providers,
            self.breakers,
            default_strategy=self.catalog.routing.default_strategy,
        )
        spans.append(
            TraceSpan(
                name="intelligent_routing",
                start_ms=s0,
                duration_ms=round(_rel_ms() - s0, 3),
                status="ok" if decision.candidates else "error",
                attributes={
                    "strategy": decision.strategy,
                    "complexity": decision.complexity_score,
                    "candidates": [c.id for c in decision.candidates],
                    "scores": decision.scores,
                },
            )
        )
        if not decision.candidates:
            self._record_failed_trace(
                req_id, tenant_id, request.model, "none", "none", decision.strategy, 503,
                decision.prompt_tokens, 0, _rel_ms(), decision.complexity_score,
                "No healthy providers available (all disabled or circuits open)", spans
            )
            raise GatewayError(503, "No healthy providers available for request", headers=rl_headers)

        # 6. Dispatch with Retries & Automatic Fallback
        routing_cfg = self.catalog.routing
        candidates = decision.candidates if routing_cfg.fallback_enabled else decision.candidates[:1]
        fallback_attempts = 0
        chosen_provider: ProviderConfig | None = None
        provider_resp: ProviderResponse | None = None
        last_error: ProviderCallError | None = None

        for idx, candidate in enumerate(candidates):
            if idx > 0:
                fallback_attempts += 1
            breaker = self.breakers[candidate.id]
            max_attempts = 1 + routing_cfg.max_retries_per_provider

            for attempt in range(max_attempts):
                sp_start = _rel_ms()
                try:
                    provider_resp = await self.dispatcher.invoke(
                        candidate, sanitized_request, decision.prompt_tokens
                    )
                    breaker.record_success()
                    self.metrics.set_circuit_state(candidate.id, breaker.snapshot().state)
                    self.latency_tracker.observe(candidate.id, provider_resp.upstream_latency_ms)
                    spans.append(
                        TraceSpan(
                            name=f"provider:{candidate.id}",
                            start_ms=sp_start,
                            duration_ms=round(_rel_ms() - sp_start, 3),
                            status="ok",
                            attributes={"attempt": attempt + 1, "model": candidate.model_name},
                        )
                    )
                    chosen_provider = candidate
                    break
                except ProviderCallError as exc:
                    last_error = exc
                    breaker.record_failure()
                    self.metrics.set_circuit_state(candidate.id, breaker.snapshot().state)
                    spans.append(
                        TraceSpan(
                            name=f"provider:{candidate.id}",
                            start_ms=sp_start,
                            duration_ms=round(_rel_ms() - sp_start, 3),
                            status="error",
                            attributes={
                                "attempt": attempt + 1,
                                "error": str(exc)[:160],
                                "circuit_state": breaker.snapshot().state,
                            },
                        )
                    )
                    if not exc.retryable or attempt + 1 >= max_attempts:
                        break
                    delay = compute_backoff_seconds(
                        attempt,
                        base=routing_cfg.base_backoff_seconds,
                        cap=routing_cfg.max_backoff_seconds,
                    )
                    await asyncio.sleep(delay)

            if chosen_provider is not None and provider_resp is not None:
                break

        if chosen_provider is None or provider_resp is None:
            msg = str(last_error) if last_error else "All provider attempts failed"
            code = last_error.status_code if last_error else 502
            self._record_failed_trace(
                req_id, tenant_id, request.model, candidates[-1].id, candidates[-1].model_name,
                decision.strategy, code, decision.prompt_tokens, fallback_attempts,
                _rel_ms(), decision.complexity_score, msg, spans
            )
            raise GatewayError(code, msg, headers=rl_headers)

        # 7. Token & Cost Accounting
        cost_usd = calculate_cost_usd(
            provider_resp.prompt_tokens,
            provider_resp.completion_tokens,
            chosen_provider.input_cost_per_1m,
            chosen_provider.output_cost_per_1m,
        )
        baseline_usd = self._baseline_cost(provider_resp.prompt_tokens, provider_resp.completion_tokens)
        await self.budget.record_spend(tenant_id, cost_usd)

        total_ms = _rel_ms()
        overhead_ms = max(0.05, total_ms - provider_resp.upstream_latency_ms)

        response = ChatCompletionResponse(
            id=req_id,
            model=chosen_provider.model_name,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=provider_resp.content),
                    finish_reason=provider_resp.finish_reason,  # type: ignore[arg-type]
                )
            ],
            usage=UsageInfo(
                prompt_tokens=provider_resp.prompt_tokens,
                completion_tokens=provider_resp.completion_tokens,
                total_tokens=provider_resp.prompt_tokens + provider_resp.completion_tokens,
            ),
            x_gateway=GatewayMetadata(
                request_id=req_id,
                selected_provider=chosen_provider.id,
                selected_model=chosen_provider.model_name,
                strategy_used=decision.strategy,
                complexity_score=decision.complexity_score,
                cache_hit=False,
                cache_layer="none",
                fallback_attempts=fallback_attempts,
                pii_redacted_count=pii_count,
                estimated_cost_usd=cost_usd,
                baseline_cost_usd=baseline_usd,
                cost_saved_usd=round(max(0.0, baseline_usd - cost_usd), 8),
                gateway_overhead_ms=round(overhead_ms, 3),
                upstream_latency_ms=round(provider_resp.upstream_latency_ms, 3),
                total_latency_ms=round(total_ms, 3),
                is_simulated=provider_resp.is_simulated,
            ),
        )

        if cache_enabled:
            self.cache.store(working_messages, response, scope=cache_scope)

        self._persist_trace(
            req_id=req_id,
            tenant_id=tenant_id,
            requested_model=request.model,
            selected_provider=chosen_provider.id,
            selected_model=chosen_provider.model_name,
            strategy=decision.strategy,
            status_code=200,
            cache_hit=False,
            cache_layer="none",
            fallback_count=fallback_attempts,
            pii_count=pii_count,
            prompt_tokens=provider_resp.prompt_tokens,
            completion_tokens=provider_resp.completion_tokens,
            cost_usd=cost_usd,
            baseline_cost_usd=baseline_usd,
            overhead_ms=overhead_ms,
            total_ms=total_ms,
            complexity=decision.complexity_score,
            is_simulated=provider_resp.is_simulated,
            spans=spans,
        )
        rl_headers["X-LLMRouter-Cache"] = "MISS"
        rl_headers["X-LLMRouter-Provider"] = chosen_provider.id
        return response, rl_headers

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        tenant_id: str,
    ) -> AsyncGenerator[str, None]:
        """Execute completion and emit OpenAI-compatible SSE chunks."""
        resp, _ = await self.handle_chat_completion(request.model_copy(update={"stream": False}), tenant_id)
        text = str(resp.choices[0].message.content)
        words = text.split(" ")
        for idx, word in enumerate(words):
            delta = word if idx == 0 else " " + word
            chunk = {
                "id": resp.id,
                "object": "chat.completion.chunk",
                "created": resp.created,
                "model": resp.model,
                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.005)
        final_chunk = {
            "id": resp.id,
            "object": "chat.completion.chunk",
            "created": resp.created,
            "model": resp.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "x_gateway": resp.x_gateway.model_dump() if resp.x_gateway else None,
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    def handle_embeddings(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Compute local 384-d normalized embeddings (CPU-friendly, zero API keys)."""
        inputs = [request.input] if isinstance(request.input, str) else list(request.input)
        data = []
        total_tokens = 0
        for idx, item in enumerate(inputs):
            total_tokens += count_text_tokens(item)
            vec = compute_local_embedding(item, dim=384)
            data.append(EmbeddingData(index=idx, embedding=[round(float(x), 6) for x in vec]))
        return EmbeddingResponse(
            data=data,
            model=request.model,
            usage=UsageInfo(prompt_tokens=total_tokens, completion_tokens=0, total_tokens=total_tokens),
        )

    def _persist_trace(
        self,
        *,
        req_id: str,
        tenant_id: str,
        requested_model: str,
        selected_provider: str,
        selected_model: str,
        strategy: str,
        status_code: int,
        cache_hit: bool,
        cache_layer: str,
        fallback_count: int,
        pii_count: int,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        baseline_cost_usd: float,
        overhead_ms: float,
        total_ms: float,
        complexity: float,
        is_simulated: bool,
        spans: list[TraceSpan],
        error_message: str | None = None,
    ) -> None:
        self.metrics.observe_request(
            provider=selected_provider,
            strategy=strategy,
            status_code=status_code,
            cache_hit=cache_hit,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=total_ms,
        )
        self.storage.save_trace(
            RequestTraceRecord(
                request_id=req_id,
                timestamp=time.time(),
                tenant_id=tenant_id,
                requested_model=requested_model,
                selected_provider=selected_provider,
                selected_model=selected_model,
                strategy=strategy,
                status_code=status_code,
                cache_hit=cache_hit,
                cache_layer=cache_layer,
                fallback_count=fallback_count,
                pii_redacted_count=pii_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                baseline_cost_usd=baseline_cost_usd,
                gateway_overhead_ms=round(overhead_ms, 3),
                total_latency_ms=round(total_ms, 3),
                complexity_score=complexity,
                is_simulated=is_simulated,
                error_message=error_message,
                spans=spans,
            )
        )

    def _record_failed_trace(
        self,
        req_id: str,
        tenant_id: str,
        requested_model: str,
        selected_provider: str,
        selected_model: str,
        strategy: str,
        status_code: int,
        prompt_tokens: int,
        fallback_count: int,
        total_ms: float,
        complexity: float,
        error_message: str,
        spans: list[TraceSpan],
    ) -> None:
        self._persist_trace(
            req_id=req_id,
            tenant_id=tenant_id,
            requested_model=requested_model,
            selected_provider=selected_provider,
            selected_model=selected_model,
            strategy=strategy,
            status_code=status_code,
            cache_hit=False,
            cache_layer="none",
            fallback_count=fallback_count,
            pii_count=0,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            cost_usd=0.0,
            baseline_cost_usd=0.0,
            overhead_ms=total_ms,
            total_ms=total_ms,
            complexity=complexity,
            is_simulated=False,
            spans=spans,
            error_message=error_message,
        )

    def list_provider_statuses(self) -> list[dict[str, Any]]:
        out = []
        for p in self.providers:
            snap = self.breakers[p.id].snapshot()
            fault = self.dispatcher.get_fault(p.id)
            out.append(
                {
                    "id": p.id,
                    "display_name": p.display_name,
                    "provider_type": p.provider_type,
                    "model_name": p.model_name,
                    "tier": p.tier,
                    "enabled": p.enabled,
                    "quality_score": p.quality_score,
                    "ewma_latency_ms": round(self.latency_tracker.get_ms(p), 2),
                    "input_cost_per_1m": p.input_cost_per_1m,
                    "output_cost_per_1m": p.output_cost_per_1m,
                    "max_context_tokens": p.max_context_tokens,
                    "has_api_key": True if p.provider_type == "offline_sim" or not p.api_key_env else bool(p.resolve_api_key()),
                    "circuit_state": snap.state,
                    "consecutive_failures": snap.consecutive_failures,
                    "total_failures": snap.total_failures,
                    "total_successes": snap.total_successes,
                    "cooldown_remaining_s": snap.cooldown_remaining_s,
                    "simulate_failure_rate": fault.simulate_failure_rate,
                    "simulate_extra_latency_ms": fault.simulate_extra_latency_ms,
                }
            )
        return out

    async def run_benchmark(self, iterations: int = 50, warmup: int = 5) -> dict[str, Any]:
        """Measure actual gateway overhead, cache speedup, and routing cost savings."""
        sample_prompts = [
            "Summarize HTTP 429 retry best practices in one sentence.",
            "Classify sentiment of: The deployment pipeline ran fast and reliably.",
            "Write a Python binary search function with edge case handling and complexity analysis.",
            "Prove why consistent hashing reduces cache invalidation during cluster scaling step-by-step.",
            "Explain how circuit breakers prevent cascading failures in microservices.",
        ]

        # Warmup
        for i in range(warmup):
            req = ChatCompletionRequest(
                model="auto",
                messages=[ChatMessage(role="user", content=sample_prompts[i % len(sample_prompts)])],
                bypass_cache=True,
            )
            await self.handle_chat_completion(req, "sk-demo-local")

        miss_overheads: list[float] = []
        miss_totals: list[float] = []
        routed_costs: list[float] = []
        baseline_costs: list[float] = []

        for i in range(iterations):
            prompt = f"{sample_prompts[i % len(sample_prompts)]} [bench-nonce-{i}]"
            req = ChatCompletionRequest(
                model="auto",
                messages=[ChatMessage(role="user", content=prompt)],
                bypass_cache=True,
            )
            resp, _ = await self.handle_chat_completion(req, "sk-demo-local")
            assert resp.x_gateway is not None
            miss_overheads.append(resp.x_gateway.gateway_overhead_ms)
            miss_totals.append(resp.x_gateway.total_latency_ms)
            routed_costs.append(resp.x_gateway.estimated_cost_usd)
            baseline_costs.append(resp.x_gateway.baseline_cost_usd)

        # Measure semantic cache hits on repeated queries
        cache_latencies: list[float] = []
        seed_prompt = "Explain token bucket rate limiting with burst allowance."
        await self.handle_chat_completion(
            ChatCompletionRequest(model="auto", messages=[ChatMessage(role="user", content=seed_prompt)]),
            "sk-demo-local",
        )
        for _ in range(min(20, iterations)):
            resp, _ = await self.handle_chat_completion(
                ChatCompletionRequest(model="auto", messages=[ChatMessage(role="user", content=seed_prompt)]),
                "sk-demo-local",
            )
            assert resp.x_gateway is not None
            cache_latencies.append(resp.x_gateway.total_latency_ms)

        def _pct(vals: list[float], p: float) -> float:
            s = sorted(vals)
            idx = min(len(s) - 1, int(p * len(s)))
            return round(s[idx], 3)

        total_routed = sum(routed_costs)
        total_base = sum(baseline_costs)
        savings_pct = ((total_base - total_routed) / total_base * 100.0) if total_base > 0 else 0.0
        avg_miss = sum(miss_totals) / len(miss_totals)
        avg_hit = sum(cache_latencies) / len(cache_latencies)

        return {
            "iterations": iterations,
            "is_simulated_upstream": True,
            "gateway_overhead_p50_ms": _pct(miss_overheads, 0.50),
            "gateway_overhead_p95_ms": _pct(miss_overheads, 0.95),
            "end_to_end_miss_avg_ms": round(avg_miss, 3),
            "cache_hit_avg_ms": round(avg_hit, 3),
            "cache_speedup_factor": round(avg_miss / max(0.01, avg_hit), 2),
            "routed_cost_usd": round(total_routed, 6),
            "baseline_cost_usd": round(total_base, 6),
            "cost_savings_pct": round(savings_pct, 2),
        }
