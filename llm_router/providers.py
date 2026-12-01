"""Model provider adapters: OpenAI-compatible HTTP, Anthropic Messages, Ollama, and OfflineSim."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx

from llm_router.config import ProviderConfig
from llm_router.models import ChatCompletionRequest
from llm_router.tokenizer import count_text_tokens, extract_text


class ProviderCallError(Exception):
    """Raised when an upstream provider call fails or times out."""

    def __init__(self, message: str, status_code: int = 502, retryable: bool = True) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class ProviderFaultConfig:
    """Runtime fault injection settings for resilience testing & demos."""

    simulate_failure_rate: float = 0.0
    simulate_extra_latency_ms: float = 0.0


@dataclass
class ProviderResponse:
    """Normalized provider response returned to the gateway."""

    content: str
    prompt_tokens: int
    completion_tokens: int
    upstream_latency_ms: float
    finish_reason: str = "stop"
    is_simulated: bool = False


class ProviderDispatcher:
    """Dispatches normalized chat requests to local, external, or offline simulation backends."""

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self._client = httpx.AsyncClient(timeout=timeout_seconds)
        self._faults: dict[str, ProviderFaultConfig] = {}

    def get_fault(self, provider_id: str) -> ProviderFaultConfig:
        return self._faults.setdefault(provider_id, ProviderFaultConfig())

    def set_fault(
        self,
        provider_id: str,
        failure_rate: float | None = None,
        extra_latency_ms: float | None = None,
    ) -> ProviderFaultConfig:
        cfg = self.get_fault(provider_id)
        if failure_rate is not None:
            cfg.simulate_failure_rate = failure_rate
        if extra_latency_ms is not None:
            cfg.simulate_extra_latency_ms = extra_latency_ms
        return cfg

    async def close(self) -> None:
        await self._client.aclose()

    async def invoke(
        self,
        provider: ProviderConfig,
        request: ChatCompletionRequest,
        prompt_tokens: int,
    ) -> ProviderResponse:
        """Execute completion request against the configured provider adapter."""
        fault = self.get_fault(provider.id)
        if fault.simulate_extra_latency_ms > 0:
            await asyncio.sleep(fault.simulate_extra_latency_ms / 1000.0)
        if fault.simulate_failure_rate > 0 and random.random() < fault.simulate_failure_rate:
            raise ProviderCallError(
                f"Simulated upstream 503 failure on provider '{provider.id}'",
                status_code=503,
                retryable=True,
            )

        if provider.provider_type == "offline_sim":
            return await self._invoke_offline_sim(provider, request, prompt_tokens)
        if provider.provider_type == "openai_compatible":
            return await self._invoke_openai_compatible(provider, request, prompt_tokens)
        if provider.provider_type == "anthropic":
            return await self._invoke_anthropic(provider, request, prompt_tokens)
        raise ProviderCallError(f"Unsupported provider type: {provider.provider_type}", 400, False)

    async def _invoke_offline_sim(
        self,
        provider: ProviderConfig,
        request: ChatCompletionRequest,
        prompt_tokens: int,
    ) -> ProviderResponse:
        """Deterministic CPU-friendly simulator for offline demos & benchmarks."""
        t0 = time.perf_counter()
        # Scale simulated latency realistically by tier while keeping tests snappy
        sim_delay_s = min(0.08, provider.base_latency_ms / 2500.0)
        await asyncio.sleep(sim_delay_s)

        user_prompt = extract_text(request.messages[-1].content).strip()
        preview = user_prompt[:140] + ("..." if len(user_prompt) > 140 else "")

        if provider.tier == "reasoning":
            reply = (
                f"[OfflineSim:{provider.model_name} | Simulated Response] "
                f"Structured analysis for: \"{preview}\". "
                "1) Decomposed constraints and edge cases. "
                "2) Verified invariant bounds and time/space trade-offs. "
                "3) Recommended production implementation with deterministic fallbacks."
            )
        elif provider.tier == "balanced":
            reply = (
                f"[OfflineSim:{provider.model_name} | Simulated Response] "
                f"Balanced response to \"{preview}\": "
                "Executed multi-step synthesis with moderate context depth and concise actionable output."
            )
        else:
            reply = (
                f"[OfflineSim:{provider.model_name} | Simulated Response] "
                f"Fast-tier answer for \"{preview}\"."
            )

        completion_tokens = count_text_tokens(reply)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ProviderResponse(
            content=reply,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            upstream_latency_ms=round(elapsed_ms, 2),
            is_simulated=True,
        )

    async def _invoke_openai_compatible(
        self,
        provider: ProviderConfig,
        request: ChatCompletionRequest,
        prompt_tokens: int,
    ) -> ProviderResponse:
        if not provider.base_url:
            raise ProviderCallError("Missing base_url for openai_compatible provider", 500, False)
        url = provider.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = provider.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict = {
            "model": provider.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
        if request.response_format:
            payload["response_format"] = request.response_format

        t0 = time.perf_counter()
        try:
            resp = await self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderCallError(f"Timeout calling {provider.id}: {exc}", 504, True) from exc
        except httpx.HTTPError as exc:
            raise ProviderCallError(f"Network error calling {provider.id}: {exc}", 502, True) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            retryable = resp.status_code in {408, 429, 500, 502, 503, 504}
            raise ProviderCallError(
                f"Provider {provider.id} HTTP {resp.status_code}: {resp.text[:250]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        choices = data.get("choices") or []
        content = ""
        finish_reason = "stop"
        if choices:
            content = choices[0].get("message", {}).get("content", "") or ""
            finish_reason = choices[0].get("finish_reason") or "stop"
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or prompt_tokens)
        c_tok = int(usage.get("completion_tokens") or count_text_tokens(content))
        return ProviderResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            upstream_latency_ms=round(elapsed_ms, 2),
            finish_reason=finish_reason,
            is_simulated=False,
        )

    async def _invoke_anthropic(
        self,
        provider: ProviderConfig,
        request: ChatCompletionRequest,
        prompt_tokens: int,
    ) -> ProviderResponse:
        api_key = provider.resolve_api_key()
        if not api_key:
            raise ProviderCallError(f"Missing API key env '{provider.api_key_env}'", 401, False)
        url = (provider.base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"

        system_parts: list[str] = []
        messages_payload: list[dict] = []
        for m in request.messages:
            txt = extract_text(m.content)
            if m.role == "system":
                system_parts.append(txt)
            else:
                role = "assistant" if m.role == "assistant" else "user"
                messages_payload.append({"role": role, "content": txt})

        payload: dict = {
            "model": provider.model_name,
            "max_tokens": request.max_tokens or 512,
            "temperature": request.temperature,
            "messages": messages_payload or [{"role": "user", "content": ""}],
        }
        if system_parts:
            payload["system"] = "\n".join(system_parts)

        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        t0 = time.perf_counter()
        try:
            resp = await self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderCallError(f"Timeout calling {provider.id}: {exc}", 504, True) from exc
        except httpx.HTTPError as exc:
            raise ProviderCallError(f"Network error calling {provider.id}: {exc}", 502, True) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            retryable = resp.status_code in {408, 429, 500, 502, 503, 504}
            raise ProviderCallError(
                f"Anthropic {provider.id} HTTP {resp.status_code}: {resp.text[:250]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        blocks = data.get("content") or []
        text = "\n".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = data.get("usage") or {}
        p_tok = int(usage.get("input_tokens") or prompt_tokens)
        c_tok = int(usage.get("output_tokens") or count_text_tokens(text))
        return ProviderResponse(
            content=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            upstream_latency_ms=round(elapsed_ms, 2),
            is_simulated=False,
        )
