"""FastAPI application exposing OpenAI-compatible gateway and observability APIs."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from llm_router import __version__
from llm_router.config import GatewaySettings
from llm_router.gateway import GatewayError, LLMGateway
from llm_router.models import (
    BenchmarkRunRequest,
    ChatCompletionRequest,
    EmbeddingRequest,
    ProviderPatchRequest,
    TenantPolicyUpdate,
)


def create_app(settings: GatewaySettings | None = None) -> FastAPI:
    """Create configured FastAPI app instance."""
    gw_settings = settings or GatewaySettings()
    gateway = LLMGateway(settings=gw_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.gateway = gateway
        try:
            yield
        finally:
            await gateway.shutdown()

    app = FastAPI(
        title="LLMRouter",
        description="Open-source AI Model Gateway with intelligent routing, semantic caching, circuit breakers, PII redaction, and observability.",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- OpenAI-Compatible Endpoints ----

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": p.model_name,
                    "object": "model",
                    "owned_by": p.provider_type,
                    "provider_id": p.id,
                    "tier": p.tier,
                    "enabled": p.enabled,
                }
                for p in gateway.providers
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        authorization: str | None = Header(default=None),
        x_routing_strategy: str | None = Header(default=None),
    ):
        try:
            tenant_id = gateway.resolve_tenant(authorization)
            if x_routing_strategy and not body.routing_strategy:
                if x_routing_strategy in {"auto", "balanced", "cost", "latency", "quality"}:
                    body = body.model_copy(update={"routing_strategy": x_routing_strategy})
            if body.stream:
                return StreamingResponse(
                    gateway.stream_chat_completion(body, tenant_id),
                    media_type="text/event-stream",
                )
            resp, headers = await gateway.handle_chat_completion(body, tenant_id)
            return JSONResponse(content=resp.model_dump(), headers=headers)
        except GatewayError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": {"message": exc.message, "type": "gateway_error", "code": exc.status_code}},
                headers=exc.headers,
            )

    @app.post("/v1/embeddings")
    async def embeddings(
        body: EmbeddingRequest,
        authorization: str | None = Header(default=None),
    ):
        try:
            gateway.resolve_tenant(authorization)
            return gateway.handle_embeddings(body)
        except GatewayError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    # ---- Observability & Control Plane APIs ----

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        providers = gateway.list_provider_statuses()
        healthy = sum(1 for p in providers if p["enabled"] and p["circuit_state"] != "open")
        return {
            "status": "ok",
            "version": __version__,
            "healthy_providers": healthy,
            "total_providers": len(providers),
            "pii_redaction_enabled": gateway.settings.enable_pii_redaction,
            "semantic_cache_enabled": gateway.settings.enable_semantic_cache,
        }

    @app.get("/api/v1/metrics/summary")
    async def metrics_summary() -> dict[str, Any]:
        summary = gateway.storage.summary_stats()
        summary["cache"] = gateway.cache.stats()
        return summary

    @app.get("/api/v1/traces")
    async def list_traces(limit: int = 50, provider_id: str | None = None) -> dict[str, Any]:
        traces = gateway.storage.list_traces(limit=min(max(limit, 1), 200), provider_id=provider_id)
        return {"traces": [t.model_dump() for t in traces]}

    @app.get("/api/v1/providers")
    async def get_providers() -> dict[str, Any]:
        return {"providers": gateway.list_provider_statuses()}

    @app.patch("/api/v1/providers/{provider_id}")
    async def patch_provider(provider_id: str, body: ProviderPatchRequest) -> dict[str, Any]:
        target = next((p for p in gateway.providers if p.id == provider_id), None)
        if not target:
            raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")
        if body.enabled is not None:
            target.enabled = body.enabled
        if body.simulate_failure_rate is not None or body.simulate_extra_latency_ms is not None:
            gateway.dispatcher.set_fault(
                provider_id,
                failure_rate=body.simulate_failure_rate,
                extra_latency_ms=body.simulate_extra_latency_ms,
            )
        if body.circuit_action == "reset":
            gateway.breakers[provider_id].reset()
            gateway.metrics.set_circuit_state(provider_id, "closed")
        elif body.circuit_action == "trip":
            gateway.breakers[provider_id].trip()
            gateway.metrics.set_circuit_state(provider_id, "open")
        return {"provider": next(p for p in gateway.list_provider_statuses() if p["id"] == provider_id)}

    @app.get("/api/v1/cache")
    async def get_cache_stats() -> dict[str, Any]:
        return gateway.cache.stats()

    @app.delete("/api/v1/cache")
    async def clear_cache() -> dict[str, Any]:
        cleared = gateway.cache.clear()
        return {"cleared": cleared}

    @app.get("/api/v1/tenants")
    async def get_tenants() -> dict[str, Any]:
        keys = sorted(gateway.settings.parsed_api_keys())
        statuses = gateway.budget.all_statuses(extra_tenants=keys)
        items = []
        for s in statuses:
            rpm, tpm = gateway.rate_limiter.get_limits(s.tenant_id)
            items.append(
                {
                    "tenant_id": s.tenant_id,
                    "rpm_limit": rpm,
                    "tpm_limit": tpm,
                    "daily_limit_usd": s.daily_limit_usd,
                    "spent_usd": s.spent_usd,
                    "remaining_usd": s.remaining_usd,
                    "utilization_pct": s.utilization_pct,
                    "warning": s.warning,
                    "exceeded": s.exceeded,
                }
            )
        return {"tenants": items}

    @app.put("/api/v1/tenants/{tenant_id}")
    async def update_tenant(tenant_id: str, body: TenantPolicyUpdate) -> dict[str, Any]:
        gateway.rate_limiter.set_limits(tenant_id, body.rpm_limit, body.tpm_limit)
        gateway.budget.set_budget(tenant_id, body.daily_budget_usd)
        gateway.storage.save_tenant_policy(tenant_id, body.rpm_limit, body.tpm_limit, body.daily_budget_usd)
        return {"status": "updated", "tenant_id": tenant_id}

    @app.post("/api/v1/benchmarks/run")
    async def run_benchmarks(body: BenchmarkRunRequest) -> dict[str, Any]:
        return await gateway.run_benchmark(iterations=body.iterations, warmup=body.warmup_iterations)

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(content=gateway.metrics.export_prometheus(), media_type="text/plain; version=0.0.4")

    # ---- Optional Built Frontend Static Serving ----
    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith(("api/", "v1/", "metrics")):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
