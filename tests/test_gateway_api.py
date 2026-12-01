"""End-to-end API, fallback, rate-limit, budget, streaming, and benchmark integration tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from llm_router.config import GatewaySettings
from llm_router.main import create_app


def _make_client(tmp_path: Path, **overrides) -> TestClient:
    db_file = tmp_path / "test_gateway.db"
    cfg = GatewaySettings(
        database_url=f"sqlite:///{db_file.as_posix()}",
        config_path="./configs/providers.yaml",
        **overrides,
    )
    app = create_app(cfg)
    return TestClient(app)


def test_chat_completion_routing_pii_and_cache(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Health check
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["healthy_providers"] >= 3

        # 1st call: PII redacted, routed, cache miss
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Email jane@acme.io about circuit breakers."}],
        }
        r1 = client.post("/v1/chat/completions", json=payload)
        assert r1.status_code == 200
        data1 = r1.json()
        assert data1["x_gateway"]["cache_hit"] is False
        assert data1["x_gateway"]["pii_redacted_count"] == 1
        assert "jane@acme.io" not in data1["choices"][0]["message"]["content"]

        # 2nd identical call: cache hit
        r2 = client.post("/v1/chat/completions", json=payload)
        assert r2.status_code == 200
        data2 = r2.json()
        assert data2["x_gateway"]["cache_hit"] is True
        assert data2["x_gateway"]["cache_layer"] == "exact"

        # Trace recorded
        traces = client.get("/api/v1/traces").json()["traces"]
        assert len(traces) >= 2
        assert len(traces[0]["spans"]) >= 4


def test_automatic_fallback_and_circuit_breaker_via_fault_injection(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Inject 100% failure into sim-fast
        patch = client.patch("/api/v1/providers/sim-fast", json={"simulate_failure_rate": 1.0})
        assert patch.status_code == 200

        # Request still succeeds by falling back to sim-balanced / sim-reasoning
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "bypass_cache": True,
                "messages": [{"role": "user", "content": "Short status check"}],
            },
        )
        assert resp.status_code == 200
        gw = resp.json()["x_gateway"]
        assert gw["selected_provider"] != "sim-fast"
        assert gw["fallback_attempts"] >= 1

        # Verify sim-fast circuit tripped open after 3 consecutive failures
        providers = {p["id"]: p for p in client.get("/api/v1/providers").json()["providers"]}
        assert providers["sim-fast"]["circuit_state"] == "open"


def test_rate_limit_and_budget_enforcement(tmp_path: Path) -> None:
    with _make_client(tmp_path, default_rpm=2, default_daily_budget_usd=0.00001) as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "sim-reasoning", "bypass_cache": True, "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r1.status_code == 200

        # Exceeded tiny budget -> 402
        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "sim-reasoning", "bypass_cache": True, "messages": [{"role": "user", "content": "Hi 2"}]},
        )
        assert r2.status_code == 402

        # Update budget high, then exceed RPM=2 -> 429
        client.put(
            "/api/v1/tenants/sk-demo-local",
            json={"rpm_limit": 2, "tpm_limit": 100000, "daily_budget_usd": 50.0},
        )
        assert client.post(
            "/v1/chat/completions",
            json={"model": "auto", "bypass_cache": True, "messages": [{"role": "user", "content": "A"}]},
        ).status_code == 200
        assert client.post(
            "/v1/chat/completions",
            json={"model": "auto", "bypass_cache": True, "messages": [{"role": "user", "content": "B"}]},
        ).status_code == 200
        r_rl = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "bypass_cache": True, "messages": [{"role": "user", "content": "C"}]},
        )
        assert r_rl.status_code == 429


def test_streaming_embeddings_prometheus_and_benchmarks(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Streaming SSE
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Stream test"}]},
        ) as s:
            body = "".join(s.iter_text())
            assert "data: [DONE]" in body
            assert "chat.completion.chunk" in body

        # Embeddings
        emb = client.post("/v1/embeddings", json={"input": ["hello world", "api gateway"]})
        assert emb.status_code == 200
        assert len(emb.json()["data"][0]["embedding"]) == 384

        # Prometheus metrics
        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "llmrouter_requests_total" in prom.text

        # Benchmark endpoint
        bench = client.post("/api/v1/benchmarks/run", json={"iterations": 20, "warmup_iterations": 2})
        assert bench.status_code == 200
        b = bench.json()
        assert b["iterations"] == 20
        assert b["cache_speedup_factor"] > 1.0
