"""SQLAlchemy persistence layer for request traces, spans, and tenant spend."""

from __future__ import annotations

import json
import time
from typing import Any

from sqlalchemy import Boolean, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from llm_router.models import RequestTraceRecord, TraceSpan


class Base(DeclarativeBase):
    pass


class TraceRow(Base):
    __tablename__ = "request_traces"

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[float] = mapped_column(Float, index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    requested_model: Mapped[str] = mapped_column(String(128))
    selected_provider: Mapped[str] = mapped_column(String(128), index=True)
    selected_model: Mapped[str] = mapped_column(String(128))
    strategy: Mapped[str] = mapped_column(String(64))
    status_code: Mapped[int] = mapped_column(Integer)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    cache_layer: Mapped[str] = mapped_column(String(32), default="none")
    fallback_count: Mapped[int] = mapped_column(Integer, default=0)
    pii_redacted_count: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    gateway_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    complexity_score: Mapped[float] = mapped_column(Float, default=0.0)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    spans_json: Mapped[str] = mapped_column(Text, default="[]")


class TenantPolicyRow(Base):
    __tablename__ = "tenant_policies"

    tenant_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    rpm_limit: Mapped[int] = mapped_column(Integer)
    tpm_limit: Mapped[int] = mapped_column(Integer)
    daily_budget_usd: Mapped[float] = mapped_column(Float)
    updated_at: Mapped[float] = mapped_column(Float)


class TraceStorage:
    """Thread-safe SQLAlchemy repository for traces and tenant governance policies."""

    def __init__(self, database_url: str = "sqlite:///./llmrouter.db") -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)

    def save_trace(self, record: RequestTraceRecord) -> None:
        spans_payload = json.dumps([s.model_dump() for s in record.spans])
        with self.SessionLocal() as session:
            row = TraceRow(
                request_id=record.request_id,
                timestamp=record.timestamp,
                tenant_id=record.tenant_id,
                requested_model=record.requested_model,
                selected_provider=record.selected_provider,
                selected_model=record.selected_model,
                strategy=record.strategy,
                status_code=record.status_code,
                cache_hit=record.cache_hit,
                cache_layer=record.cache_layer,
                fallback_count=record.fallback_count,
                pii_redacted_count=record.pii_redacted_count,
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                cost_usd=record.cost_usd,
                baseline_cost_usd=record.baseline_cost_usd,
                gateway_overhead_ms=record.gateway_overhead_ms,
                total_latency_ms=record.total_latency_ms,
                complexity_score=record.complexity_score,
                is_simulated=record.is_simulated,
                error_message=record.error_message,
                spans_json=spans_payload,
            )
            session.merge(row)
            session.commit()

    def list_traces(self, limit: int = 50, provider_id: str | None = None) -> list[RequestTraceRecord]:
        with self.SessionLocal() as session:
            stmt = select(TraceRow).order_by(TraceRow.timestamp.desc()).limit(limit)
            if provider_id:
                stmt = stmt.where(TraceRow.selected_provider == provider_id)
            rows = session.scalars(stmt).all()
            return [
                RequestTraceRecord(
                    request_id=r.request_id,
                    timestamp=r.timestamp,
                    tenant_id=r.tenant_id,
                    requested_model=r.requested_model,
                    selected_provider=r.selected_provider,
                    selected_model=r.selected_model,
                    strategy=r.strategy,
                    status_code=r.status_code,
                    cache_hit=r.cache_hit,
                    cache_layer=r.cache_layer,
                    fallback_count=r.fallback_count,
                    pii_redacted_count=r.pii_redacted_count,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                    cost_usd=r.cost_usd,
                    baseline_cost_usd=r.baseline_cost_usd,
                    gateway_overhead_ms=r.gateway_overhead_ms,
                    total_latency_ms=r.total_latency_ms,
                    complexity_score=r.complexity_score,
                    is_simulated=r.is_simulated,
                    error_message=r.error_message,
                    spans=[TraceSpan(**s) for s in json.loads(r.spans_json or "[]")],
                )
                for r in rows
            ]

    def summary_stats(self) -> dict[str, Any]:
        with self.SessionLocal() as session:
            rows = session.scalars(select(TraceRow).order_by(TraceRow.timestamp.desc()).limit(1000)).all()
            if not rows:
                return {
                    "total_requests": 0,
                    "error_count": 0,
                    "error_rate_pct": 0.0,
                    "cache_hits": 0,
                    "cache_hit_rate_pct": 0.0,
                    "total_tokens": 0,
                    "total_cost_usd": 0.0,
                    "baseline_cost_usd": 0.0,
                    "cost_saved_usd": 0.0,
                    "pii_redacted_entities": 0,
                    "fallback_count": 0,
                    "avg_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                    "avg_overhead_ms": 0.0,
                    "by_provider": [],
                    "latency_series": [],
                }

            total = len(rows)
            errors = sum(1 for r in rows if r.status_code >= 400)
            cache_hits = sum(1 for r in rows if r.cache_hit)
            total_tokens = sum(r.prompt_tokens + r.completion_tokens for r in rows)
            total_cost = sum(r.cost_usd for r in rows)
            baseline_cost = sum(r.baseline_cost_usd for r in rows)
            pii_count = sum(r.pii_redacted_count for r in rows)
            fallbacks = sum(r.fallback_count for r in rows)

            latencies = sorted(r.total_latency_ms for r in rows)
            p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))
            avg_lat = sum(latencies) / total
            avg_oh = sum(r.gateway_overhead_ms for r in rows) / total

            by_provider_map: dict[str, dict[str, Any]] = {}
            for r in rows:
                entry = by_provider_map.setdefault(
                    r.selected_provider,
                    {"provider": r.selected_provider, "requests": 0, "errors": 0, "cost_usd": 0.0, "lat_sum": 0.0},
                )
                entry["requests"] += 1
                if r.status_code >= 400:
                    entry["errors"] += 1
                entry["cost_usd"] += r.cost_usd
                entry["lat_sum"] += r.total_latency_ms

            by_provider = [
                {
                    "provider": v["provider"],
                    "requests": v["requests"],
                    "errors": v["errors"],
                    "cost_usd": round(v["cost_usd"], 6),
                    "avg_latency_ms": round(v["lat_sum"] / v["requests"], 2),
                }
                for v in sorted(by_provider_map.values(), key=lambda x: -x["requests"])
            ]

            series = [
                {
                    "id": r.request_id[-6:],
                    "latency_ms": round(r.total_latency_ms, 2),
                    "overhead_ms": round(r.gateway_overhead_ms, 2),
                    "cost_usd": round(r.cost_usd, 6),
                    "provider": r.selected_provider,
                    "cache_hit": r.cache_hit,
                }
                for r in reversed(rows[:40])
            ]

            return {
                "total_requests": total,
                "error_count": errors,
                "error_rate_pct": round(errors / total * 100.0, 2),
                "cache_hits": cache_hits,
                "cache_hit_rate_pct": round(cache_hits / total * 100.0, 2),
                "total_tokens": total_tokens,
                "total_cost_usd": round(total_cost, 6),
                "baseline_cost_usd": round(baseline_cost, 6),
                "cost_saved_usd": round(max(0.0, baseline_cost - total_cost), 6),
                "pii_redacted_entities": pii_count,
                "fallback_count": fallbacks,
                "avg_latency_ms": round(avg_lat, 2),
                "p95_latency_ms": round(latencies[p95_idx], 2),
                "avg_overhead_ms": round(avg_oh, 2),
                "by_provider": by_provider,
                "latency_series": series,
            }

    def save_tenant_policy(self, tenant_id: str, rpm: int, tpm: int, daily_budget_usd: float) -> None:
        with self.SessionLocal() as session:
            row = TenantPolicyRow(
                tenant_id=tenant_id,
                rpm_limit=rpm,
                tpm_limit=tpm,
                daily_budget_usd=daily_budget_usd,
                updated_at=time.time(),
            )
            session.merge(row)
            session.commit()

    def load_tenant_policies(self) -> list[TenantPolicyRow]:
        with self.SessionLocal() as session:
            return list(session.scalars(select(TenantPolicyRow)).all())

    def load_tenant_spend_totals(self) -> dict[str, float]:
        with self.SessionLocal() as session:
            rows = session.execute(
                select(TraceRow.tenant_id, func.sum(TraceRow.cost_usd)).group_by(TraceRow.tenant_id)
            ).all()
            return {tenant_id: float(total or 0.0) for tenant_id, total in rows}
