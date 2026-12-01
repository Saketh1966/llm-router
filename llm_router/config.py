"""Configuration management for LLMRouter using Pydantic Settings and YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    """Configuration for a single model provider endpoint."""

    id: str
    display_name: str
    provider_type: Literal["offline_sim", "openai_compatible", "anthropic"]
    model_name: str
    tier: Literal["fast", "balanced", "reasoning"] = "balanced"
    base_url: str | None = None
    api_key_env: str | None = None
    quality_score: float = Field(default=0.8, ge=0.0, le=1.0)
    base_latency_ms: float = Field(default=150.0, gt=0.0)
    input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(default=0.0, ge=0.0)
    max_context_tokens: int = Field(default=32768, gt=0)
    supports_tools: bool = True
    supports_json: bool = True
    enabled: bool = True
    priority: int = 10

    def resolve_api_key(self) -> str | None:
        """Resolve upstream API key strictly from environment variables."""
        if not self.api_key_env:
            return None
        value = os.environ.get(self.api_key_env, "").strip()
        return value or None


class RoutingConfig(BaseModel):
    """Gateway routing and retry policy configuration."""

    default_strategy: Literal["auto", "balanced", "cost", "latency", "quality"] = "balanced"
    fallback_enabled: bool = True
    max_retries_per_provider: int = Field(default=2, ge=0, le=5)
    base_backoff_seconds: float = Field(default=0.05, ge=0.0)
    max_backoff_seconds: float = Field(default=1.0, ge=0.01)
    request_timeout_seconds: float = Field(default=30.0, gt=0.1)


class CircuitBreakerSettings(BaseModel):
    """Circuit breaker thresholds."""

    failure_threshold: int = Field(default=3, ge=1)
    recovery_timeout_seconds: float = Field(default=15.0, gt=0.1)
    half_open_max_calls: int = Field(default=1, ge=1)


class GatewaySettings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="LLMROUTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    env: str = "development"
    database_url: str = "sqlite:///./llmrouter.db"
    config_path: str = "./configs/providers.yaml"
    api_keys: str = "sk-demo-local"

    enable_pii_redaction: bool = True
    enable_semantic_cache: bool = True
    cache_similarity_threshold: float = Field(default=0.90, ge=0.5, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)

    default_rpm: int = Field(default=120, ge=1)
    default_tpm: int = Field(default=200000, ge=1)
    default_daily_budget_usd: float = Field(default=10.0, ge=0.0)

    def parsed_api_keys(self) -> set[str]:
        """Return configured gateway API keys."""
        keys = {k.strip() for k in self.api_keys.split(",") if k.strip()}
        return keys or {"sk-demo-local"}


class LoadedCatalog(BaseModel):
    """Combined YAML catalog containing routing, breaker, and provider definitions."""

    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    circuit_breaker: CircuitBreakerSettings = Field(default_factory=CircuitBreakerSettings)
    providers: list[ProviderConfig] = Field(default_factory=list)


def default_catalog() -> LoadedCatalog:
    """Return built-in fallback catalog when YAML file is absent."""
    return LoadedCatalog(
        providers=[
            ProviderConfig(
                id="sim-fast",
                display_name="OfflineSim Flash (Demo)",
                provider_type="offline_sim",
                model_name="sim-fast",
                tier="fast",
                quality_score=0.72,
                base_latency_ms=45.0,
                input_cost_per_1m=0.10,
                output_cost_per_1m=0.30,
                max_context_tokens=32768,
                priority=1,
            ),
            ProviderConfig(
                id="sim-balanced",
                display_name="OfflineSim Pro (Demo)",
                provider_type="offline_sim",
                model_name="sim-balanced",
                tier="balanced",
                quality_score=0.86,
                base_latency_ms=110.0,
                input_cost_per_1m=0.80,
                output_cost_per_1m=2.40,
                max_context_tokens=128000,
                priority=2,
            ),
            ProviderConfig(
                id="sim-reasoning",
                display_name="OfflineSim Reasoner (Demo)",
                provider_type="offline_sim",
                model_name="sim-reasoning",
                tier="reasoning",
                quality_score=0.96,
                base_latency_ms=210.0,
                input_cost_per_1m=3.00,
                output_cost_per_1m=12.00,
                max_context_tokens=200000,
                priority=3,
            ),
        ]
    )


def load_catalog(config_path: str | Path | None = None) -> LoadedCatalog:
    """Load providers and policies safely from YAML."""
    if not config_path:
        return default_catalog()
    path = Path(config_path)
    if not path.exists():
        return default_catalog()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return LoadedCatalog.model_validate(raw)
