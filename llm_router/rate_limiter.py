"""Token-bucket rate limiter enforcing per-tenant RPM and TPM quotas."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass


@dataclass
class RateLimitDecision:
    """Result of evaluating a tenant's rate limits."""

    allowed: bool
    rpm_limit: int
    rpm_remaining: int
    tpm_limit: int
    tpm_remaining: int
    retry_after_seconds: float = 0.0
    reason: str | None = None


@dataclass
class _Bucket:
    capacity: float
    tokens: float
    refill_per_sec: float
    last_refill: float

    def refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_refill = now


class TokenBucketRateLimiter:
    """Thread/async-safe dual token bucket (RPM + TPM) per tenant."""

    def __init__(self, default_rpm: int = 120, default_tpm: int = 200_000) -> None:
        self._default_rpm = default_rpm
        self._default_tpm = default_tpm
        self._rpm_buckets: dict[str, _Bucket] = {}
        self._tpm_buckets: dict[str, _Bucket] = {}
        self._limits: dict[str, tuple[int, int]] = {}
        self._lock = asyncio.Lock()

    def set_limits(self, tenant_id: str, rpm: int, tpm: int) -> None:
        """Configure or update RPM and TPM limits for a tenant."""
        self._limits[tenant_id] = (rpm, tpm)
        now = time.monotonic()
        self._rpm_buckets[tenant_id] = _Bucket(
            capacity=float(rpm), tokens=float(rpm), refill_per_sec=rpm / 60.0, last_refill=now
        )
        self._tpm_buckets[tenant_id] = _Bucket(
            capacity=float(tpm), tokens=float(tpm), refill_per_sec=tpm / 60.0, last_refill=now
        )

    def get_limits(self, tenant_id: str) -> tuple[int, int]:
        return self._limits.get(tenant_id, (self._default_rpm, self._default_tpm))

    def _ensure_buckets(self, tenant_id: str, now: float) -> tuple[_Bucket, _Bucket]:
        rpm, tpm = self.get_limits(tenant_id)
        if tenant_id not in self._rpm_buckets:
            self._rpm_buckets[tenant_id] = _Bucket(
                capacity=float(rpm), tokens=float(rpm), refill_per_sec=rpm / 60.0, last_refill=now
            )
        if tenant_id not in self._tpm_buckets:
            self._tpm_buckets[tenant_id] = _Bucket(
                capacity=float(tpm), tokens=float(tpm), refill_per_sec=tpm / 60.0, last_refill=now
            )
        return self._rpm_buckets[tenant_id], self._tpm_buckets[tenant_id]

    async def acquire(self, tenant_id: str, estimated_tokens: int) -> RateLimitDecision:
        """Check and consume 1 request token and `estimated_tokens` TPM tokens."""
        async with self._lock:
            now = time.monotonic()
            rpm_bucket, tpm_bucket = self._ensure_buckets(tenant_id, now)
            rpm_bucket.refill(now)
            tpm_bucket.refill(now)

            rpm_limit, tpm_limit = self.get_limits(tenant_id)
            req_cost = 1.0
            tok_cost = float(max(1, min(estimated_tokens, tpm_limit)))

            if rpm_bucket.tokens < req_cost:
                wait = (req_cost - rpm_bucket.tokens) / rpm_bucket.refill_per_sec
                return RateLimitDecision(
                    allowed=False,
                    rpm_limit=rpm_limit,
                    rpm_remaining=int(rpm_bucket.tokens),
                    tpm_limit=tpm_limit,
                    tpm_remaining=int(tpm_bucket.tokens),
                    retry_after_seconds=round(wait, 2),
                    reason="RPM rate limit exceeded",
                )

            if tpm_bucket.tokens < tok_cost:
                wait = (tok_cost - tpm_bucket.tokens) / tpm_bucket.refill_per_sec
                return RateLimitDecision(
                    allowed=False,
                    rpm_limit=rpm_limit,
                    rpm_remaining=int(rpm_bucket.tokens),
                    tpm_limit=tpm_limit,
                    tpm_remaining=int(tpm_bucket.tokens),
                    retry_after_seconds=round(wait, 2),
                    reason="TPM token rate limit exceeded",
                )

            rpm_bucket.tokens -= req_cost
            tpm_bucket.tokens -= tok_cost
            return RateLimitDecision(
                allowed=True,
                rpm_limit=rpm_limit,
                rpm_remaining=int(rpm_bucket.tokens),
                tpm_limit=tpm_limit,
                tpm_remaining=int(tpm_bucket.tokens),
            )
