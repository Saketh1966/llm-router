"""Resilience primitives: per-provider circuit breaker & jittered exponential backoff."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Literal


CircuitState = Literal["closed", "open", "half_open"]


@dataclass
class CircuitSnapshot:
    """Observable circuit breaker state for a single provider."""

    provider_id: str
    state: CircuitState
    consecutive_failures: int
    total_failures: int
    total_successes: int
    opened_at: float | None
    cooldown_remaining_s: float


class CircuitBreaker:
    """Three-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED)."""

    def __init__(
        self,
        provider_id: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 15.0,
        half_open_max_calls: int = 1,
    ) -> None:
        self.provider_id = provider_id
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_calls = half_open_max_calls

        self._state: CircuitState = "closed"
        self._consecutive_failures = 0
        self._total_failures = 0
        self._total_successes = 0
        self._opened_at: float | None = None
        self._half_open_inflight = 0

    def _refresh_state(self, now: float) -> None:
        if self._state == "open" and self._opened_at is not None:
            if (now - self._opened_at) >= self.recovery_timeout_seconds:
                self._state = "half_open"
                self._half_open_inflight = 0

    def allow_request(self) -> bool:
        """Return True if the provider may accept a call under current breaker state."""
        now = time.monotonic()
        self._refresh_state(now)
        if self._state == "closed":
            return True
        if self._state == "open":
            return False
        if self._half_open_inflight < self.half_open_max_calls:
            self._half_open_inflight += 1
            return True
        return False

    def record_success(self) -> None:
        self._total_successes += 1
        self._consecutive_failures = 0
        self._half_open_inflight = 0
        self._state = "closed"
        self._opened_at = None

    def record_failure(self) -> None:
        self._total_failures += 1
        self._consecutive_failures += 1
        self._half_open_inflight = max(0, self._half_open_inflight - 1)
        if self._state == "half_open" or self._consecutive_failures >= self.failure_threshold:
            self._state = "open"
            self._opened_at = time.monotonic()

    def trip(self) -> None:
        """Manually open the circuit (used for testing / incident containment)."""
        self._state = "open"
        self._opened_at = time.monotonic()

    def reset(self) -> None:
        """Manually close and reset failure counters."""
        self._state = "closed"
        self._consecutive_failures = 0
        self._half_open_inflight = 0
        self._opened_at = None

    def snapshot(self) -> CircuitSnapshot:
        now = time.monotonic()
        self._refresh_state(now)
        cooldown = 0.0
        if self._state == "open" and self._opened_at is not None:
            cooldown = max(0.0, self.recovery_timeout_seconds - (now - self._opened_at))
        return CircuitSnapshot(
            provider_id=self.provider_id,
            state=self._state,
            consecutive_failures=self._consecutive_failures,
            total_failures=self._total_failures,
            total_successes=self._total_successes,
            opened_at=self._opened_at,
            cooldown_remaining_s=round(cooldown, 2),
        )


def compute_backoff_seconds(attempt: int, base: float = 0.05, cap: float = 1.0) -> float:
    """Compute equal-jitter exponential backoff delay for retry attempt >= 0."""
    exp = min(cap, base * (2 ** attempt))
    return exp * random.uniform(0.5, 1.0)
