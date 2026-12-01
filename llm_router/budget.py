"""Tenant USD budget tracking and enforcement."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass
class BudgetStatus:
    """Snapshot of a tenant's spend vs budget."""

    tenant_id: str
    daily_limit_usd: float
    spent_usd: float
    remaining_usd: float
    utilization_pct: float
    warning: bool
    exceeded: bool


class BudgetManager:
    """Tracks per-tenant cumulative USD spend with soft warnings and hard caps."""

    def __init__(self, default_daily_budget_usd: float = 10.0) -> None:
        self._default_budget = default_daily_budget_usd
        self._budgets: dict[str, float] = {}
        self._spend: dict[str, float] = {}
        self._lock = asyncio.Lock()

    def set_budget(self, tenant_id: str, daily_limit_usd: float) -> None:
        self._budgets[tenant_id] = max(0.0, daily_limit_usd)

    def load_spend(self, tenant_id: str, spent_usd: float) -> None:
        self._spend[tenant_id] = max(0.0, spent_usd)

    def get_status(self, tenant_id: str) -> BudgetStatus:
        limit = self._budgets.get(tenant_id, self._default_budget)
        spent = self._spend.get(tenant_id, 0.0)
        remaining = max(0.0, limit - spent)
        util = (spent / limit * 100.0) if limit > 0 else 100.0
        return BudgetStatus(
            tenant_id=tenant_id,
            daily_limit_usd=round(limit, 6),
            spent_usd=round(spent, 6),
            remaining_usd=round(remaining, 6),
            utilization_pct=round(util, 2),
            warning=util >= 80.0 and spent < limit,
            exceeded=spent >= limit if limit > 0 else True,
        )

    async def check_and_reserve(self, tenant_id: str, estimated_cost_usd: float = 0.0) -> BudgetStatus:
        """Check whether tenant has remaining budget for an incoming request."""
        async with self._lock:
            status = self.get_status(tenant_id)
            if status.exceeded:
                return status
            if estimated_cost_usd > 0 and (status.spent_usd + estimated_cost_usd) > status.daily_limit_usd * 1.15:
                return BudgetStatus(
                    tenant_id=status.tenant_id,
                    daily_limit_usd=status.daily_limit_usd,
                    spent_usd=status.spent_usd,
                    remaining_usd=status.remaining_usd,
                    utilization_pct=status.utilization_pct,
                    warning=True,
                    exceeded=True,
                )
            return status

    async def record_spend(self, tenant_id: str, cost_usd: float) -> BudgetStatus:
        """Add realized request cost to tenant spend."""
        async with self._lock:
            self._spend[tenant_id] = self._spend.get(tenant_id, 0.0) + max(0.0, cost_usd)
            return self.get_status(tenant_id)

    def all_statuses(self, extra_tenants: list[str] | None = None) -> list[BudgetStatus]:
        keys = set(self._budgets.keys()) | set(self._spend.keys()) | set(extra_tenants or [])
        return [self.get_status(k) for k in sorted(keys)]
