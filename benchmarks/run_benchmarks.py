"""Reproducible benchmark suite for LLMRouter gateway overhead, cache speedup, and cost savings."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_router.config import GatewaySettings
from llm_router.gateway import LLMGateway


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bench.db"
        settings = GatewaySettings(
            database_url=f"sqlite:///{db_path.as_posix()}",
            config_path="./configs/providers.yaml",
            default_rpm=5000,
            default_tpm=5_000_000,
            default_daily_budget_usd=1000.0,
        )
        gateway = LLMGateway(settings=settings)
        try:
            results = await gateway.run_benchmark(iterations=100, warmup=10)
            print(json.dumps(results, indent=2))
        finally:
            await gateway.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
