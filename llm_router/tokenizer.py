"""Token counting and USD cost accounting utilities."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import tiktoken

from llm_router.models import ChatMessage


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str = "cl100k_base"):
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return None


def extract_text(content: str | list[dict]) -> str:
    """Normalize string or multimodal list content into plain text."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
    return "\n".join(parts)


def count_text_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base with fast fallback."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, len(text) // 4)


def count_messages_tokens(messages: Iterable[ChatMessage]) -> int:
    """Estimate OpenAI chat-formatted prompt token count."""
    total = 3  # priming tokens
    for msg in messages:
        total += 4  # role + framing
        total += count_text_tokens(extract_text(msg.content))
        if msg.name:
            total += count_text_tokens(msg.name)
    return total


def calculate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Calculate exact USD cost from token counts and per-1M pricing."""
    cost = (prompt_tokens * input_cost_per_1m + completion_tokens * output_cost_per_1m) / 1_000_000.0
    return round(cost, 8)
