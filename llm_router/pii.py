"""PII & secret detection and deterministic redaction prior to upstream dispatch."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from llm_router.models import ChatMessage
from llm_router.tokenizer import extract_text

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
)


def _passes_luhn(digits: str) -> bool:
    """Validate credit card numbers via Luhn checksum to avoid false positives."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class RedactionResult:
    """Outcome of scanning and redacting a message list."""

    messages: list[ChatMessage]
    redacted_count: int = 0
    entity_counts: dict[str, int] = field(default_factory=dict)


class PIIRedactor:
    """Scans chat messages for sensitive entities and replaces them with typed tokens."""

    def redact_text(self, text: str) -> tuple[str, dict[str, int]]:
        """Redact PII & API secrets in a string without storing raw values."""
        counts: dict[str, int] = {}

        def _track(kind: str) -> str:
            counts[kind] = counts.get(kind, 0) + 1
            return f"[REDACTED_{kind}_{counts[kind]}]"

        # Secrets first so partial substrings don't match other rules
        text = _SECRET_RE.sub(lambda _: _track("SECRET"), text)
        text = _EMAIL_RE.sub(lambda _: _track("EMAIL"), text)
        text = _SSN_RE.sub(lambda _: _track("SSN"), text)

        def _card_sub(match: re.Match[str]) -> str:
            digits = re.sub(r"[ -]", "", match.group(0))
            if _passes_luhn(digits):
                return _track("CREDIT_CARD")
            return match.group(0)

        text = _CARD_CANDIDATE_RE.sub(_card_sub, text)
        text = _PHONE_RE.sub(lambda _: _track("PHONE"), text)
        text = _IPV4_RE.sub(lambda _: _track("IPV4"), text)
        return text, counts

    def redact_messages(self, messages: list[ChatMessage]) -> RedactionResult:
        """Return a redacted copy of chat messages and aggregate entity counts."""
        out: list[ChatMessage] = []
        agg: dict[str, int] = {}
        total = 0

        for msg in messages:
            if isinstance(msg.content, str):
                cleaned, counts = self.redact_text(msg.content)
                out.append(msg.model_copy(update={"content": cleaned}))
            else:
                text = extract_text(msg.content)
                cleaned, counts = self.redact_text(text)
                out.append(msg.model_copy(update={"content": cleaned}))
            for k, v in counts.items():
                agg[k] = agg.get(k, 0) + v
                total += v

        return RedactionResult(messages=out, redacted_count=total, entity_counts=agg)
