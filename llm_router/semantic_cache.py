"""Two-tier local semantic cache (L1 exact SHA-256 + L2 cosine vector similarity)."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

import numpy as np

from llm_router.models import ChatCompletionResponse, ChatMessage
from llm_router.tokenizer import extract_text

_WORD_RE = re.compile(r"[a-z0-9_]+")


def compute_local_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Compute a deterministic L2-normalized hashed word + trigram projection vector.

    Runs in <0.5ms on CPU with zero external dependencies, giving high cosine similarity
    for paraphrased or near-duplicate queries while separating unrelated topics.
    """
    vec = np.zeros(dim, dtype=np.float32)
    normalized = " ".join(_WORD_RE.findall(text.lower()))
    if not normalized:
        return vec

    tokens = normalized.split()
    # Unigrams (higher weight) and bigrams
    features: list[tuple[str, float]] = [(tok, 2.0) for tok in tokens]
    for i in range(len(tokens) - 1):
        features.append((f"{tokens[i]}_{tokens[i + 1]}", 1.5))

    # Character 3-grams for morphological robustness
    compact = normalized.replace(" ", "_")
    for i in range(max(0, len(compact) - 2)):
        features.append((compact[i : i + 3], 0.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


@dataclass
class CacheEntry:
    """Cached completion response plus metadata."""

    raw_hash: str
    scope: str
    prompt_preview: str
    embedding: np.ndarray
    response: ChatCompletionResponse
    created_at: float
    expires_at: float
    hits: int = 0


@dataclass
class CacheLookupResult:
    """Result of probing the semantic cache."""

    hit: bool
    layer: str = "none"  # "none" | "exact" | "semantic"
    similarity: float | None = None
    response: ChatCompletionResponse | None = None


class SemanticCache:
    """In-memory L1 exact + L2 cosine-similarity semantic cache with TTL & LRU cap."""

    def __init__(
        self,
        similarity_threshold: float = 0.90,
        ttl_seconds: int = 3600,
        max_entries: int = 1000,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._exact: dict[str, CacheEntry] = {}
        self._entries: list[CacheEntry] = []
        self.total_lookups = 0
        self.exact_hits = 0
        self.semantic_hits = 0

    @staticmethod
    def _canonical_prompt(messages: list[ChatMessage]) -> str:
        parts = [f"{m.role}:{extract_text(m.content).strip()}" for m in messages]
        return "\n".join(parts)

    @staticmethod
    def _exact_key(canonical: str, scope: str) -> str:
        payload = f"{scope}||{canonical}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _evict_expired(self, now: float) -> None:
        if not self._entries:
            return
        alive: list[CacheEntry] = []
        for entry in self._entries:
            if entry.expires_at > now:
                alive.append(entry)
            else:
                self._exact.pop(entry.raw_hash, None)
        self._entries = alive

    def lookup(self, messages: list[ChatMessage], scope: str = "auto") -> CacheLookupResult:
        """Probe L1 exact match first, then L2 cosine similarity across cached vectors."""
        now = time.time()
        self._evict_expired(now)
        self.total_lookups += 1

        canonical = self._canonical_prompt(messages)
        key = self._exact_key(canonical, scope)
        if key in self._exact:
            entry = self._exact[key]
            entry.hits += 1
            self.exact_hits += 1
            return CacheLookupResult(
                hit=True, layer="exact", similarity=1.0, response=entry.response.model_copy(deep=True)
            )

        if not self._entries:
            return CacheLookupResult(hit=False)

        query_vec = compute_local_embedding(canonical)
        if float(np.linalg.norm(query_vec)) == 0.0:
            return CacheLookupResult(hit=False)

        best_score = -1.0
        best_entry: CacheEntry | None = None
        for entry in self._entries:
            # Match within the same routing scope/model preference
            if entry.scope != scope and scope != "auto":
                continue
            score = float(np.dot(query_vec, entry.embedding))
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self.similarity_threshold:
            best_entry.hits += 1
            self.semantic_hits += 1
            return CacheLookupResult(
                hit=True,
                layer="semantic",
                similarity=round(best_score, 4),
                response=best_entry.response.model_copy(deep=True),
            )

        return CacheLookupResult(hit=False)

    def store(
        self,
        messages: list[ChatMessage],
        response: ChatCompletionResponse,
        scope: str = "auto",
    ) -> None:
        """Store a response in both exact and semantic indexes."""
        now = time.time()
        self._evict_expired(now)

        canonical = self._canonical_prompt(messages)
        raw_hash = self._exact_key(canonical, scope)
        emb = compute_local_embedding(canonical)

        if len(self._entries) >= self.max_entries:
            oldest = self._entries.pop(0)
            self._exact.pop(oldest.raw_hash, None)

        preview = extract_text(messages[-1].content)[:120] if messages else ""
        entry = CacheEntry(
            raw_hash=raw_hash,
            scope=scope,
            prompt_preview=preview,
            embedding=emb,
            response=response.model_copy(deep=True),
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        self._exact[raw_hash] = entry
        self._entries.append(entry)

    def clear(self) -> int:
        count = len(self._entries)
        self._exact.clear()
        self._entries.clear()
        return count

    def stats(self) -> dict:
        self._evict_expired(time.time())
        hits = self.exact_hits + self.semantic_hits
        hit_rate = (hits / self.total_lookups * 100.0) if self.total_lookups > 0 else 0.0
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "similarity_threshold": self.similarity_threshold,
            "ttl_seconds": self.ttl_seconds,
            "total_lookups": self.total_lookups,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "hit_rate_pct": round(hit_rate, 2),
            "items": [
                {
                    "preview": e.prompt_preview,
                    "hits": e.hits,
                    "model": e.response.model,
                    "ttl_remaining_s": max(0, int(e.expires_at - time.time())),
                }
                for e in reversed(self._entries[-25:])
            ],
        }
