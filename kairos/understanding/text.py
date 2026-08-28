"""Text understanding: entity/relation extraction + embeddings.

Extraction delegates to the configured :class:`~kairos.core.interfaces.LLMClient`
using a fixed JSON protocol (deterministic under MockLLM, real extraction under
OpenAI/Anthropic). Embeddings prefer ``sentence-transformers`` when installed
(``pip install "kairos[torch]"``) and fall back to a deterministic hashed
bag-of-words encoder that needs no network or GPU.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re

import numpy as np

from kairos.core.events import CausalRelation, Event, Extraction
from kairos.core.interfaces import Encoder, LLMClient
from kairos.understanding.models import weights_enabled

log = logging.getLogger("kairos.understanding.text")

EXTRACTION_SYSTEM_PROMPT = (
    "You are KAIROS's extraction engine. Extract entities, causal relations, "
    "keywords, sentiment and a one-line summary from the event text. "
    "Respond with JSON only: {entities: [...], relations: "
    "[{cause, effect, confidence, evidence_event}], keywords: [...], "
    "sentiment: -1..1, summary: str}."
)

_TOKEN_RE = re.compile(r"[a-z][a-z0-9']{2,}")
_STOPWORDS = frozenset(
    """a an and are as at be but by for from has have in is it its of on or
    that the their this to was were will with would could should reported
    reports reporting new said says over after before across into""".split()
)

# LLM-extracted names flow into the knowledge graph. Tightening the charset
# and length here is the only thing standing between a prompt-injected
# event text and a 200 KB ``name`` property or an SQL/Redis-injection
# shaped identifier leaking downstream.
_NAME_RE = re.compile(r"[^A-Za-z0-9 _.\-:/]")
_MAX_NAME_LEN = 200
_MAX_SUMMARY_LEN = 1000


def _sanitize_name(raw: object, *, field: str) -> str:
    """Clamp an LLM-supplied entity/relation name to a graph-safe shape."""
    text = str(raw or "").strip()
    if not text:
        return ""
    cleaned = _NAME_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > _MAX_NAME_LEN:
        cleaned = cleaned[:_MAX_NAME_LEN].rstrip()
        log.warning("truncated %s name to %d chars", field, _MAX_NAME_LEN)
    return cleaned


class HashedBowEncoder(Encoder):
    """Deterministic hashing-trick bag-of-words encoder.

    Not semantically aware, but stable, dependency-free and good enough to
    drive near-duplicate detection and retrieval smoke-tests offline.
    """

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _tokens(self, text: str) -> list[str]:
        return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]

    def encode(self, payload: dict) -> list[float]:
        text = payload.get("text") or payload.get("title") or ""
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in self._tokens(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()

    def keywords(self, text: str, top_k: int = 8) -> list[str]:
        """Most frequent non-stopword tokens (used when the LLM is silent)."""
        freq: dict[str, int] = {}
        for token in self._tokens(text):
            freq[token] = freq.get(token, 0) + 1
        ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        return [t for t, _ in ranked[:top_k]]


class SentenceTransformerEncoder(Encoder):
    """Real semantic embeddings via sentence-transformers (optional extra).

    The native embedding (384-d for MiniLM) is truncated or zero-padded to
    the platform's configured ``dim`` and re-normalised, so the vector store
    keeps a single consistent dimensionality regardless of encoder choice.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dim: int = 128) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised via fallback
            raise RuntimeError(
                'sentence-transformers is not installed; pip install "kairos[torch]" '
                "or use HashedBowEncoder"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, payload: dict) -> list[float]:  # pragma: no cover - needs model
        text = payload.get("text") or payload.get("title") or ""
        vec = np.asarray(
            self._model.encode(text, normalize_embeddings=True), dtype=np.float32
        )
        if vec.size >= self._dim:
            vec = vec[: self._dim]
        else:
            vec = np.pad(vec, (0, self._dim - vec.size))
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()


def build_text_encoder(dim: int = 128) -> Encoder:
    """Semantic encoder when opted in (``KAIROS_ENABLE_ST=1``), hashed fallback otherwise."""
    if weights_enabled("ST"):
        try:
            return SentenceTransformerEncoder(dim=dim)
        except Exception as exc:  # ImportError, OSError (download), ...
            log.warning("sentence-transformers failed to load (%s); using hashed BoW", exc)
    return HashedBowEncoder(dim)


class TextUnderstanding:
    """LLM extraction + embedding for one event."""

    def __init__(self, llm: LLMClient, encoder: Encoder | None = None, dim: int = 128) -> None:
        self.llm = llm
        self.encoder = encoder or HashedBowEncoder(dim)

    def extract(self, event: Event) -> Extraction:
        prompt = (
            f"event_id: {event.id}\n"
            f"title: {event.title}\n"
            f"TEXT:\n{event.text or event.title}"
        )
        data = self.llm.complete_json(EXTRACTION_SYSTEM_PROMPT, prompt)
        relations = []
        for rel in data.get("relations", []):
            if not isinstance(rel, dict) or "cause" not in rel or "effect" not in rel:
                continue
            relations.append(
                CausalRelation(
                    cause=_sanitize_name(rel["cause"], field="relation.cause"),
                    effect=_sanitize_name(rel["effect"], field="relation.effect"),
                    confidence=float(rel.get("confidence", 0.5)),
                    evidence_event=rel.get("evidence_event") or event.id,
                )
            )
        keywords = data.get("keywords") or []
        if not keywords and isinstance(self.encoder, HashedBowEncoder):
            keywords = self.encoder.keywords(event.text or event.title)
        entities = [
            _sanitize_name(e, field="entity") for e in data.get("entities", [])
        ]
        entities = [e for e in entities if e]
        summary = str(data.get("summary", ""))[:_MAX_SUMMARY_LEN]
        return Extraction(
            event_id=event.id,
            entities=entities,
            relations=relations,
            keywords=[str(k)[:64] for k in keywords],
            sentiment=float(data.get("sentiment", 0.0)),
            summary=summary,
        )

    def embed(self, event: Event) -> list[float]:
        return self.encoder.encode({"text": event.text or event.title, "title": event.title})

    def enrich(self, event: Event) -> Extraction:
        """Extract + attach the embedding to the event; returns the Extraction."""
        extraction = self.extract(event)
        event.embedding = self.embed(event)
        if extraction.entities:
            merged = list(dict.fromkeys(event.entities + extraction.entities))
            event.entities = merged
        return extraction


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def tf_entropy(text: str) -> float:
    """Shannon entropy of the token distribution — cheap novelty signal."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0
    freq: dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    total = len(tokens)
    return -sum((c / total) * math.log2(c / total) for c in freq.values())
