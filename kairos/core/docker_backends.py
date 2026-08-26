"""Backend implementations for the ``docker`` stack.

Each class lazy-imports its client library and raises a helpful
:class:`RuntimeError` when the corresponding extra is not installed, so the
rest of the codebase stays import-safe.
"""

from __future__ import annotations

import json
import time
from typing import Any

from kairos.config import Settings
from kairos.core.events import Event
from kairos.core.interfaces import Broker, MemoryStore, Subscription, VectorStore


# --------------------------------------------------------------------------- #
# Kafka
# --------------------------------------------------------------------------- #
class _KafkaSubscription(Subscription):
    def __init__(self, consumer: Any) -> None:
        self._consumer = consumer

    def poll(self, timeout: float | None = None) -> Event | None:
        timeout_ms = int((timeout if timeout is not None else 1.0) * 1000)
        batch = self._consumer.poll(timeout_ms=timeout_ms, max_records=1)
        for records in batch.values():
            for msg in records:
                return Event.model_validate_json(msg.value)
        return None

    def close(self) -> None:
        try:
            self._consumer.close()
        except Exception:  # noqa: BLE001 - best-effort close
            pass


class KafkaBroker(Broker):
    """Kafka-backed broker; topics are prefixed with ``settings.kafka_prefix``."""

    def __init__(self, settings: Settings) -> None:
        try:
            from kafka import KafkaConsumer, KafkaProducer
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "KafkaBroker requires the kafka extra: pip install 'kairos[kafka]'"
            ) from exc
        self._prefix = settings.kafka_prefix
        self._producer = KafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap,
            value_serializer=lambda v: v.encode("utf-8"),
        )
        self._consumer_factory = lambda topic: KafkaConsumer(
            topic,
            bootstrap_servers=settings.kafka_bootstrap,
            auto_offset_reset="earliest",
            consumer_timeout_ms=1000,
        )
        self._seen_topics: set[str] = set()

    def _topic(self, topic: str) -> str:
        return f"{self._prefix}.{topic}"

    def publish(self, topic: str, event: Event) -> None:
        self._seen_topics.add(self._topic(topic))
        self._producer.send(self._topic(topic), event.model_dump_json())

    def subscribe(self, topic: str) -> Subscription:
        return _KafkaSubscription(self._consumer_factory(self._topic(topic)))

    def history(self, topic: str) -> list[Event]:
        """Replay the full topic (consumer-group-free, from earliest)."""
        events: list[Event] = []
        consumer = self._consumer_factory(self._topic(topic))
        try:
            for msg in consumer:
                events.append(Event.model_validate_json(msg.value))
                if len(events) > 100_000:  # sanity cap
                    break
        finally:
            consumer.close()
        return events

    def topics(self) -> list[str]:
        return sorted(self._seen_topics)

    def close(self) -> None:
        try:
            self._producer.flush(timeout=5)
            self._producer.close(timeout=5)
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# Qdrant
# --------------------------------------------------------------------------- #
class QdrantVectorStore(VectorStore):
    def __init__(self, settings: Settings) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "QdrantVectorStore requires the vector extra: pip install 'kairos[vector]'"
            ) from exc
        self._client = QdrantClient(url=settings.qdrant_url)
        self._collection = settings.qdrant_collection
        self._dim = settings.vector_dim
        collections = [c.name for c in self._client.get_collections().collections]
        if self._collection not in collections:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    def upsert(self, id: str, vector: list[float], metadata: dict | None = None) -> None:
        from qdrant_client.models import PointStruct

        point_id = abs(hash(id)) % (2**63)
        payload = dict(metadata or {})
        payload["_id"] = id
        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
        )

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[tuple[str, float, dict]]:
        query_filter = None
        if metadata_filter:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            query_filter = Filter(
                must=[
                    FieldCondition(key=k, match=MatchValue(value=v))
                    for k, v in metadata_filter.items()
                ]
            )
        hits = self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        ).points
        out = []
        for h in hits:
            payload = dict(h.payload or {})
            out.append((payload.get("_id", str(h.id)), float(h.score), payload))
        return out

    def count(self) -> int:
        return self._client.count(collection_name=self._collection, exact=True).count


# --------------------------------------------------------------------------- #
# Redis
# --------------------------------------------------------------------------- #
class RedisKV(MemoryStore):
    def __init__(self, settings: Settings) -> None:
        try:
            import redis
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "RedisKV requires the cache extra: pip install 'kairos[cache]'"
            ) from exc
        self._r = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    def set(self, key: str, value: Any) -> None:
        self._r.set(f"kairos:{key}", json.dumps(value))

    def get(self, key: str, default: Any = None) -> Any:
        raw = self._r.get(f"kairos:{key}")
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default

    def append(self, key: str, value: Any) -> None:
        self._r.rpush(f"kairos:{key}", json.dumps(value))

    def keys(self, prefix: str = "") -> list[str]:
        found = self._r.keys(f"kairos:{prefix}*")
        return sorted(k.removeprefix("kairos:") for k in found)


def wait_for(predicate, timeout: float = 30.0, interval: float = 0.5) -> bool:
    """Poll ``predicate`` until truthy or timeout — used by compose healthchecks."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if predicate():
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(interval)
    return False
