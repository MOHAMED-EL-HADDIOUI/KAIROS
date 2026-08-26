"""Component registry — the single place where backends are instantiated.

``Registry.from_settings(settings)`` builds the full dependency graph for a
given backend mode. Downstream layers receive a registry, never a concrete
backend, which is what makes the memory/docker switch trivial.
"""

from __future__ import annotations

from dataclasses import dataclass

from kairos.config import Backend, Settings, get_settings
from kairos.core.interfaces import (
    Broker,
    GraphStore,
    LLMClient,
    MemoryStore,
    VectorStore,
)
from kairos.core.llm import get_llm
from kairos.core.memory_backends import InMemoryBroker, InMemoryKV, InMemoryVectorStore


@dataclass
class Registry:
    settings: Settings
    broker: Broker
    vectors: VectorStore
    graph: GraphStore
    memory: MemoryStore
    llm: LLMClient

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Registry:
        s = settings or get_settings()
        broker: Broker
        vectors: VectorStore
        graph: GraphStore
        memory: MemoryStore

        if s.backend is Backend.MEMORY:
            from kairos.graph.store_memory import MemoryGraphStore

            broker = InMemoryBroker()
            vectors = InMemoryVectorStore()
            graph = MemoryGraphStore()
            memory = InMemoryKV()
        else:
            from kairos.core.docker_backends import (
                KafkaBroker,
                QdrantVectorStore,
                RedisKV,
            )
            from kairos.graph.store_neo4j import Neo4jGraphStore

            broker = KafkaBroker(s)
            vectors = QdrantVectorStore(s)
            graph = Neo4jGraphStore(s)
            memory = RedisKV(s)

        return cls(
            settings=s,
            broker=broker,
            vectors=vectors,
            graph=graph,
            memory=memory,
            llm=get_llm(s),
        )

    def close(self) -> None:
        try:
            self.broker.close()
        except Exception:  # noqa: BLE001
            pass
        close = getattr(self.graph, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
