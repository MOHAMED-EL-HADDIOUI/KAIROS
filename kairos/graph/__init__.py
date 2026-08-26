"""Knowledge graph layer: schema, dual-mode stores, temporal memory, GraphRAG."""

from kairos.graph import schema
from kairos.graph.build import ingest_extraction
from kairos.graph.graphrag import GraphRAG, materialize
from kairos.graph.store_memory import MemoryGraphStore
from kairos.graph.store_neo4j import Neo4jGraphStore
from kairos.graph.temporal import TemporalIndex, TemporalMemory

__all__ = [
    "schema",
    "ingest_extraction",
    "GraphRAG",
    "materialize",
    "MemoryGraphStore",
    "Neo4jGraphStore",
    "TemporalIndex",
    "TemporalMemory",
]
