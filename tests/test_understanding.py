"""Understanding layer: encoders, LLM extraction protocol, facade routing."""

from __future__ import annotations

from kairos.core.llm import MockLLM
from kairos.understanding.facade import UnderstandingLayer
from kairos.understanding.text import (
    HashedBowEncoder,
    TextUnderstanding,
    cosine,
    tf_entropy,
)


def test_hashed_bow_encoder_deterministic():
    enc = HashedBowEncoder(dim=64)
    vec = enc.encode({"title": "port closure", "text": "shipping halted"})
    assert len(vec) == enc.dim == 64
    assert any(abs(x) > 0 for x in vec)
    assert vec == enc.encode({"title": "port closure", "text": "shipping halted"})


def test_keywords_and_cosine_similarity():
    enc = HashedBowEncoder(dim=128)
    kws = enc.keywords(
        "earthquake damage triggers port closure and shipping delays", top_k=3
    )
    assert 0 < len(kws) <= 3
    a = enc.encode({"title": "earthquake strikes taiwan", "text": ""})
    same = enc.encode({"title": "earthquake strikes japan", "text": ""})
    diff = enc.encode({"title": "flu season begins", "text": ""})
    assert cosine(a, same) > cosine(a, diff)


def test_tf_entropy_prefers_varied_text():
    assert tf_entropy("the the the the") < tf_entropy("the quick brown fox jumps")


def test_text_understanding_extraction(quake_events):
    tu = TextUnderstanding(MockLLM())
    extraction = tu.extract(quake_events[0])
    assert isinstance(extraction.entities, list)
    assert -1.0 <= extraction.sentiment <= 1.0
    assert extraction.summary
    vec = tu.embed(quake_events[0])
    assert len(vec) == 128


def test_facade_routes_text_events(registry, quake_events):
    layer = UnderstandingLayer(registry.llm)
    event = quake_events[0]
    extraction = layer.process(event)
    assert extraction.event_id == event.id
    assert event.embedding is not None
    assert len(layer.process_batch(quake_events)) == 2


def test_facade_non_text_modalities(registry, quake_events):
    from kairos.core.events import Modality

    layer = UnderstandingLayer(registry.llm)
    event = quake_events[1]
    event.modality = Modality.TIMESERIES
    event.payload = {"values": [1.0, 2.0, 3.0]}
    extraction = layer.process(event)
    assert extraction.event_id == event.id
    assert event.embedding is not None and len(event.embedding) == layer.dim
