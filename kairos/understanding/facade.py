"""Multi-modal understanding facade: one entry point for all modalities."""

from __future__ import annotations

import logging

from kairos.core.events import Event, Extraction, Modality
from kairos.core.interfaces import Encoder, LLMClient
from kairos.understanding.audio import build_audio_encoder
from kairos.understanding.image import build_image_encoder
from kairos.understanding.text import TextUnderstanding, build_text_encoder
from kairos.understanding.timeseries import build_timeseries_encoder
from kairos.understanding.video import build_video_encoder

log = logging.getLogger("kairos.understanding")


class UnderstandingLayer:
    """Routes events to the right encoder/extractor by modality.

    TEXT events get full LLM extraction + embedding. Other modalities get a
    modality-specific embedding plus a lightweight Extraction record so every
    event has a uniform downstream shape.
    """

    def __init__(self, llm: LLMClient, dim: int = 128) -> None:
        self.dim = dim
        self.text = TextUnderstanding(llm, build_text_encoder(dim), dim)
        self.encoders: dict[Modality, Encoder] = {
            Modality.IMAGE: build_image_encoder(dim),
            Modality.AUDIO: build_audio_encoder(dim),
            Modality.VIDEO: build_video_encoder(dim),
            Modality.TIMESERIES: build_timeseries_encoder(dim),
        }

    def process(self, event: Event) -> Extraction:
        """Enrich one event in place (sets ``event.embedding``); returns Extraction."""
        if event.modality == Modality.TEXT:
            return self.text.enrich(event)

        encoder = self.encoders.get(event.modality)
        payload = dict(event.payload or {})
        payload.setdefault("text", event.text or event.title)
        payload.setdefault("id", event.id)
        event.embedding = encoder.encode(payload) if encoder else self.text.embed(event)
        if not event.entities and event.geo and event.geo.region:
            event.entities = [event.geo.region]
        return Extraction(
            event_id=event.id,
            entities=list(event.entities),
            keywords=[event.title.split()[0].lower()] if event.title else [],
            summary=event.title,
        )

    def process_batch(self, events: list[Event]) -> list[Extraction]:
        return [self.process(e) for e in events]
