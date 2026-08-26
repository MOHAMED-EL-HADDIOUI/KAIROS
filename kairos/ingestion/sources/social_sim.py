"""Synthetic social-media firehose generator.

There is no keyless public firehose for X/Twitter, so this adapter simulates
one: it emits short posts whose volume and vocabulary follow a controllable
burst profile. It is the workhorse for burst-detection and cascade demos.
"""

from __future__ import annotations

from kairos.core.events import Event, GeoPoint, Modality, SourceType
from kairos.ingestion.sources.base import BaseSource

_NARRATIVES = [
    ("panic buying reported at fuel stations across {region}", 0.6, ["Fuel", "PanicBuying"]),
    ("hospital admissions rising fast in {region}, staff overwhelmed", 0.8, ["Hospital", "HealthSystem"]),
    ("container ships queuing outside {region} port, delays growing", 0.7, ["Port", "Shipping"]),
    ("rolling blackouts hit {region}, factories idling", 0.75, ["Grid", "Blackout"]),
    ("rumours of bank run in {region} trending", 0.65, ["Bank", "BankRun"]),
]
_REGIONS = ["TW", "JP", "US-CA", "BR", "IN", "DE"]


class SocialSimSource(BaseSource):
    name = "social"
    source_type = SourceType.SOCIAL
    topic = "raw.social"

    def __init__(self, burst_size: int = 6, **kwargs) -> None:
        super().__init__(**kwargs)
        self.burst_size = burst_size

    def fetch_live(self) -> list[Event]:  # no keyless live firehose exists
        return self.fetch_synthetic()

    def fetch_synthetic(self) -> list[Event]:
        out: list[Event] = []
        for _ in range(self.burst_size):
            template, sev, ents = self.rng.choice(_NARRATIVES)
            region = self.rng.choice(_REGIONS)
            text = template.format(region=region)
            out.append(
                Event(
                    source=self.source_type,
                    modality=Modality.TEXT,
                    title=text[:120],
                    text=f"@user{self.rng.randint(1000, 9999)}: {text}",
                    severity=self._clamp(sev + self.rng.uniform(-0.1, 0.1)),
                    geo=GeoPoint(region=region),
                    entities=list(ents) + [f"Region{region}"],
                    payload={"platform": "sim", "engagement": self.rng.randint(10, 5000)},
                )
            )
        return out
