"""GDELT 2.0 DOC API — global news firehose."""

from __future__ import annotations

from datetime import datetime, timezone

from kairos.core.events import Event, GeoPoint, Modality, SourceType
from kairos.ingestion.sources.base import BaseSource

GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"

_QUERIES = ["earthquake", "supply chain disruption", "outbreak", "sanctions", "flood"]

_SYNTHETIC_HEADLINES = [
    ("Major earthquake strikes eastern region, ports temporarily closed", 0.85, "JP", ["Earthquake", "Port Authority"]),
    ("Central bank warns of contagion risk as lender defaults", 0.7, "US", ["Central Bank", "Lender"]),
    ("Grain export corridor disrupted by escalating conflict", 0.75, "UA", ["Grain Corridor", "Conflict"]),
    ("Health ministry confirms expanding outbreak in coastal province", 0.8, "BR", ["Health Ministry", "Outbreak"]),
    ("Semiconductor factory halts production after flood warning", 0.72, "TW", ["Semiconductor Factory", "Flood"]),
]


class GDELTSource(BaseSource):
    name = "gdelt"
    source_type = SourceType.GDELT
    topic = "raw.gdelt"

    def fetch_live(self) -> list[Event]:
        events: list[Event] = []
        for q in _QUERIES:
            data = self._http_get_json(
                f"{GDELT_DOC_API}?query={q}&mode=artlist&maxrecords=5&format=json"
            )
            for art in data.get("articles", []):
                events.append(
                    Event(
                        source=self.source_type,
                        modality=Modality.TEXT,
                        title=art.get("title", "")[:300],
                        url=art.get("url"),
                        ts=datetime.fromisoformat(
                            art.get("seendate", "19700101T000000Z").replace("Z", "+00:00")
                        )
                        if "T" in art.get("seendate", "")
                        else datetime.now(timezone.utc),
                        entities=[a for a in [art.get("sourcecountry")] if a],
                        severity=0.5,
                        payload={"query": q, "domain": art.get("domain")},
                    )
                )
        return events

    def fetch_synthetic(self) -> list[Event]:
        out: list[Event] = []
        for title, sev, region, ents in _SYNTHETIC_HEADLINES:
            out.append(
                Event(
                    source=self.source_type,
                    modality=Modality.TEXT,
                    title=title,
                    entities=list(ents),
                    severity=self._clamp(sev + self.rng.uniform(-0.05, 0.05)),
                    geo=GeoPoint(region=region),
                    payload={"query": "synthetic"},
                )
            )
        return out
