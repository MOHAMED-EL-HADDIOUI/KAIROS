"""USGS earthquake GeoJSON feed — real-time seismic events."""

from __future__ import annotations

from datetime import datetime, timezone

from kairos.core.events import Event, GeoPoint, Modality, SourceType
from kairos.ingestion.sources.base import BaseSource

USGS_FEED = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson"


class USGSSource(BaseSource):
    name = "usgs"
    source_type = SourceType.USGS
    topic = "raw.usgs"

    def fetch_live(self) -> list[Event]:
        data = self._http_get_json(USGS_FEED)
        events: list[Event] = []
        for feat in data.get("features", []):
            props = feat.get("properties", {})
            coords = feat.get("geometry", {}).get("coordinates", [None, None])
            mag = props.get("mag") or 0.0
            events.append(
                Event(
                    source=self.source_type,
                    modality=Modality.GEOSPATIAL,
                    title=props.get("title", "earthquake"),
                    url=props.get("url"),
                    ts=datetime.fromtimestamp((props.get("time") or 0) / 1000, tz=timezone.utc),
                    geo=GeoPoint(lat=coords[1], lon=coords[0]),
                    # M2.5 -> 0.2 ... M7+ -> ~1.0
                    severity=self._clamp((mag - 2.0) / 5.0),
                    entities=["SeismicActivity"],
                    payload={"mag": mag, "depth": coords[2] if len(coords) > 2 else None},
                )
            )
        return events

    def fetch_synthetic(self) -> list[Event]:
        quakes = [
            (6.8, 36.2, 138.2, "JP"),
            (5.4, -23.5, -70.3, "CL"),
            (7.2, 23.9, 121.5, "TW"),
        ]
        out: list[Event] = []
        for mag, lat, lon, region in quakes:
            out.append(
                Event(
                    source=self.source_type,
                    modality=Modality.GEOSPATIAL,
                    title=f"M{mag} earthquake near {region}",
                    geo=GeoPoint(lat=lat, lon=lon, region=region),
                    severity=self._clamp((mag - 2.0) / 5.0),
                    entities=["SeismicActivity", f"Region{region}"],
                    payload={"mag": mag, "depth": self.rng.uniform(5, 60)},
                )
            )
        return out
