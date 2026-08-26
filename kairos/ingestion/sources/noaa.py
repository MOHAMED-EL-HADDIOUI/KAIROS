"""NOAA / National Weather Service active alerts."""

from __future__ import annotations

from datetime import datetime

from kairos.core.events import Event, GeoPoint, Modality, SourceType
from kairos.ingestion.sources.base import BaseSource

NWS_ALERTS = "https://api.weather.gov/alerts/active"

_SEVERITY_MAP = {
    "Extreme": 0.95,
    "Severe": 0.8,
    "Moderate": 0.55,
    "Minor": 0.3,
    "Unknown": 0.45,
}


class NOAASource(BaseSource):
    name = "noaa"
    source_type = SourceType.NOAA
    topic = "raw.noaa"

    def fetch_live(self) -> list[Event]:
        data = self._http_get_json(NWS_ALERTS, headers={"Accept": "application/geo+json"})
        events: list[Event] = []
        for feat in data.get("features", []):
            props = feat.get("properties", {})
            events.append(
                Event(
                    source=self.source_type,
                    modality=Modality.GEOSPATIAL,
                    title=props.get("event", "weather alert"),
                    text=props.get("description", "")[:500],
                    url=props.get("id"),
                    ts=datetime.fromisoformat(props.get("sent", "1970-01-01T00:00:00+00:00")),
                    geo=GeoPoint(region=props.get("areaDesc", "")[:60]),
                    severity=self._clamp(_SEVERITY_MAP.get(props.get("severity"), 0.45)),
                    entities=[props.get("event", "WeatherAlert").split(" ")[0]],
                    payload={"urgency": props.get("urgency"), "certainty": props.get("certainty")},
                )
            )
        return events

    def fetch_synthetic(self) -> list[Event]:
        alerts = [
            ("Typhoon Warning", "Extreme", "TW", 0.9),
            ("Flood Watch", "Severe", "US-CA", 0.7),
            ("Heat Advisory", "Moderate", "IN", 0.5),
        ]
        out: list[Event] = []
        for name, sev, region, _score in alerts:  # score kept for future tuning
            out.append(
                Event(
                    source=self.source_type,
                    modality=Modality.GEOSPATIAL,
                    title=name,
                    text=f"{name} issued for region {region}; authorities advise preparedness.",
                    geo=GeoPoint(region=region),
                    severity=self._clamp(_SEVERITY_MAP.get(sev, 0.5)),
                    entities=[name.split(" ")[0], f"Region{region}"],
                    payload={"urgency": "Expected", "severity": sev},
                )
            )
        return out
