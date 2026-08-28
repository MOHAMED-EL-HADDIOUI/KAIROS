"""RSS/Atom feed adapter (stdlib XML parsing, no extra deps)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from kairos.core.events import Event, Modality, SourceType
from kairos.ingestion.sources.base import BaseSource
from kairos.security.safe_fetch import SafeFetchError, is_safe_url, safe_fetch

DEFAULT_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
]


def _parse_date(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    from email.utils import parsedate_to_datetime

    try:
        return parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)


class RSSSource(BaseSource):
    name = "rss"
    source_type = SourceType.RSS
    topic = "raw.rss"

    def __init__(self, feeds: list[str] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        requested = feeds or DEFAULT_FEEDS
        # SSRF guard: every feed URL must pass the same check as webhooks.
        self.feeds = [u for u in requested if is_safe_url(u)]
        dropped = [u for u in requested if u not in self.feeds]
        if dropped:
            import logging

            logging.getLogger("kairos.ingestion").warning(
                "rss: dropped %d unsafe feed(s) at construction: %s",
                len(dropped), dropped,
            )

    def fetch_live(self) -> list[Event]:
        events: list[Event] = []
        for feed in self.feeds:
            try:
                resp = safe_fetch(
                    feed, method="GET", timeout=15.0,
                    headers={"User-Agent": "kairos/0.1"},
                )
            except SafeFetchError as exc:
                import logging
                logging.getLogger("kairos.ingestion").warning(
                    "rss feed %s blocked: %s", feed, exc
                )
                continue
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.iter("item"):  # RSS 2.0
                title = item.findtext("title") or ""
                events.append(
                    Event(
                        source=self.source_type,
                        modality=Modality.TEXT,
                        title=title[:300],
                        text=item.findtext("description", "")[:500],
                        url=item.findtext("link"),
                        ts=_parse_date(item.findtext("pubDate")),
                        severity=0.4,
                        entities=[],
                        payload={"feed": feed},
                    )
                )
            for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):  # Atom
                ns = "{http://www.w3.org/2005/Atom}"
                events.append(
                    Event(
                        source=self.source_type,
                        modality=Modality.TEXT,
                        title=(entry.findtext(f"{ns}title") or "")[:300],
                        url=(entry.find(f"{ns}link").get("href") if entry.find(f"{ns}link") is not None else None),
                        ts=_parse_date(entry.findtext(f"{ns}updated")),
                        severity=0.4,
                        entities=[],
                        payload={"feed": feed},
                    )
                )
        return events

    def fetch_synthetic(self) -> list[Event]:
        items = [
            "Strike at major container port enters second week",
            "Drought monitor flags reservoir below critical level",
            "Export curbs on critical minerals announced",
        ]
        return [
            Event(
                source=self.source_type,
                modality=Modality.TEXT,
                title=t,
                text=f"{t}. Analysts warn of downstream effects across logistics networks.",
                severity=0.5,
                entities=[t.split(" at ")[-1].split(" ")[0] if " at " in t else t.split(" ")[0]],
                payload={"feed": "synthetic"},
            )
            for t in items
        ]
