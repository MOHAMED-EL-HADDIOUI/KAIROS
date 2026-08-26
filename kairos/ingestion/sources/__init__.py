"""Source adapters.

Every adapter normalises a raw feed into :class:`kairos.core.events.Event`
objects. All adapters support two modes:

* live  — poll the real public API (GDELT, NOAA/NWS, USGS, RSS, FX rates)
* synthetic — deterministic offline generator with the same schema, used by
  tests, the demo and air-gapped development.
"""

from kairos.ingestion.sources.base import BaseSource
from kairos.ingestion.sources.finance import FinanceSource
from kairos.ingestion.sources.gdelt import GDELTSource
from kairos.ingestion.sources.noaa import NOAASource
from kairos.ingestion.sources.rss import RSSSource
from kairos.ingestion.sources.social_sim import SocialSimSource
from kairos.ingestion.sources.usgs import USGSSource

ALL_SOURCES = {
    "gdelt": GDELTSource,
    "noaa": NOAASource,
    "usgs": USGSSource,
    "rss": RSSSource,
    "finance": FinanceSource,
    "social": SocialSimSource,
}


def build_sources(synthetic: bool = False) -> list[BaseSource]:
    """One instance of every registered adapter."""
    return [cls(synthetic=synthetic) for cls in ALL_SOURCES.values()]


__all__ = [
    "BaseSource",
    "GDELTSource",
    "NOAASource",
    "USGSSource",
    "RSSSource",
    "FinanceSource",
    "SocialSimSource",
    "ALL_SOURCES",
    "build_sources",
]
