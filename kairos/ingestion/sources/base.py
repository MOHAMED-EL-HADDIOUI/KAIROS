"""Base class shared by every ingestion adapter."""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod

from kairos.core.events import Event, SourceType
from kairos.security.safe_fetch import SafeFetchError, safe_fetch

log = logging.getLogger("kairos.ingestion")


class BaseSource(ABC):
    """A pollable feed that yields normalised :class:`Event` objects.

    Subclasses implement :meth:`fetch_live`; synthetic mode is provided by
    :meth:`fetch_synthetic` and selected via the ``synthetic`` flag so the
    whole platform runs offline (tests, demos, air-gapped dev).
    """

    name: str = "base"
    source_type: SourceType = SourceType.OTHER
    topic: str = "raw.events"

    def __init__(self, synthetic: bool = False, seed: int = 1337) -> None:
        self.synthetic = synthetic
        self.rng = random.Random(f"{seed}:{self.name}")

    # -- contract ---------------------------------------------------------
    def fetch(self) -> list[Event]:
        """Return a batch of events from the live feed or the simulator."""
        if self.synthetic:
            return self.fetch_synthetic()
        try:
            return self.fetch_live()
        except Exception as exc:  # noqa: BLE001 - a dead feed must not kill the loop
            log.warning("source=%s fetch failed (%s); falling back to empty batch", self.name, exc)
            return []

    @abstractmethod
    def fetch_live(self) -> list[Event]: ...

    @abstractmethod
    def fetch_synthetic(self) -> list[Event]: ...

    # -- helpers ------------------------------------------------------------
    def _http_get_json(self, url: str, timeout: float = 15.0, headers: dict | None = None):
        """GET ``url`` through the SSRF guard. Raises on any guard violation."""
        try:
            resp = safe_fetch(
                url, method="GET", timeout=timeout,
                headers={"User-Agent": "kairos/0.1", **(headers or {})},
            )
        except SafeFetchError:
            raise
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))
