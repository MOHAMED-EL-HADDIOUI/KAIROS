"""Core data model: the canonical event schema and derived risk objects.

Everything flowing through KAIROS — from ingestion to the dashboard — is one
of these pydantic models. Keeping them in a single module guarantees a stable
contract between layers.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    TIMESERIES = "timeseries"
    GEOSPATIAL = "geospatial"


class SourceType(str, Enum):
    GDELT = "gdelt"
    NOAA = "noaa"
    USGS = "usgs"
    RSS = "rss"
    FINANCE = "finance"
    SOCIAL = "social"
    SYNTHETIC = "synthetic"
    OTHER = "other"


class GeoPoint(BaseModel):
    lat: float | None = None
    lon: float | None = None
    region: str | None = None  # ISO-ish region tag, e.g. "TW", "US-CA"

    def distance_km(self, other: GeoPoint) -> float | None:
        """Great-circle distance; None when either point is incomplete."""
        if None in (self.lat, self.lon, other.lat, other.lon):
            return None
        import math

        r = 6371.0
        p1, p2 = math.radians(self.lat), math.radians(other.lat)
        dp = math.radians(other.lat - self.lat)
        dl = math.radians(other.lon - self.lon)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.asin(math.sqrt(a))


class Event(BaseModel):
    """The atomic unit of observation flowing through the platform."""

    id: str = Field(default_factory=lambda: new_id("evt"))
    source: SourceType = SourceType.OTHER
    modality: Modality = Modality.TEXT
    ts: datetime = Field(default_factory=utcnow)
    ingested_at: datetime = Field(default_factory=utcnow)
    title: str = ""
    text: str | None = None
    url: str | None = None
    geo: GeoPoint | None = None
    entities: list[str] = Field(default_factory=list)
    severity: float = 0.1  # 0..1 normalised impact estimate at ingest
    embedding: list[float] | None = None
    payload: dict = Field(default_factory=dict)

    def region_key(self) -> str:
        if self.geo and self.geo.region:
            return self.geo.region
        return "GLOBAL"

    def topic_key(self) -> str:
        """Coarse topic used for burst detection (source + first entity)."""
        ent = self.entities[0] if self.entities else "general"
        return f"{self.source.value}:{ent}".lower()


class CausalRelation(BaseModel):
    """A directed causal claim extracted from unstructured data."""

    cause: str
    effect: str
    confidence: float = 0.5  # 0..1
    evidence_event: str | None = None
    ts: datetime = Field(default_factory=utcnow)


class Extraction(BaseModel):
    """Output of the multi-modal understanding layer for one event."""

    event_id: str
    entities: list[str] = Field(default_factory=list)
    relations: list[CausalRelation] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    sentiment: float = 0.0  # -1..1
    summary: str = ""


class Hypothesis(BaseModel):
    """A specialist agent's structured claim about an emerging risk."""

    id: str = Field(default_factory=lambda: new_id("hyp"))
    agent: str
    domain: str  # geopolitical | economic | climate | health
    claim: str
    confidence: float = 0.5
    severity: float = 0.5
    event_ids: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    ts: datetime = Field(default_factory=utcnow)

    @property
    def risk_score(self) -> float:
        return round(self.confidence * self.severity, 4)


class CascadeEffect(BaseModel):
    """One simulated downstream effect from the Monte Carlo engine."""

    node: str
    order: int  # 1 = direct, 2 = second-order, ...
    probability: float
    mean_impact: float
    paths: int


class RiskAssessment(BaseModel):
    """Meta-agent's unified output for one scenario."""

    id: str = Field(default_factory=lambda: new_id("ra"))
    ts: datetime = Field(default_factory=utcnow)
    scenario: str
    trigger_event_id: str | None = None
    risk_score: float = 0.0
    horizon_hours: int = 72
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    cascade_effects: list[CascadeEffect] = Field(default_factory=list)
    summary: str = ""
    recommended_actions: list[str] = Field(default_factory=list)


class AlertLevel(str, Enum):
    INFO = "info"
    WATCH = "watch"
    WARNING = "warning"
    CRITICAL = "critical"

    @classmethod
    def from_score(cls, score: float) -> AlertLevel:
        if score >= 0.8:
            return cls.CRITICAL
        if score >= 0.65:
            return cls.WARNING
        if score >= 0.45:
            return cls.WATCH
        return cls.INFO


class Alert(BaseModel):
    id: str = Field(default_factory=lambda: new_id("alr"))
    ts: datetime = Field(default_factory=utcnow)
    level: AlertLevel = AlertLevel.INFO
    title: str
    description: str = ""
    risk_score: float = 0.0
    assessment_id: str | None = None
    region: str | None = None
    acknowledged: bool = False


class AgentTrace(BaseModel):
    """One step of an agent's ReAct loop — surfaced in the dashboard."""

    agent: str
    step: int
    thought: str = ""
    tool: str | None = None
    tool_args: dict = Field(default_factory=dict)
    tool_result: str = ""
    ts: datetime = Field(default_factory=utcnow)
