"""FastAPI application exposing the KAIROS platform.

Run with::

    uvicorn kairos.api.app:app --reload

The orchestrator is created lazily on the first request (never at import
time), so health checks and test imports stay cheap. All state lives in the
registry's backends — memory mode is fully self-contained; docker mode
swaps in Kafka/Neo4j/Qdrant/Redis via ``KAIROS_BACKEND=docker``.

Security
--------
* :func:`install_security` attaches security headers, a per-IP rate
  limiter, and a CORS middleware driven by ``Settings``.
* :class:`kairos.security.api_key.APIKeyAuth` is the FastAPI dependency
  on every non-system route. It reads ``KAIROS_API_KEY`` and compares it
  (constant-time) against the ``X-API-Key`` header.
* :class:`kairos.security.log_scrub.ScrubbingFilter` strips
  ``Authorization``/``X-API-Key``/``password``/URL query strings from
  every log record.
* ``/docs``, ``/redoc``, and ``/openapi.json`` are disabled unless
  ``KAIROS_ENABLE_DOCS=true``.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, HttpUrl

from kairos import __version__
from kairos.api.alerts import AlertEngine
from kairos.api.metrics import METRICS
from kairos.config import get_settings
from kairos.core.events import AlertLevel, Event, RiskAssessment
from kairos.graph import schema
from kairos.orchestrator import Orchestrator
from kairos.prediction.cascade import CascadeSimulator
from kairos.security import APIKeyAuth, install_scrubber, install_security
from kairos.security.safe_fetch import is_safe_url

log = logging.getLogger("kairos.api")

_START = time.monotonic()
_ORCH: Orchestrator | None = None


def get_orchestrator() -> Orchestrator:
    global _ORCH
    if _ORCH is None:
        _ORCH = Orchestrator()
    return _ORCH


def reset_orchestrator() -> None:
    """Drop the singleton (used by tests to isolate registry state)."""
    global _ORCH
    if _ORCH is not None:
        try:
            _ORCH.registry.close()
        except Exception:  # noqa: BLE001
            pass
    _ORCH = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    install_scrubber()
    yield  # the orchestrator builds lazily; nothing to pre-warm
    reset_orchestrator()


def _build_app() -> FastAPI:
    settings = get_settings()
    docs = {
        "docs_url": "/docs" if settings.enable_docs else None,
        "redoc_url": "/redoc" if settings.enable_docs else None,
        "openapi_url": "/openapi.json" if settings.enable_docs else None,
    }
    app = FastAPI(
        title="KAIROS API",
        version=__version__,
        description=(
            "Knowledge-driven Autonomous Intelligence for Real-time Observational "
            "Synthesis — ingest events, query the causal knowledge graph, run "
            "cascade simulations, and consume systemic-risk alerts."
        ),
        lifespan=lifespan,
        **docs,
    )
    install_security(app, settings)
    return app


app = _build_app()
_AUTH = Depends(APIKeyAuth())


@app.middleware("http")
async def _instrument(request, call_next):
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", request.url.path)
        elapsed = time.perf_counter() - started
        METRICS.inc(
            "kairos_http_requests_total",
            {"method": request.method, "path": path, "status": str(status)},
        )
        METRICS.observe("kairos_http_request_seconds", elapsed, {"path": path})


# --------------------------------------------------------------------------- #
# request models
# --------------------------------------------------------------------------- #
class EventsPayload(BaseModel):
    """POST /events body — one or many events, optional batch assessment."""

    events: list[Event] = Field(min_length=1, max_length=100)
    assess: bool = Field(
        default=False,
        description="Also run one combined risk assessment across these events "
        "(auto severity-triggers are suppressed for the batch).",
    )


class AssessPayload(BaseModel):
    """POST /assess body — assess explicit events or the recent window."""

    events: list[Event] | None = None
    scenario: str | None = None
    trigger_event_id: str | None = None
    use_recent: bool = True
    limit: int = Field(default=10, ge=1, le=100)


class SimulatePayload(BaseModel):
    """POST /simulate body — Monte Carlo cascade from graph nodes."""

    sources: list[str] = Field(default_factory=list)
    severity: float | dict[str, float] = 1.0
    runs: int | None = Field(default=None, ge=1, le=200_000)
    max_depth: int | None = Field(default=None, ge=1, le=12)


class GraphQuery(BaseModel):
    """POST /graph/query body — one of node/neighbors/subgraph/paths."""

    mode: str = Field(pattern="^(node|neighbors|subgraph|paths)$")
    center: str
    target: str | None = None
    depth: int = Field(default=2, ge=1, le=6)
    max_depth: int = Field(default=3, ge=1, le=8)


class WebhookPayload(BaseModel):
    url: HttpUrl


# --------------------------------------------------------------------------- #
# health & telemetry
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["system"])
def health() -> dict:
    orch = get_orchestrator()
    payload = orch.status()
    payload.update(
        status="ok",
        version=__version__,
        uptime_s=round(time.monotonic() - _START, 3),
    )
    return payload


@app.get("/metrics", tags=["system"], response_class=Response)
def metrics() -> Response:
    return Response(content=METRICS.render(), media_type="text/plain; version=0.0.4")


# --------------------------------------------------------------------------- #
# events
# --------------------------------------------------------------------------- #
@app.post("/events", tags=["events"], dependencies=[_AUTH])
def ingest_events(payload: EventsPayload) -> dict:
    """Run events through enrich → embed → graph → (maybe) assess.

    Severe events auto-trigger their own assessment; pass ``assess=true``
    to instead get one combined assessment covering the whole batch.
    """
    orch = get_orchestrator()
    suppress = False if payload.assess else None  # batch mode defers to one assess()
    ingested = [orch.process(e, force_assess=suppress) for e in payload.events]

    assessment = None
    if payload.assess and payload.events:
        combined = orch.assess(payload.events, scenario=f"scenario:batch:{payload.events[0].id}")
        assessment = combined.model_dump(mode="json")
    else:
        fired = [r.assessment_id for r in ingested if r.assessment_id]
        if fired:
            assessment = _assessment_blob(orch, fired[-1])

    METRICS.inc("kairos_events_ingested_total", amount=len(payload.events))
    return {"results": [r.model_dump() for r in ingested], "assessment": assessment}


@app.get("/events", tags=["events"], dependencies=[_AUTH])
def recent_events(limit: int = Query(default=50, ge=1, le=500)) -> list[dict]:
    return get_orchestrator().recent_events(limit)


# --------------------------------------------------------------------------- #
# assessment & agents
# --------------------------------------------------------------------------- #
@app.post("/assess", tags=["risk"], response_model=RiskAssessment, dependencies=[_AUTH])
def assess(payload: AssessPayload) -> RiskAssessment:
    """Full pipeline: dispatch specialists → merge → cascade simulate → alert."""
    orch = get_orchestrator()
    events: list[Event] = list(payload.events or [])
    if not events:
        if not payload.use_recent:
            raise HTTPException(422, "no events provided and use_recent=false")
        recent = [Event.model_validate(e) for e in orch.recent_events(payload.limit)]
        if not recent:
            raise HTTPException(409, "no events available to assess — POST /events first")
        events = recent
    return orch.assess(events, scenario=payload.scenario,
                       trigger_event_id=payload.trigger_event_id)


@app.get("/assessments", tags=["risk"], dependencies=[_AUTH])
def list_assessments(limit: int = Query(default=20, ge=1, le=200)) -> list[dict]:
    orch = get_orchestrator()
    ids = list(orch.registry.memory.keys("assessment:"))
    blobs = [b for i in ids[-limit:] if (b := _assessment_blob(orch, i.removeprefix("assessment:")))]
    return blobs[::-1]


@app.get("/assessments/{assessment_id}", tags=["risk"], dependencies=[_AUTH])
def get_assessment(assessment_id: str) -> dict:
    blob = _assessment_blob(get_orchestrator(), assessment_id)
    if blob is None:
        raise HTTPException(404, f"unknown assessment {assessment_id}")
    return blob


def _assessment_blob(orch: Orchestrator, assessment_id: str) -> dict | None:
    raw = orch.registry.memory.get(f"assessment:{assessment_id}")
    if raw is None:
        return None
    if isinstance(raw, RiskAssessment):
        return raw.model_dump(mode="json")
    return raw


@app.get("/agents/traces", tags=["agents"], dependencies=[_AUTH])
def agent_traces(limit: int = Query(default=50, ge=1, le=500)) -> list[dict]:
    meta = get_orchestrator().meta
    traces = getattr(meta, "traces", [])
    return [t.model_dump(mode="json") for t in traces[-int(limit):][::-1]]


# --------------------------------------------------------------------------- #
# knowledge graph & simulation
# --------------------------------------------------------------------------- #
@app.post("/graph/query", tags=["graph"], dependencies=[_AUTH])
def graph_query(query: GraphQuery) -> Any:
    graph = get_orchestrator().registry.graph
    center = query.center if ":" in query.center else schema.entity_id(query.center)
    if graph.get_node(center) is None:
        raise HTTPException(404, f"unknown node {center}")

    if query.mode == "node":
        return graph.get_node(center)
    if query.mode == "neighbors":
        return graph.neighbors(center)
    if query.mode == "subgraph":
        return graph.subgraph(center, depth=query.depth)

    paths = graph.causal_paths(center, dst=query.target, max_depth=query.max_depth)
    return {"source": center, "target": query.target, "paths": paths}


@app.post("/simulate", tags=["simulation"], dependencies=[_AUTH])
def simulate(payload: SimulatePayload) -> Any:
    """Monte Carlo cascade from explicit source nodes (entity/event ids)."""
    orch = get_orchestrator()
    sources = payload.sources or []
    if not sources:
        raise HTTPException(422, "sources required — entity ids like 'ent:oil prices'")

    simulator = orch.simulator
    if payload.runs is not None or payload.max_depth is not None:
        settings = orch.settings
        simulator = CascadeSimulator(
            orch.registry.graph,
            runs=payload.runs or settings.monte_carlo_runs,
            max_depth=payload.max_depth or settings.cascade_max_depth,
            seed=settings.seed,
        )
    known = {s: s for s in sources if orch.registry.graph.get_node(s)}
    missing = [s for s in sources if s not in known]
    result = simulator.simulate(list(known), severity=payload.severity)
    result["unresolved_sources"] = missing
    METRICS.inc("kairos_simulations_total")
    return result


@app.get("/graph/stats", tags=["graph"], dependencies=[_AUTH])
def graph_stats() -> dict:
    stats_fn = getattr(get_orchestrator().registry.graph, "stats", None)
    return stats_fn() if callable(stats_fn) else {}


# --------------------------------------------------------------------------- #
# alerts & webhooks
# --------------------------------------------------------------------------- #
@app.get("/alerts", tags=["alerts"], dependencies=[_AUTH])
def list_alerts(
    level: AlertLevel | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    unacknowledged_only: bool = False,
) -> list[dict]:
    engine = _alert_engine()
    return engine.list_alerts(level=level, limit=limit,
                              unacknowledged_only=unacknowledged_only)


@app.post("/alerts/{alert_id}/ack", tags=["alerts"], dependencies=[_AUTH])
def acknowledge_alert(alert_id: str) -> dict:
    engine = _alert_engine()
    if not engine.acknowledge(alert_id):
        raise HTTPException(404, f"unknown alert {alert_id}")
    return {"id": alert_id, "acknowledged": True}


def _alert_engine() -> AlertEngine:
    return get_orchestrator().alerts


@app.get("/webhooks", tags=["alerts"], dependencies=[_AUTH])
def list_webhooks() -> dict:
    dispatcher = _alert_engine().webhooks
    return {"urls": dispatcher.urls, "timeout_s": dispatcher.timeout}


def _validate_webhook_url(url: str) -> None:
    """Reject URLs that fail the SSRF guard or violate the host allowlist."""
    settings = get_settings()
    parsed_host = url.split("//", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
    if settings.webhook_allowlist_hosts and parsed_host not in {
        h.lower() for h in settings.webhook_allowlist_hosts
    }:
        raise HTTPException(422, f"host {parsed_host!r} not in webhook allowlist")
    if not settings.webhook_allow_internal and not is_safe_url(url):
        raise HTTPException(422, "url blocked by SSRF guard")


@app.post("/webhooks", tags=["alerts"], status_code=201, dependencies=[_AUTH])
def register_webhook(payload: WebhookPayload) -> dict:
    url = str(payload.url)
    _validate_webhook_url(url)
    engine = _alert_engine()
    created = engine.webhooks.register(url)
    return {"url": url, "created": created,
            "total": len(engine.webhooks.urls)}


@app.delete("/webhooks", tags=["alerts"], dependencies=[_AUTH])
def unregister_webhook(url: str = Query(...)) -> dict:
    removed = _alert_engine().webhooks.unregister(url)
    if not removed:
        raise HTTPException(404, f"webhook not registered: {url}")
    return {"url": url, "removed": True}


# --------------------------------------------------------------------------- #
# error sanitization (M-6: do not leak internal exception messages)
# --------------------------------------------------------------------------- #
@app.exception_handler(Exception)
async def _safe_exception_handler(request: Request, exc: Exception) -> Response:
    request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
    log.exception("request_id=%s %s %s failed", request_id, request.method, request.url.path)
    return Response(
        content=f'{{"error":"internal_error","request_id":"{request_id}"}}',
        status_code=500,
        media_type="application/json",
    )
