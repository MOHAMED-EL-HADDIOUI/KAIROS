"""Alert engine: risk-score thresholds → Alert records + webhook fan-out.

The engine is deliberately dependency-light: it stores alerts in the shared
:class:`~kairos.core.interfaces.MemoryStore` (Redis in docker mode) and posts
JSON payloads to registered webhooks with hard timeouts, swallowing delivery
failures so a dead endpoint never stalls the assessment pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from kairos.config import get_settings
from kairos.core.events import Alert, AlertLevel, RiskAssessment

log = logging.getLogger("kairos.alerts")

DEFAULT_TIMEOUT_S = 4.0

__all__ = ["AlertEngine", "WebhookDispatcher"]


class WebhookDispatcher:
    """Posts alert payloads to a set of HTTP endpoints, best-effort."""

    def __init__(
        self,
        urls: Iterable[str] = (),
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        session=None,
    ) -> None:
        self._urls: list[str] = list(dict.fromkeys(urls))
        self.timeout = float(timeout)
        self._session = session  # injectable for tests

    @property
    def urls(self) -> list[str]:
        return list(self._urls)

    def register(self, url: str) -> bool:
        """Add a webhook; returns False when it was already registered."""
        if url in self._urls:
            return False
        self._urls.append(url)
        return True

    def unregister(self, url: str) -> bool:
        if url not in self._urls:
            return False
        self._urls.remove(url)
        return True

    def dispatch(self, payload: dict) -> list[dict]:
        """POST ``payload`` to every endpoint; per-URL results never raise."""
        results: list[dict] = []
        if not self._urls:
            return results
        import requests

        for url in self._urls:
            outcome = {"url": url, "ok": False}
            try:
                resp = (self._session or requests).post(
                    url, json=payload, timeout=self.timeout
                )
                outcome["status"] = int(resp.status_code)
                outcome["ok"] = resp.status_code < 400
            except Exception as exc:  # noqa: BLE001 - delivery must be non-fatal
                outcome["error"] = f"{type(exc).__name__}: {exc}"
            results.append(outcome)
            log.debug("webhook %s -> %s", url, outcome.get("ok", outcome.get("error")))
        return results


class AlertEngine:
    """Turns risk assessments into alerts at/above the configured threshold."""

    def __init__(
        self,
        memory=None,
        *,
        threshold: float | None = None,
        webhooks: WebhookDispatcher | None = None,
    ) -> None:
        self.memory = memory
        self.threshold = float(
            threshold if threshold is not None else get_settings().alert_threshold
        )
        self.webhooks = webhooks or WebhookDispatcher()
        self.items: list[Alert] = []
        self._hydrate()

    # -- evaluation ------------------------------------------------------- #
    def evaluate(self, assessment: RiskAssessment, *, region: str | None = None) -> Alert | None:
        """Create/dispatch an alert when the assessment clears the threshold."""
        if assessment.risk_score < self.threshold:
            return None

        level = AlertLevel.from_score(assessment.risk_score)
        top_effects = sorted(
            assessment.cascade_effects, key=lambda e: (-e.probability, -e.mean_impact)
        )[:3]
        title = (
            f"[{level.value.upper()}] systemic risk {assessment.risk_score:.2f} "
            f"— {assessment.scenario}"
        )
        description = assessment.summary or (
            f"{len(assessment.hypotheses)} specialist hypotheses merged; "
            f"{len(assessment.cascade_effects)} simulated downstream effects."
        )
        region = region or _dominant_region(assessment)

        alert = Alert(
            level=level,
            title=title[:200],
            description=description[:1000],
            risk_score=assessment.risk_score,
            assessment_id=assessment.id,
            region=region,
        )
        self.items.append(alert)
        from kairos.api.metrics import METRICS

        METRICS.inc("kairos_alerts_total", {"level": level.value})

        record = alert.model_dump(mode="json")
        record["top_effects"] = [e.model_dump() for e in top_effects]
        record["hypothesis_count"] = len(assessment.hypotheses)
        record["recommended_actions"] = list(assessment.recommended_actions[:5])
        if self.memory is not None:
            try:
                self.memory.append("alerts", record)
                self.memory.set(f"alert:{alert.id}", record)
            except Exception:  # noqa: BLE001
                log.warning("alert persistence failed", exc_info=True)

        payload = {
            "type": "kairos.systemic_risk",
            "alert": record,
            "scenario": assessment.scenario,
            "summary": assessment.summary,
        }
        outcomes = self.webhooks.dispatch(payload)
        failed = [o for o in outcomes if not o.get("ok")]
        if failed:
            log.warning("%d/%d webhook deliveries failed", len(failed), len(outcomes))
        return alert

    # -- reads / mutations -------------------------------------------------- #
    def acknowledge(self, alert_id: str) -> bool:
        for i, alert in enumerate(self.items):
            if alert.id == alert_id:
                alert.acknowledged = True
                self.items[i] = alert
                self._persist(alert)
                return True
        return False

    def list_alerts(
        self,
        *,
        level: AlertLevel | str | None = None,
        limit: int | None = None,
        unacknowledged_only: bool = False,
    ) -> list[dict]:
        items = reversed(self.items)  # newest first
        if level is not None:
            want = level.value if isinstance(level, AlertLevel) else str(level)
            items = [a for a in items if a.level.value == want]
        if unacknowledged_only:
            items = [a for a in items if not a.acknowledged]
        out = [a.model_dump(mode="json") for a in items]
        return out[: int(limit)] if limit else out

    # -- internals ------------------------------------------------------------ #
    def _hydrate(self) -> None:
        """Reload persisted alerts so engine instances share state via memory."""
        if self.memory is None:
            return
        try:
            stored = self.memory.get("alerts", [])
        except Exception:  # noqa: BLE001
            return
        known = {a.id for a in self.items}
        for raw in stored or []:
            try:
                alert = Alert.model_validate(raw)
            except Exception:  # noqa: BLE001
                continue
            if alert.id not in known:
                self.items.append(alert)
                known.add(alert.id)

    def _persist(self, alert: Alert) -> None:
        if self.memory is None:
            return
        try:
            self.memory.set(f"alert:{alert.id}", alert.model_dump(mode="json"))
        except Exception:  # noqa: BLE001
            pass


def _dominant_region(assessment: RiskAssessment) -> str | None:
    """Most frequent region tag across the scenario's evidence event ids."""
    counts: dict[str, int] = {}
    for effect in sorted(assessment.cascade_effects, key=lambda e: -e.probability)[:5]:
        node = effect.node
        if node.startswith("reg:"):
            counts[node[4:]] = counts.get(node[4:], 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]
