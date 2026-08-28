"""LLM clients: a deterministic offline MockLLM plus real provider adapters.

The :class:`MockLLM` is the backbone of KAIROS' offline mode: it implements
the exact JSON protocols the understanding layer and the agent runtime speak,
using rule-based extraction and a tiny step state-machine, so the *entire*
agentic pipeline runs without network access or API keys — and passes
deterministic tests. Real providers slot in via ``KAIROS_LLM=openai|anthropic``.
"""

from __future__ import annotations

import json
import re

from kairos.config import LLMProvider, Settings
from kairos.core.interfaces import LLMClient

# --------------------------------------------------------------------------- #
# Shared heuristics used by MockLLM (also handy for tests)
# --------------------------------------------------------------------------- #
CAUSAL_VERBS = {
    "caused": 0.9,
    "causes": 0.9,
    "triggered": 0.85,
    "triggering": 0.85,
    "led to": 0.8,
    "leading to": 0.8,
    "forced": 0.75,
    "disrupted": 0.75,
    "disrupting": 0.75,
    "spark": 0.7,
    "sparked": 0.7,
    "driving": 0.7,
    "fuelling": 0.65,
    "fueling": 0.65,
    "worsened": 0.65,
    "escalated": 0.65,
}

NEGATIVE_WORDS = {
    "crisis", "collapse", "outbreak", "shortage", "default", "sanctions",
    "earthquake", "flood", "drought", "war", "conflict", "strike", "surge",
    "plunge", "warning", "emergency", "famine", "epidemic", "blackout",
    "disruption", "contagion", "recession", "evacuation", "casualties",
}

POSITIVE_WORDS = {"recovery", "agreement", "ceasefire", "stabilized", "surplus", "aid"}


def _heuristic_entities(text: str) -> list[str]:
    """Capitalised multi-word spans, minus sentence starters — crude but stable."""
    spans = re.findall(r"\b([A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*){0,3})\b", text)
    out: list[str] = []
    for s in spans:
        s = s.strip()
        # lone articles/pronouns are sentence starters, not entities
        if " " not in s and s in {"A", "An", "The", "In", "On", "At", "It", "Is", "This", "That"}:
            continue
        if len(s) > 2 and s not in out and not s.isupper():
            out.append(s)
    return out[:10]


def _heuristic_relations(text: str, entities: list[str], event_id: str | None) -> list[dict]:
    """Find '<X> <causal verb> <Y>' patterns between known entities/noun phrases."""
    rels: list[dict] = []
    low = text.lower()
    for verb, conf in CAUSAL_VERBS.items():
        for m in re.finditer(re.escape(verb), low):
            before = text[: m.start()].rsplit(".", 1)[-1].strip()
            after = text[m.end():].split(".", 1)[0].strip()
            cause = None
            for e in entities:
                if e.lower() in before.lower():
                    cause = e
                    break
            effect = None
            for e in entities:
                if e.lower() in after.lower() and e != cause:
                    effect = e
                    break
            if cause is None and before:
                cause = before.split(",")[-1].strip()[:60]
            if effect is None and after:
                effect = after.split(",")[0].strip()[:60]
            if cause and effect and cause != effect:
                rels.append(
                    {
                        "cause": cause,
                        "effect": effect,
                        "confidence": conf,
                        "evidence_event": event_id,
                    }
                )
    # dedupe
    seen, uniq = set(), []
    for r in rels:
        key = (r["cause"].lower(), r["effect"].lower())
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq[:8]


def _heuristic_sentiment(text: str) -> float:
    low = text.lower()
    neg = sum(1 for w in NEGATIVE_WORDS if w in low)
    pos = sum(1 for w in POSITIVE_WORDS if w in low)
    total = neg + pos
    return round((pos - neg) / total, 3) if total else 0.0


# --------------------------------------------------------------------------- #
# MockLLM
# --------------------------------------------------------------------------- #
class MockLLM(LLMClient):
    """Deterministic protocol-compatible stand-in for a real LLM."""

    name = "mock"

    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str:
        sys_l = system.lower()
        if "extraction engine" in sys_l or "extract" in sys_l and "entities" in sys_l:
            return json.dumps(self._extract(prompt))
        if "meta-agent" in sys_l:
            return json.dumps(self._meta_merge(prompt))
        # default: agent ReAct protocol
        return json.dumps(self._react_step(system, prompt))

    # -- understanding-layer protocol ------------------------------------
    def _extract(self, prompt: str) -> dict:
        event_id = None
        m = re.search(r"event_id:\s*(\S+)", prompt)
        if m:
            event_id = m.group(1)
        text = prompt.split("TEXT:", 1)[-1].strip() if "TEXT:" in prompt else prompt
        first_line = text.splitlines()[0] if text else ""
        entities = _heuristic_entities(text or first_line)
        return {
            "entities": entities,
            "relations": _heuristic_relations(text, entities, event_id),
            "keywords": [w for w in NEGATIVE_WORDS if w in text.lower()][:6],
            "sentiment": _heuristic_sentiment(text),
            "summary": (first_line[:200]).strip(),
        }

    # -- meta-agent merge protocol ----------------------------------------
    def _meta_merge(self, prompt: str) -> dict:
        try:
            payload = json.loads(prompt.split("HYPOTHESES:", 1)[-1].strip())
        except (json.JSONDecodeError, IndexError):
            payload = []
        if not payload:
            return {
                "summary": "No specialist hypotheses available; insufficient signal.",
                "risk_score": 0.1,
                "recommended_actions": ["Continue monitoring"],
            }
        payload.sort(key=lambda h: h.get("confidence", 0) * h.get("severity", 0), reverse=True)
        top = payload[0]
        score = sum(h.get("confidence", 0.3) * h.get("severity", 0.3) for h in payload)
        score = round(min(1.0, score / max(1, len(payload)) + top.get("severity", 0) * 0.15), 3)
        domains = sorted({h.get("domain", "general") for h in payload})
        return {
            "summary": (
                f"Convergent signal across {len(payload)} hypotheses "
                f"({', '.join(domains)}). Dominant claim: {top.get('claim', 'n/a')}"
            ),
            "risk_score": score,
            "recommended_actions": [
                f"Validate dominant hypothesis: {top.get('claim', 'n/a')[:120]}",
                f"Pre-position response capacity for {top.get('domain', 'general')} domain",
                "Increase ingestion cadence for affected region",
            ],
        }

    # -- specialist ReAct protocol -----------------------------------------
    def _react_step(self, system: str, prompt: str) -> dict:
        step = 1
        m = re.search(r"\[step (\d+)/(\d+)\]", prompt)
        if m:
            step = int(m.group(1))
        domain = "general"
        dm = re.search(r"domain:\s*(\w+)", system.lower())
        if dm:
            domain = dm.group(1)

        # parse the EVENTS block: "- [id] title | entities: .. | severity: x | region: y"
        events: list[dict] = []
        for line in prompt.splitlines():
            em = re.match(r"-\s*\[(\S+)\]\s*(.+)", line.strip())
            if em and "severity:" in line:
                title = em.group(2).split("|")[0].strip()
                sev = re.search(r"severity:\s*([\d.]+)", line)
                ents = re.search(r"entities:\s*([^|]+)", line)
                region = re.search(r"region:\s*(\S+)", line)
                events.append(
                    {
                        "id": em.group(1),
                        "title": title,
                        "severity": float(sev.group(1)) if sev else 0.5,
                        "entities": [e.strip() for e in ents.group(1).split(",")] if ents else [],
                        "region": region.group(1) if region else "GLOBAL",
                    }
                )
        anchor = events[0] if events else {"id": "evt_unknown", "title": "unknown event",
                                           "severity": 0.4, "entities": [], "region": "GLOBAL"}

        if step == 1:
            entity = anchor["entities"][0] if anchor["entities"] else anchor["title"][:40]
            return {
                "thought": f"Querying the knowledge graph for context on '{entity}'.",
                "action": {"tool": "graph_query", "args": {"entity": entity, "depth": 2}},
            }
        if step == 2:
            note = f"{domain} assessment anchored on {anchor['title'][:80]}"
            return {
                "thought": "Recording intermediate findings to shared memory.",
                "action": {
                    "tool": "memory_write",
                    "args": {"key": f"notes:{domain}:{anchor['id']}", "value": note},
                },
            }
        if step == 3:
            sev = min(1.0, anchor["severity"] + 0.1)
            claim = (
                f"{anchor['title'][:100]} may cascade through {domain} systems "
                f"in region {anchor['region']}."
            )
            return {
                "thought": "Evidence sufficient to emit a structured hypothesis.",
                "action": {
                    "tool": "emit_hypothesis",
                    "args": {
                        "claim": claim,
                        "confidence": 0.6 + round(anchor["severity"] / 4, 2),
                        "severity": round(sev, 2),
                        "event_ids": [e["id"] for e in events[:5]],
                        "evidence": [e["title"][:100] for e in events[:3]],
                    },
                },
            }
        return {
            "thought": "Analysis complete.",
            "final": (
                f"[{domain}] {anchor['title'][:100]}: assessed severity "
                f"{anchor['severity']:.2f}; cascade risk flagged for {anchor['region']}."
            ),
        }


# --------------------------------------------------------------------------- #
# Real providers (thin, requests-based — no SDK dependency)
# --------------------------------------------------------------------------- #
class OpenAICompatibleClient(LLMClient):
    """Works with api.openai.com and any OpenAI-compatible endpoint."""

    def __init__(self, settings: Settings) -> None:
        import requests

        self._requests = requests
        self._url = settings.openai_base_url.rstrip("/") + "/chat/completions"
        self._key = settings.openai_api_key
        self._model = settings.openai_model
        self._timeout = settings.llm_timeout
        self.name = f"openai:{self._model}"

    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str:
        body: dict = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = self._requests.post(
            self._url,
            headers={"Authorization": f"Bearer {self._key}"},
            json=body,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class AnthropicClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        import requests

        self._requests = requests
        self._key = settings.anthropic_api_key
        self._model = settings.anthropic_model
        self._timeout = settings.llm_timeout
        self.name = f"anthropic:{self._model}"

    def complete(self, system: str, prompt: str, *, json_mode: bool = False) -> str:
        resp = self._requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self._key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self._model,
                "max_tokens": 1024,
                "system": system + ("\nRespond ONLY with a JSON object." if json_mode else ""),
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return "".join(b["text"] for b in resp.json()["content"] if b.get("type") == "text")


def get_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == LLMProvider.OPENAI:
        return OpenAICompatibleClient(settings)
    if settings.llm_provider == LLMProvider.ANTHROPIC:
        return AnthropicClient(settings)
    return MockLLM()
