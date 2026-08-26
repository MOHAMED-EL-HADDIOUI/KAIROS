"""Financial signal adapter.

Live mode samples a keyless public FX endpoint (Frankfurter/ECB reference
rates) and turns large moves into events. Synthetic mode emits deterministic
market-shock events.
"""

from __future__ import annotations

from kairos.core.events import Event, Modality, SourceType
from kairos.ingestion.sources.base import BaseSource

FRANKFURTER = "https://api.frankfurter.app/latest"


class FinanceSource(BaseSource):
    name = "finance"
    source_type = SourceType.FINANCE
    topic = "raw.finance"

    def fetch_live(self) -> list[Event]:
        data = self._http_get_json(f"{FRANKFURTER}?from=USD&to=EUR,JPY,GBP,CNY")
        rates = data.get("rates", {})
        events: list[Event] = []
        for pair, rate in rates.items():
            events.append(
                Event(
                    source=self.source_type,
                    modality=Modality.TIMESERIES,
                    title=f"USD/{pair} reference rate {rate:.4f}",
                    severity=0.2,
                    entities=[f"USD{pair}"],
                    payload={"rate": rate, "date": data.get("date")},
                )
            )
        return events

    def fetch_synthetic(self) -> list[Event]:
        shocks = [
            ("USD/JPY plunge as safe-haven flows accelerate", "USDJPY", 0.6),
            ("Sovereign bond spreads widen sharply in emerging markets", "EM Bonds", 0.7),
            ("Brent crude spikes on tanker route disruption", "Brent", 0.65),
        ]
        out: list[Event] = []
        for title, ent, sev in shocks:
            out.append(
                Event(
                    source=self.source_type,
                    modality=Modality.TIMESERIES,
                    title=title,
                    severity=self._clamp(sev + self.rng.uniform(-0.03, 0.03)),
                    entities=[ent],
                    payload={"rate": round(self.rng.uniform(0.5, 200.0), 4)},
                )
            )
        return out
