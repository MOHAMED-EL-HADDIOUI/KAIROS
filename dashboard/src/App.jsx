// KAIROS dashboard — globe + event feed + risk board + alerts + agent timeline.
import { useMemo, useState } from 'react'
import AgentTimeline from './components/AgentTimeline'
import AlertsPanel from './components/AlertsPanel'
import EventFeed from './components/EventFeed'
import Globe from './components/Globe'
import RiskBoard from './components/RiskBoard'
import { useHealth, usePolling } from './api'

export default function App() {
  const health = useHealth()
  const events = usePolling('/events?limit=60', 5000)
  const assessments = usePolling('/assessments?limit=10', 8000)
  const alerts = usePolling('/alerts?limit=20', 5000)
  const traces = usePolling('/agents/traces?limit=40', 5000)
  const [selectedId, setSelectedId] = useState(null)

  const latestAssessment = useMemo(
    () => (assessments.data && assessments.data.length ? assessments.data[0] : null),
    [assessments.data],
  )

  const offline = !health.online

  return (
    <div className="app">
      <header className="topbar">
        <h1>
          KAIROS<span className="cursor">▮</span>
        </h1>
        <span className="tagline">systemic risk observatory</span>
        <div className="spacer" />
        {offline ? (
          <span className="status offline">● API offline — retrying…</span>
        ) : (
          <span className="status online">
            ● {health.backend || 'connected'} · llm:{health.llm || '?'} · events:
            {health.events_processed ?? 0}
          </span>
        )}
      </header>

      <main className="grid">
        <section className="card globe-card">
          <Globe
            events={events.data || []}
            selectedId={selectedId}
            onSelect={(e) => setSelectedId(e?.id ?? null)}
          />
          <div className="legend">
            <span><i className="dot d-low" /> low</span>
            <span><i className="dot d-mid" /> elevated</span>
            <span><i className="dot d-high" /> severe</span>
          </div>
        </section>

        <section className="card feed-card">
          <h3>Event feed</h3>
          <EventFeed
            events={events.data || []}
            selectedId={selectedId}
            onSelect={(e) => setSelectedId(e?.id)}
          />
        </section>

        <section className="card risk-card">
          <h3>Risk board</h3>
          <RiskBoard assessment={latestAssessment} />
        </section>

        <section className="card alerts-card">
          <h3>Alerts</h3>
          <AlertsPanel alerts={alerts.data || []} onAck={() => alerts.data && null} />
        </section>

        <section className="card agents-card">
          <h3>Agent activity</h3>
          <AgentTimeline traces={traces.data || []} />
        </section>
      </main>
    </div>
  )
}
