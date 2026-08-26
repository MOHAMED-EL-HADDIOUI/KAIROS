// Agent activity timeline: ReAct steps grouped per agent, newest first.
const TOOL_ICONS = {
  graph_query: '🕸',
  memory_write: '✎',
  memory_read: '☰',
  web_search: '🌐',
  emit_hypothesis: '💡',
  spawn_subagent: '⑃',
}

export default function AgentTimeline({ traces = [] }) {
  if (!traces.length) return <div className="empty">No agent activity yet.</div>
  return (
    <ul className="timeline">
      {traces.map((t, i) => (
        <li key={`${t.agent}-${t.step}-${i}`} className="trace">
          <span className="agent-badge">{t.agent}</span>
          <span className="step">step {t.step}</span>
          {t.tool && (
            <span className="tool">
              {TOOL_ICONS[t.tool] || '⚙'} {t.tool}
            </span>
          )}
          {t.thought && <div className="thought">{t.thought.slice(0, 140)}</div>}
        </li>
      ))}
    </ul>
  )
}
