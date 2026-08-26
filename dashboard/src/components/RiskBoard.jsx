// Latest risk assessment: score gauge, summary, cascade effects, hypotheses.
const LEVEL_COLORS = { info: '#4c8dff', watch: '#f0b429', warning: '#f06a1d', critical: '#e5484d' }

export default function RiskBoard({ assessment }) {
  if (!assessment) return <div className="empty">No assessment yet.</div>
  const pct = Math.round((assessment.risk_score ?? 0) * 100)
  const level =
    assessment.risk_score >= 0.8 ? 'critical'
    : assessment.risk_score >= 0.65 ? 'warning'
    : assessment.risk_score >= 0.45 ? 'watch' : 'info'

  const effects = [...(assessment.cascade_effects || [])]
    .sort((a, b) => b.probability - a.probability)
    .slice(0, 6)

  return (
    <div className="risk-board">
      <div className="gauge-row">
        <div className="gauge">
          <div className="gauge-fill" style={{
            width: `${pct}%`,
            background: `linear-gradient(90deg, #2f81f7, ${LEVEL_COLORS[level]})`,
          }} />
        </div>
        <div className="gauge-num" style={{ color: LEVEL_COLORS[level] }}>
          {(assessment.risk_score ?? 0).toFixed(2)}
        </div>
      </div>
      <div className="scenario">
        <span className={`level level-${level}`}>{level.toUpperCase()}</span>
        <code>{assessment.scenario}</code>
      </div>
      {assessment.summary && <p className="summary">{assessment.summary}</p>}

      {!!effects.length && (
        <>
          <h4>Cascade effects</h4>
          <table className="effects">
            <thead>
              <tr><th>node</th><th>order</th><th>P</th><th>impact</th></tr>
            </thead>
            <tbody>
              {effects.map((ef) => (
                <tr key={ef.node}>
                  <td className="mono">{prettyNode(ef.node)}</td>
                  <td>{'→'.repeat(Math.max(0, ef.order - 1))} {ef.order}°</td>
                  <td>{(ef.probability * 100).toFixed(0)}%</td>
                  <td>{ef.mean_impact.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {!!(assessment.hypotheses || []).length && (
        <>
          <h4>Hypotheses ({assessment.hypotheses.length})</h4>
          <ul className="hyp-list">
            {assessment.hypotheses.slice(0, 4).map((h) => (
              <li key={h.id}>
                <b className="domain">{h.domain}</b> {h.claim}
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}

function prettyNode(nodeId) {
  if (!nodeId) return '?'
  if (nodeId.startsWith('ent:')) return nodeId.slice(4)
  if (nodeId.startsWith('reg:')) return nodeId.slice(4)
  if (nodeId.startsWith('evt')) return `event ${nodeId.slice(4, 11)}`
  return nodeId
}
