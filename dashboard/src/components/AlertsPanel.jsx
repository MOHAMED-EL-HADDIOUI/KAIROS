// Alert stream with acknowledge action.
import { apiPost } from '../api'

export default function AlertsPanel({ alerts = [], onAck }) {
  if (!alerts.length) return <div className="empty">No alerts — the world is calm.</div>
  return (
    <ul className="alerts">
      {alerts.map((a) => (
        <li key={a.id} className={`alert alert-${a.level} ${a.acknowledged ? 'acked' : ''}`}>
          <div className="alert-head">
            <span className={`level level-${a.level}`}>{a.level.toUpperCase()}</span>
            <span className="score">risk {Number(a.risk_score).toFixed(2)}</span>
            {a.region && <span className="region">{a.region}</span>}
            {!a.acknowledged && (
              <button
                className="ack"
                onClick={() =>
                  apiPost(`/alerts/${a.id}/ack`).then(onAck).catch(() => {})
                }
              >
                ack
              </button>
            )}
          </div>
          <div className="alert-title">{a.title}</div>
          {a.description && <div className="alert-desc">{a.description}</div>}
        </li>
      ))}
    </ul>
  )
}
