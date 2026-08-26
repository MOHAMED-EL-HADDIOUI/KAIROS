// Live event feed — reverse-chronological, severity-tinted, clickable.
function sevClass(sev) {
  if (sev >= 0.75) return 'sev-critical'
  if (sev >= 0.55) return 'sev-warning'
  if (sev >= 0.3) return 'sev-elevated'
  return ''
}

export default function EventFeed({ events = [], onSelect, selectedId }) {
  if (!events.length) return <div className="empty">No events yet — waiting on the feed…</div>
  return (
    <ul className="feed">
      {events.map((e) => (
        <li
          key={e.id}
          className={`feed-item ${sevClass(e.severity)} ${e.id === selectedId ? 'selected' : ''}`}
          onClick={() => onSelect && onSelect(e)}
        >
          <div className="feed-head">
            <span className="source">{e.source}</span>
            <span className="region">{e.geo?.region || '—'}</span>
            <span className="severity" title={`severity ${e.severity}`}>
              {(e.severity ?? 0).toFixed(2)}
            </span>
          </div>
          <div className="feed-title">{e.title || '(untitled)'}</div>
        </li>
      ))}
    </ul>
  )
}
