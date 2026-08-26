// Thin API client + polling hook for the KAIROS FastAPI backend.
import { useEffect, useRef, useState } from 'react'

const BASE = import.meta.env.VITE_KAIROS_API || ''

export async function apiGet(path) {
  const res = await fetch(`${BASE}${path}`, { headers: { Accept: 'application/json' } })
  if (!res.ok) throw new Error(`${path} -> ${res.status}`)
  return res.json()
}

export async function apiPost(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
  })
  if (!res.ok) throw new Error(`${path} -> ${res.status}`)
  return res.json()
}

/** Poll a GET endpoint on an interval; keeps last good data on failures. */
export function usePolling(path, intervalMs = 5000) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(true)
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    let timer
    const tick = async () => {
      try {
        const d = await apiGet(path)
        if (alive.current) {
          setData(d)
          setError(null)
        }
      } catch (e) {
        if (alive.current) setError(e.message)
      } finally {
        if (alive.current) setLoading(false)
        timer = setTimeout(tick, intervalMs)
      }
    }
    tick()
    return () => {
      alive.current = false
      clearTimeout(timer)
    }
  }, [path, intervalMs])

  return { data, error, loading }
}

export function useHealth() {
  const { data, error } = usePolling('/health', 10000)
  return { online: !!data && !error, ...data }
}
