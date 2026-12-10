// Small shared pieces: formatting, hooks, and a few controls.

import { useEffect, useRef, useState, type ReactNode } from 'react'

const nf = new Intl.NumberFormat('en-US')
export const fmtInt = (n: number | null | undefined) => (n === null || n === undefined ? '–' : nf.format(n))
export const fmt1 = (n: number) => n.toFixed(1)
export function pct(part: number, whole: number): string {
  if (!whole) return '–'
  const v = (100 * part) / whole
  // never round a partial share to 0% or 100%: 797 of 800 is 99.6%, not 100%
  const digits = (part > 0 && v < 10) || (part < whole && v >= 99.5) ? 1 : 0
  return `${(part < whole ? Math.min(v, 99.9) : v).toFixed(digits)}%`
}

export function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let v = n / 1024
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[i]}`
}

export function fmtDuration(seconds: number): string {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`
  const m = Math.round(seconds / 60)
  if (m < 90) return `${m} min`
  const h = Math.floor(m / 60)
  return `${h} h ${m % 60} min`
}

export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return '–'
  const d = new Date(iso)
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}

export function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

/** Call fn now and every `ms` while `active`; the latest fn is always used. */
export function usePoll(fn: () => void, ms: number, active: boolean) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    if (!active) return
    ref.current()
    const t = setInterval(() => ref.current(), ms)
    return () => clearInterval(t)
  }, [ms, active])
}

export function Segmented<T extends string>({ value, options, onChange, label, small }: {
  value: T
  options: { value: T; label: string; title?: string }[]
  onChange: (v: T) => void
  label: string
  small?: boolean
}) {
  return (
    <div className={`segmented${small ? ' small' : ''}`} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value}
                title={o.title} className={value === o.value ? 'on' : ''} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Progress({ value, label }: { value: number | null; label: string }) {
  const v = value === null ? null : Math.min(Math.max(value, 0), 1)
  return (
    <div className="progress" role="progressbar" aria-label={label}
         aria-valuemin={0} aria-valuemax={100} aria-valuenow={v === null ? undefined : Math.round(v * 100)}>
      <span style={{ width: v === null ? '30%' : `${v * 100}%` }} className={v === null ? 'indeterminate' : ''} />
    </div>
  )
}

const STATUS_TEXT: Record<string, string> = {
  queued: 'Waiting to start', running: 'Running', processing: 'Reading files', done: 'Finished',
  ready: 'Ready to review', failed: 'Failed', cancelled: 'Cancelled', cached: 'Reused',
  awaiting_files: 'Uploading', uploaded: 'Uploaded',
}
const STATUS_KIND: Record<string, string> = {
  queued: 'busy', running: 'busy', processing: 'busy', awaiting_files: 'busy', uploaded: 'busy',
  done: 'good', ready: 'good', cached: 'good', failed: 'critical', cancelled: 'muted',
}

/** Status with an icon and a word, so state is never carried by color alone. */
export function Status({ status, children }: { status: string; children?: ReactNode }) {
  const kind = STATUS_KIND[status] ?? 'muted'
  const icon = { busy: '◌', good: '✓', critical: '!', muted: '–' }[kind]
  return (
    <span className={`status ${kind}`}>
      <span className="status-icon" aria-hidden="true">{icon}</span>
      {children ?? STATUS_TEXT[status] ?? status}
    </span>
  )
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <button type="button" className="link-button" onClick={async () => {
      await navigator.clipboard.writeText(text)
      setDone(true)
      setTimeout(() => setDone(false), 1500)
    }}>{done ? 'Copied' : label}</button>
  )
}

export function ErrorNote({ error }: { error: string | null | undefined }) {
  if (!error) return null
  return <p className="error-note" role="alert">{error}</p>
}
