// Typed access to the vendorlib API (mirrors vendorlib/api/schemas.py).

export const API = '/api/v1'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function detailMessage(body: unknown, status: number): string {
  const d = (body as { detail?: unknown } | null)?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d) && d.length) {
    return d.map((e: { loc?: unknown[]; msg?: string }) => `${(e.loc ?? []).slice(1).join('.')}: ${e.msg}`).join('; ')
  }
  return `request failed (HTTP ${status})`
}

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const { json, ...rest } = init ?? {}
  const res = await fetch(API + path, {
    ...rest,
    headers: json !== undefined ? { 'Content-Type': 'application/json', ...rest.headers } : rest.headers,
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  })
  if (!res.ok) {
    let body: unknown = null
    try { body = await res.json() } catch { /* not JSON */ }
    throw new ApiError(res.status, detailMessage(body, res.status))
  }
  if (res.status === 204) return undefined as T
  const type = res.headers.get('content-type') ?? ''
  return (type.includes('json') ? res.json() : res.text()) as Promise<T>
}

export function errorText(e: unknown): string {
  if (e instanceof DOMException && e.name === 'AbortError') return ''
  return e instanceof Error ? e.message : String(e)
}

// ---- library ---------------------------------------------------------------

export type VendorMode = 'any' | 'all' | 'only'

export interface Filters {
  vendors: string[]
  vendor_mode: VendorMode
  mw_min: number | null
  mw_max: number | null
  logp_min: number | null
  logp_max: number | null
  exclude: string[]
  require: string[]
}

export const emptyFilters: Filters = {
  vendors: [], vendor_mode: 'any', mw_min: null, mw_max: null, logp_min: null, logp_max: null,
  exclude: [], require: [],
}

export function filterParams(f: Filters, extra: Record<string, string | number | boolean | undefined> = {}) {
  const p = new URLSearchParams()
  if (f.vendors.length) {
    p.set('vendors', f.vendors.join(','))
    p.set('vendor_mode', f.vendor_mode)
  }
  for (const k of ['mw_min', 'mw_max', 'logp_min', 'logp_max'] as const) {
    if (f[k] !== null) p.set(k, String(f[k]))
  }
  if (f.exclude.length) p.set('exclude', f.exclude.join(','))
  if (f.require.length) p.set('require', f.require.join(','))
  for (const [k, v] of Object.entries(extra)) {
    if (v !== undefined && v !== false) p.set(k, String(v))
  }
  return p
}

export interface LibrarySlot {
  slot: 'full' | 'subset'
  available: boolean
  run_id?: string
  published_at?: string
  molecules?: number
  clusters?: number
  vendors?: string[]
}

export interface FilterDef {
  name: string
  kind: 'pains' | 'halogen' | 'smarts'
  definition: string | null
  n_flagged: number
}

export interface Molecule {
  id: number
  smiles: string
  vendors: string[]
  n_vendors: number
  cluster_id: number
  is_centroid: boolean
  n_merged: number
  merged_smiles: string[]
  mw: number
  logp: number
  halogens: Record<string, number>
  pains: boolean
  pains_name: string | null
  flags: Record<string, boolean>
}

export interface MoleculeDetail extends Molecule {
  merged_members: { smiles: string; vendors: string[] }[]
}

export interface Page { items: Molecule[]; next_after_id: number | null }
export interface Count { n: number; n_centroids: number }

export interface Cluster {
  cluster_id: number
  centroid_id: number
  n_molecules: number
  n_before_collapse: number
  members: Molecule[]
}

export interface Axis { min: number; max: number; step: number }
export interface Histogram { mw: Axis; logp: Axis; counts: number[][]; total: number }

export function depictUrl(smiles: string, w = 240, h = 180) {
  return `${API}/depict.svg?${new URLSearchParams({ smiles, w: String(w), h: String(h) })}`
}

export function depictSmartsUrl(smarts: string, w = 160, h = 110) {
  return `${API}/depict.svg?${new URLSearchParams({ smarts, w: String(w), h: String(h) })}`
}

// ---- jobs, runs, vendors, uploads -------------------------------------------

export interface Job {
  job_id: string
  kind: 'smarts' | 'upload'
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: number | null
  message: string | null
  result: Record<string, any> | null
  error: string | null
  created_at: string | null
  finished_at: string | null
}

export interface Stage {
  stage: string
  key: string | null
  status: 'running' | 'cached' | 'done' | 'failed' | 'cancelled'
  progress: number | null
  message: string | null
  started_at: string | null
  finished_at: string | null
}

export interface Run {
  run_id: string
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  created_at: string | null
  started_at: string | null
  finished_at: string | null
  options: { force?: string[]; until?: string | null; subset?: number | null } | null
  error: string | null
  stages: Stage[]
}

export interface Vendor {
  name: string
  format: 'sdf' | 'table'
  files: string[]
  delimiter: string
  header: boolean
  smiles_column: number | string
  enabled: boolean
  resolved_files: string[]
  total_bytes: number
  last_build: { n_records: number; n_valid: number; n_unique: number; n_final: number } | null
}

export interface Detection {
  container: 'plain' | 'gzip' | 'xlsx'
  format: 'sdf' | 'table'
  encoding: string | null
  delimiter: 'tab' | 'comma' | 'semicolon' | 'pipe' | 'whitespace' | null
  header?: boolean
  smiles_column?: number
  columns?: string[]
  column_rates?: number[]
  sheet?: string
  sheets?: string[]
  warnings: string[]
}

export interface ReviewRow {
  source: string
  input: string
  smiles: string | null
  action: string | null
  reject: string | null
}

export interface Review {
  n: number
  ok: number
  rejected: number
  clean_actions: Record<string, number>
  reject_reasons: Record<string, number>
  rows: ReviewRow[]
  reject_examples: ReviewRow[]
  warnings: string[]
}

export interface UploadFileResult {
  input: string
  archive: string | null
  size: number
  overrides: Record<string, unknown>
  detection: Detection | null
  error: string | null
  canonical?: string
  n_records?: number
  n_empty_smiles?: number
  format?: 'sdf' | 'table'
  review?: Review
}

export interface Upload {
  upload_id: string
  created_at: string
  updated_at: string
  vendor: string
  new_vendor: boolean
  status: 'awaiting_files' | 'uploaded' | 'queued' | 'processing' | 'ready' | 'failed'
  source: { type: 'file' | 'url'; url?: string; files: { name: string; original_name: string; size: number; received: boolean }[] }
  version: number
  overrides: Record<string, Record<string, unknown>>
  files: UploadFileResult[]
  format: 'sdf' | 'table' | 'mixed' | null
  n_records: number | null
  error: string | null
  applied: { at: string; version: number; vendor: string; replaced: Record<string, unknown> | null } | null
  job: Job | null
  used_by: string[]
}

export interface PlanStage { stage: string; key: string; cached: boolean; published: boolean; last_seconds: number | null }

export interface Plan {
  stages: PlanStage[]
  up_to_date: boolean
  publish_only: boolean
  to_run: string[]
  vendors_to_ingest: string[]
  gpu: boolean
  estimated_seconds: number
  unknown_duration: string[]
  active_runs: string[]
}

/** PUT a file as the raw request body, reporting upload progress (fetch can't). */
export function putFile(uploadId: string, name: string, file: File, onProgress: (sent: number) => void,
                        signal?: AbortSignal): Promise<Upload> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('PUT', `${API}/uploads/${uploadId}/files/${encodeURIComponent(name)}`)
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.upload.onprogress = (e) => onProgress(e.loaded)
    xhr.onload = () => {
      let body: unknown = null
      try { body = JSON.parse(xhr.responseText) } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as Upload)
      else reject(new ApiError(xhr.status, detailMessage(body, xhr.status)))
    }
    xhr.onerror = () => reject(new ApiError(0, 'the connection to the server was lost during the upload'))
    xhr.onabort = () => reject(new DOMException('aborted', 'AbortError'))
    signal?.addEventListener('abort', () => xhr.abort())
    xhr.send(file)
  })
}
