import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  API, api, depictSmartsUrl, depictUrl, errorText, filterParams,
  type Count, type FilterDef, type Filters, type Histogram, type Job, type LibrarySlot, type Molecule, type Page,
  type VendorMode,
} from './api'
import { RING_FLAG, flagName } from './labels'
import MoleculeDrawer from './MoleculeDrawer'
import SpaceMap, { type Range } from './SpaceMap'
import { ErrorNote, Progress, Segmented, fmt1, fmtBytes, fmtInt, fmtTime, useDebounced, usePoll } from './ui'

type FlagMode = 'allow' | 'exclude' | 'require'
interface SmartsRow { id: number; pattern: string; mode: 'exclude' | 'require'; valid: boolean | null }
type RangeText = Record<keyof Range, string>

const PAGE = 48
const CSV_BYTES_PER_ROW = 121 // measured on the full build
const EXCEL_ROWS = 1_048_575
const emptyRange: RangeText = { mw_min: '', mw_max: '', logp_min: '', logp_max: '' }
const FLAG_OPTIONS: { value: FlagMode; label: string }[] = [
  { value: 'allow', label: 'Allow' }, { value: 'exclude', label: 'Exclude' }, { value: 'require', label: 'Require' },
]
type RingMode = 'any' | 'ring' | 'acyclic'
const RING_OPTIONS: { value: RingMode; label: string }[] = [
  { value: 'any', label: 'Any' }, { value: 'ring', label: 'At least one ring' }, { value: 'acyclic', label: 'No rings' },
]
const RING_FLAG_MODE: Record<RingMode, FlagMode> = { any: 'allow', ring: 'require', acyclic: 'exclude' }

function parseNum(s: string): number | null {
  if (s.trim() === '') return null
  const v = Number(s)
  return Number.isFinite(v) ? v : NaN
}

export default function Browse({ library, slots, slot, onSlot }: {
  library: LibrarySlot
  slots: LibrarySlot[]
  slot: 'full' | 'subset'
  onSlot: (s: 'full' | 'subset') => void
}) {
  const subset = slot === 'subset'
  const [defs, setDefs] = useState<FilterDef[]>([])
  const [hist, setHist] = useState<Histogram | null>(null)
  const [range, setRange] = useState<RangeText>(emptyRange)
  const [flags, setFlags] = useState<Record<string, FlagMode>>({})
  const [vendors, setVendors] = useState<string[]>([])
  const [vendorMode, setVendorMode] = useState<VendorMode>('any')
  const [smarts, setSmarts] = useState<SmartsRow[]>([])
  const [showAll, setShowAll] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [openId, setOpenId] = useState<number | null>(null)

  useEffect(() => {
    const q = subset ? '?subset=true' : ''
    api<FilterDef[]>(`/filters${q}`).then(setDefs).catch((e) => setError(errorText(e)))
    api<Histogram>(`/histogram${q}`).then(setHist).catch(() => setHist(null))
  }, [subset])

  const parsed = useMemo(
    () => Object.fromEntries(Object.entries(range).map(([k, v]) => [k, parseNum(v)])) as Record<keyof Range, number | null>,
    [range])
  const filters: Filters = useMemo(() => {
    const ok = (v: number | null) => (v === null || Number.isNaN(v) ? null : v)
    return {
      vendors, vendor_mode: vendorMode,
      mw_min: ok(parsed.mw_min), mw_max: ok(parsed.mw_max), logp_min: ok(parsed.logp_min), logp_max: ok(parsed.logp_max),
      exclude: Object.keys(flags).filter((k) => flags[k] === 'exclude').sort(),
      require: Object.keys(flags).filter((k) => flags[k] === 'require').sort(),
    }
  }, [parsed, flags, vendors, vendorMode])
  const live = useDebounced(filters, 350)
  const liveKey = JSON.stringify(live)

  // ---- SMARTS scan job ------------------------------------------------
  const typedSmarts = smarts.filter((r) => r.pattern.trim())
  const validSmarts = typedSmarts.filter((r) => r.valid)
  const smartsReady = typedSmarts.length > 0 && validSmarts.length === typedSmarts.length
  const smartsKey = JSON.stringify(validSmarts.map(({ pattern, mode }) => ({ pattern: pattern.trim(), mode })))
  const scanKey = JSON.stringify([liveKey, smartsKey, subset])
  const [job, setJob] = useState<Job | null>(null)
  const [jobKey, setJobKey] = useState<string | null>(null)
  const [jobError, setJobError] = useState<string | null>(null)
  const jobActive = job !== null && (job.status === 'queued' || job.status === 'running')
  usePoll(() => {
    if (job) api<Job>(`/jobs/${job.job_id}`).then(setJob).catch((e) => setJobError(errorText(e)))
  }, 1000, jobActive)
  const jobFresh = job?.status === 'done' && jobKey === scanKey
  const needsScan = typedSmarts.length > 0 && !jobFresh

  async function runScan() {
    setJobError(null)
    try {
      const { vendors: v, vendor_mode, mw_min, mw_max, logp_min, logp_max, exclude, require } = live
      const j = await api<Job>('/queries', {
        method: 'POST',
        json: { subset, filters: { vendors: v, vendor_mode, mw_min, mw_max, logp_min, logp_max, exclude, require },
                smarts: JSON.parse(smartsKey) },
      })
      setJob(j)
      setJobKey(scanKey)
    } catch (e) {
      setJobError(errorText(e))
    }
  }
  async function cancelScan() {
    if (job) await api(`/jobs/${job.job_id}/cancel`, { method: 'POST' }).catch(() => undefined)
  }

  // ---- count ----------------------------------------------------------
  const [count, setCount] = useState<Count | null>(null)
  const [countError, setCountError] = useState<string | null>(null)
  useEffect(() => {
    const ctrl = new AbortController()
    setCount(null)
    setCountError(null)
    api<Count>(`/molecules/count?${filterParams(live, { subset })}`, { signal: ctrl.signal })
      .then(setCount)
      .catch((e) => { if (!ctrl.signal.aborted) setCountError(errorText(e)) })
    return () => ctrl.abort()
  }, [liveKey, subset])

  const shown: Count | null = jobFresh && job?.result
    ? { n: job.result.n_matched, n_centroids: job.result.n_centroids }
    : count

  // ---- preview page ---------------------------------------------------
  const [items, setItems] = useState<Molecule[]>([])
  const [next, setNext] = useState<number | null>(null)
  const [loading, setLoading] = useState(false)
  const [pageError, setPageError] = useState<string | null>(null)
  const resultJob = jobFresh && job ? job.job_id : null  // stable while a scan is polled
  const pagePath = useCallback((after: number) => {
    if (resultJob) {
      const p = new URLSearchParams({ after_id: String(after), limit: String(PAGE), centroids: String(!showAll) })
      return `/queries/${resultJob}/molecules?${p}`
    }
    return `/molecules?${filterParams(live, { subset, centroids_only: !showAll, after_id: after, limit: PAGE })}`
  }, [resultJob, live, subset, showAll])

  useEffect(() => {
    const ctrl = new AbortController()
    setLoading(true)
    setPageError(null)
    api<Page>(pagePath(0), { signal: ctrl.signal })
      .then((p) => { setItems(p.items); setNext(p.next_after_id) })
      .catch((e) => { if (!ctrl.signal.aborted) { setItems([]); setNext(null); setPageError(errorText(e)) } })
      .finally(() => { if (!ctrl.signal.aborted) setLoading(false) })
    return () => ctrl.abort()
  }, [pagePath])

  async function loadMore() {
    if (next === null) return
    setLoading(true)
    try {
      const p = await api<Page>(pagePath(next))
      setItems((old) => [...old, ...p.items])
      setNext(p.next_after_id)
    } catch (e) {
      setPageError(errorText(e))
    } finally {
      setLoading(false)
    }
  }

  // ---- downloads --------------------------------------------------------
  const download = (reps: boolean) => resultJob
    ? `${API}/queries/${resultJob}/export.csv?centroids=${reps}`
    : `${API}/molecules/export.csv?${filterParams(live, { subset, centroids_only: reps })}`

  const pains = defs.filter((d) => d.kind === 'pains')
  const ringDef = defs.find((d) => d.kind === 'smarts' && d.name === RING_FLAG)
  const custom = defs.filter((d) => d.kind === 'smarts' && d.name !== RING_FLAG)
  const halogens = defs.filter((d) => d.kind === 'halogen')
  const ringMode: RingMode = flags[RING_FLAG] === 'require' ? 'ring' : flags[RING_FLAG] === 'exclude' ? 'acyclic' : 'any'
  const libVendors = library.vendors ?? []
  const subsetSlot = slots.find((s) => s.slot === 'subset')
  const rangeSet = Object.values(range).some((v) => v.trim() !== '')
  const anyFilter = rangeSet || Object.values(flags).some((m) => m !== 'allow') || vendors.length > 0 || smarts.length > 0

  function setFlag(name: string, mode: FlagMode) {
    setFlags((f) => ({ ...f, [name]: mode }))
  }
  function resetAll() {
    setRange(emptyRange)
    setFlags({})
    setVendors([])
    setSmarts([])
  }
  const fromMap = (r: Range) => setRange({
    mw_min: r.mw_min === null ? '' : String(r.mw_min), mw_max: r.mw_max === null ? '' : String(r.mw_max),
    logp_min: r.logp_min === null ? '' : String(r.logp_min), logp_max: r.logp_max === null ? '' : String(r.logp_max),
  })

  const flagRow = (d: FilterDef) => (
    <div className="flag-row" key={d.name}>
      <span className="flag-name" title={d.kind === 'smarts' ? `SMARTS ${d.definition}` : undefined}>{flagName(d.name)}</span>
      <span className="flag-n">{fmtInt(d.n_flagged)}</span>
      <Segmented small label={`${flagName(d.name)} filter`} value={flags[d.name] ?? 'allow'} options={FLAG_OPTIONS}
                 onChange={(m) => setFlag(d.name, m)} />
    </div>
  )

  return (
    <main className="browse">
      <aside className="filters" aria-label="Filters">
        <div className="library-line">
          {subsetSlot?.available ? (
            <Segmented label="Library" value={slot} onChange={onSlot} options={[
              { value: 'full', label: 'Full library' }, { value: 'subset', label: 'Test build' },
            ]} />
          ) : <strong>Full library</strong>}
          <p className="hint">
            {fmtInt(library.molecules)} molecules in {fmtInt(library.clusters)} clusters, built {fmtTime(library.published_at)}
          </p>
        </div>

        <section className="filter-block" aria-labelledby="h-space">
          <h2 id="h-space">Molecular weight and logP</h2>
          {hist ? <SpaceMap hist={hist} range={parsed} onChange={fromMap} /> : <div className="spacemap-wait">Mapping the library…</div>}
          <p className="hint">Drag across the map, or type the limits.</p>
          <div className="range-grid">
            <RangeInput label="MW from" value={range.mw_min} unit="Da" onChange={(v) => setRange({ ...range, mw_min: v })} />
            <RangeInput label="to" value={range.mw_max} unit="Da" onChange={(v) => setRange({ ...range, mw_max: v })} />
            <RangeInput label="logP from" value={range.logp_min} onChange={(v) => setRange({ ...range, logp_min: v })} />
            <RangeInput label="to" value={range.logp_max} onChange={(v) => setRange({ ...range, logp_max: v })} />
          </div>
          {rangeSet && <button type="button" className="link-button" onClick={() => setRange(emptyRange)}>Clear the range</button>}
        </section>

        <section className="filter-block" aria-labelledby="h-rings">
          <h2 id="h-rings">Rings</h2>
          {ringDef ? (
            <>
              <Segmented label="Ring filter" value={ringMode} options={RING_OPTIONS}
                         onChange={(m) => setFlag(RING_FLAG, RING_FLAG_MODE[m])} />
              <p className="hint">
                {fmtInt(ringDef.n_flagged)} molecules in the library have a ring
                and {fmtInt(Math.max((library.molecules ?? 0) - ringDef.n_flagged, 0))} are acyclic.
              </p>
            </>
          ) : (
            <p className="hint">This build has no ring flag. Rebuild with the <code>ring</code> row in filter.csv to filter by rings.</p>
          )}
        </section>

        <section className="filter-block" aria-labelledby="h-flags">
          <h2 id="h-flags">Unwanted structures</h2>
          <p className="hint">Numbers are molecules flagged in the whole library.</p>
          <div className="flag-list">
            {pains.map(flagRow)}
            {custom.map(flagRow)}
          </div>
          {halogens.length > 0 && (
            <>
              <h3>Halogens</h3>
              <div className="flag-list">{halogens.map(flagRow)}</div>
            </>
          )}
        </section>

        <section className="filter-block" aria-labelledby="h-smarts">
          <h2 id="h-smarts">Your own substructures</h2>
          <p className="hint">SMARTS patterns, checked against each molecule that passes the other filters.</p>
          {smarts.map((r) => (
            <SmartsEditor key={r.id} row={r}
                          onChange={(patch) => setSmarts((rows) => rows.map((x) => (x.id === r.id ? { ...x, ...patch } : x)))}
                          onRemove={() => setSmarts((rows) => rows.filter((x) => x.id !== r.id))} />
          ))}
          {smarts.length < 10 && (
            <button type="button" className="button quiet" onClick={() => setSmarts((rows) => [
              ...rows, { id: Date.now(), pattern: '', mode: 'exclude', valid: null }])}>
              Add a SMARTS pattern
            </button>
          )}
        </section>

        {libVendors.length > 1 && (
          <section className="filter-block" aria-labelledby="h-vendors">
            <h2 id="h-vendors">Vendors</h2>
            <div className="checks">
              {libVendors.map((v) => (
                <label key={v}>
                  <input type="checkbox" checked={vendors.includes(v)}
                         onChange={(e) => setVendors((cur) => e.target.checked ? [...cur, v] : cur.filter((x) => x !== v))} />
                  {v}
                </label>
              ))}
            </div>
            {vendors.length > 0 && (
              <Segmented small label="Vendor rule" value={vendorMode} onChange={setVendorMode} options={[
                { value: 'any', label: 'Any of these', title: 'Sold by at least one of the checked vendors' },
                { value: 'all', label: 'All of these', title: 'Sold by every checked vendor' },
                { value: 'only', label: 'Only these', title: 'Not sold by any vendor that is not checked' },
              ]} />
            )}
          </section>
        )}
        {anyFilter && <button type="button" className="button quiet" onClick={resetAll}>Reset all filters</button>}
      </aside>

      <section className="results" aria-labelledby="h-results" aria-busy={loading}>
        <h1 id="h-results" className="count">
          {shown ? (
            <><span className="count-n">{fmtInt(shown.n)}</span> of {fmtInt(library.molecules)} molecules match</>
          ) : countError ? 'Count unavailable' : <span className="count-wait">Counting…</span>}
        </h1>
        <ErrorNote error={countError || error} />
        {shown && (
          <p className="count-sub">
            {fmtInt(shown.n_centroids)} of them represent their cluster of similar structures.
            {needsScan && ' This is before your substructure patterns are applied.'}
          </p>
        )}

        {typedSmarts.length > 0 && (
          <div className="scan" role="status">
            {jobActive && job ? (
              <>
                <p>Checking substructures. {job.message}</p>
                <Progress value={job.progress} label="Substructure search progress" />
                <button type="button" className="button quiet" onClick={cancelScan}>Cancel the search</button>
              </>
            ) : jobFresh && job?.result ? (
              <p>
                Your substructure patterns are applied: {fmtInt(job.result.n_matched)} of the{' '}
                {fmtInt(job.result.n_candidates)} molecules that pass the other filters remain.
              </p>
            ) : (
              <>
                <p>
                  {job?.status === 'failed' ? `The search failed: ${job.error}` :
                   job?.status === 'cancelled' ? 'The search was cancelled.' :
                   job?.status === 'done' ? 'Filters changed since the last search.' :
                   'Apply your patterns to the molecules above.'}
                  {count && ` It checks ${fmtInt(count.n)} structures${count.n > 2_000_000 ? ', which takes a minute or two' : ''}.`}
                </p>
                <button type="button" className="button primary" onClick={runScan} disabled={!smartsReady || !count}>
                  Run the substructure search
                </button>
                {typedSmarts.some((r) => r.valid === false) && <p className="hint">Fix or remove the invalid pattern first.</p>}
              </>
            )}
            <ErrorNote error={jobError} />
          </div>
        )}

        <div className="result-actions">
          <Segmented label="Molecules to show" value={showAll ? 'all' : 'reps'}
                     onChange={(v) => setShowAll(v === 'all')} options={[
                       { value: 'reps', label: 'Cluster representatives' }, { value: 'all', label: 'All matches' },
                     ]} />
          {shown && shown.n > 0 && !needsScan && (
            <div className="downloads">
              <a className="button primary" href={download(false)} download>
                Download all {fmtInt(shown.n)} as CSV
              </a>
              <a className="button" href={download(true)} download>
                Download {fmtInt(shown.n_centroids)} representatives
              </a>
              <p className="hint">
                About {fmtBytes(shown.n * CSV_BYTES_PER_ROW)} for all matches.
                {shown.n > EXCEL_ROWS && ' Excel opens only the first 1,048,576 rows.'}
              </p>
            </div>
          )}
          {needsScan && shown && shown.n > 0 && (
            <p className="hint">Run the substructure search to download molecules with your patterns applied.</p>
          )}
        </div>

        <ErrorNote error={pageError} />
        {items.length > 0 ? (
          <ul className="sheet" aria-label="Preview of matching molecules">
            {items.map((m) => <MoleculeCard key={m.id} m={m} showRep={showAll} onOpen={setOpenId} />)}
          </ul>
        ) : !loading && !pageError && (
          <div className="empty-results">
            <p>No molecules match.</p>
            <p className="hint">Widen the weight or logP range, or allow some of the excluded structures.</p>
          </div>
        )}
        <div className="more">
          {next !== null && (
            <button type="button" className="button" onClick={loadMore} disabled={loading}>
              {loading ? 'Loading…' : `Show ${PAGE} more`}
            </button>
          )}
          {items.length > 0 && shown && (
            <p className="hint">Showing {fmtInt(items.length)} of {fmtInt(showAll ? shown.n : shown.n_centroids)}. Download the CSV for the full set.</p>
          )}
        </div>
      </section>
      {openId !== null && (
        <MoleculeDrawer id={openId} subset={subset}
                        onClose={() => setOpenId(null)} onOpen={setOpenId} />
      )}
    </main>
  )
}

function RangeInput({ label, value, unit, onChange }: {
  label: string
  value: string
  unit?: string
  onChange: (v: string) => void
}) {
  const bad = parseNum(value) !== null && Number.isNaN(parseNum(value))
  return (
    <label className="range-input">
      <span>{label}</span>
      <input type="text" inputMode="decimal" value={value} aria-invalid={bad || undefined} placeholder="any"
             onChange={(e) => onChange(e.target.value)} />
      {unit && <span className="unit">{unit}</span>}
    </label>
  )
}

function SmartsEditor({ row, onChange, onRemove }: {
  row: SmartsRow
  onChange: (patch: Partial<SmartsRow>) => void
  onRemove: () => void
}) {
  const pattern = useDebounced(row.pattern.trim(), 300)
  useEffect(() => {
    if (!pattern) {
      onChange({ valid: null })
      return
    }
    const ctrl = new AbortController()
    api<{ valid: boolean }>(`/smarts/validate?${new URLSearchParams({ smarts: pattern })}`, { signal: ctrl.signal })
      .then((r) => onChange({ valid: r.valid }))
      .catch(() => undefined)
    return () => ctrl.abort()
  }, [pattern])
  const checked = pattern === row.pattern.trim()

  return (
    <div className="smarts-row">
      <div className="smarts-line">
        <input className="mono" type="text" value={row.pattern} placeholder="e.g. [N+](=O)[O-]" spellCheck={false}
               aria-label="SMARTS pattern" aria-invalid={(checked && row.valid === false) || undefined}
               onChange={(e) => onChange({ pattern: e.target.value, valid: null })} />
        <button type="button" className="link-button" onClick={onRemove} aria-label="Remove this pattern">Remove</button>
      </div>
      <div className="smarts-line">
        <Segmented small label="Pattern rule" value={row.mode} onChange={(mode) => onChange({ mode })} options={[
          { value: 'exclude', label: 'Exclude matches' }, { value: 'require', label: 'Keep only matches' },
        ]} />
        {checked && row.valid && (
          <img className="smarts-thumb" src={depictSmartsUrl(pattern)} alt={`Query structure ${pattern}`} width={160} height={110} />
        )}
      </div>
      {checked && row.valid === false && <p className="field-error">This is not a valid SMARTS pattern.</p>}
    </div>
  )
}

function MoleculeCard({ m, showRep, onOpen }: { m: Molecule; showRep: boolean; onOpen: (id: number) => void }) {
  const flagged = Object.entries(m.flags).filter(([k, v]) => v && k !== RING_FLAG).map(([k]) => flagName(k))
  return (
    <li className="mol">
      <button type="button" className="mol-hit" onClick={() => onOpen(m.id)} aria-label={`Details for ${m.smiles}`}>
        <img src={depictUrl(m.smiles)} alt="" loading="lazy" width={240} height={180} />
      </button>
      <p className="smiles" title={m.smiles}>{m.smiles}</p>
      <p className="mol-props">
        <span>MW {fmt1(m.mw)}</span>
        <span>logP {m.logp.toFixed(1)}</span>
        {showRep && m.is_centroid && <span>Representative</span>}
      </p>
      <p className="mol-vendors">{m.vendors.join(', ')}</p>
      {(m.pains || flagged.length > 0) && (
        <p className="badges">
          {m.pains && <span className="badge">PAINS {m.pains_name?.replace(/\(\d+\)$/, '').replace(/_/g, ' ')}</span>}
          {flagged.map((f) => <span key={f} className="badge">{f}</span>)}
        </p>
      )}
    </li>
  )
}
