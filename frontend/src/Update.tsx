import { useCallback, useEffect, useId, useRef, useState, type DragEvent, type FormEvent } from 'react'
import {
  api, depictUrl, errorText, putFile,
  type Plan, type Run, type Upload, type UploadFileResult, type Vendor,
} from './api'
import { CLEAN_ACTIONS, DELIMITERS, REJECT_REASONS, stageName } from './labels'
import { ErrorNote, Progress, Segmented, Status, fmtBytes, fmtDuration, fmtInt, fmtTime, pct, usePoll } from './ui'

const NAME_RE = /^[A-Za-z][A-Za-z0-9_-]{0,39}$/
const NEW = '__new__'
const UPLOAD_ACTIVE = new Set(['queued', 'processing'])
const RUN_ACTIVE = new Set(['queued', 'running'])

const listText = (xs: string[]) =>
  xs.length <= 1 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`

export default function Update({ onPublished }: { onPublished: () => void }) {
  const [vendors, setVendors] = useState<Vendor[] | null>(null)
  const [uploads, setUploads] = useState<Upload[]>([])
  const [runs, setRuns] = useState<Run[]>([])
  const [plan, setPlan] = useState<Plan | null>(null)
  const [planError, setPlanError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [testBuild, setTestBuild] = useState(false)
  const [testSize, setTestSize] = useState(20000)
  const [confirmStart, setConfirmStart] = useState(false)
  const [confirmStop, setConfirmStop] = useState(false)
  const [log, setLog] = useState('')

  const fail = (e: unknown) => setError(errorText(e))
  const loadVendors = useCallback(() => { api<Vendor[]>('/vendors').then(setVendors).catch(fail) }, [])
  const loadUploads = useCallback(() => { api<Upload[]>('/uploads').then(setUploads).catch(fail) }, [])
  const loadRuns = useCallback(() => { api<Run[]>('/runs?limit=8').then(setRuns).catch(fail) }, [])
  const subset = testBuild ? testSize : null
  const loadPlan = useCallback(() => {
    api<Plan>(`/plan${subset ? `?subset=${subset}` : ''}`)
      .then((p) => { setPlan(p); setPlanError(null) })
      .catch((e) => { setPlan(null); setPlanError(errorText(e)) })
  }, [subset])

  useEffect(() => { loadVendors(); loadUploads(); loadRuns() }, [loadVendors, loadUploads, loadRuns])
  useEffect(loadPlan, [loadPlan])

  const activeRun = runs.find((r) => RUN_ACTIVE.has(r.status)) ?? null
  usePoll(loadRuns, 2000, activeRun !== null)
  usePoll(() => {
    if (activeRun) api<string>(`/runs/${activeRun.run_id}/log?tail=40`).then(setLog).catch(() => setLog(''))
  }, 3000, activeRun !== null)
  usePoll(loadUploads, 1500, uploads.some((u) => UPLOAD_ACTIVE.has(u.status)))

  // when a run ends, the library, the vendor counts and the plan have all changed
  const lastActive = useRef<string | null>(null)
  useEffect(() => {
    const id = activeRun?.run_id ?? null
    if (lastActive.current && !id) {
      onPublished()
      loadVendors()
      loadPlan()
      setConfirmStop(false)
    }
    lastActive.current = id
  }, [activeRun?.run_id, onPublished, loadVendors, loadPlan])

  const changed = () => { loadUploads(); loadVendors(); loadPlan() }

  async function startRun() {
    setError(null)
    try {
      await api<Run>('/runs', { method: 'POST', json: subset ? { subset } : {} })
      setConfirmStart(false)
      loadRuns()
    } catch (e) { fail(e) }
  }
  async function stopRun() {
    if (!activeRun) return
    try {
      await api(`/runs/${activeRun.run_id}/cancel`, { method: 'POST' })
      loadRuns()
    } catch (e) { fail(e) }
  }

  return (
    <main className="update">
      <div className="update-intro">
        <h1>Update the library</h1>
        <p>Replace a vendor’s files with a new release or add a vendor. Check how each file was read, apply it, then rebuild.</p>
      </div>
      <ErrorNote error={error} />

      <section aria-labelledby="h-vendors" className="panel">
        <h2 id="h-vendors">Vendors in the library</h2>
        {vendors && <VendorTable vendors={vendors} />}
      </section>

      <section aria-labelledby="h-add" className="panel step">
        <h2 id="h-add"><span className="step-n">1</span>Add vendor data</h2>
        {vendors && <AddData vendors={vendors} onCreated={loadUploads} />}
      </section>

      <section aria-labelledby="h-review" className="panel step">
        <h2 id="h-review"><span className="step-n">2</span>Check and apply</h2>
        {uploads.length === 0 ? (
          <p className="hint">Files you upload appear here with a sample of how they will be read.</p>
        ) : (
          <div className="uploads">
            {uploads.map((u) => <UploadPanel key={u.upload_id} u={u} onChange={changed} />)}
          </div>
        )}
      </section>

      <section aria-labelledby="h-rebuild" className="panel step">
        <h2 id="h-rebuild"><span className="step-n">3</span>Rebuild</h2>
        {activeRun ? (
          <RunProgress run={activeRun} log={log} confirmStop={confirmStop} setConfirmStop={setConfirmStop} onStop={stopRun} />
        ) : (
          <>
            <label className="check-line">
              <input type="checkbox" checked={testBuild} onChange={(e) => { setTestBuild(e.target.checked); setConfirmStart(false) }} />
              Test build with the first
              <input type="number" min={100} step={1000} value={testSize} disabled={!testBuild} aria-label="Records per vendor"
                     onChange={(e) => setTestSize(Math.max(100, Math.round(Number(e.target.value) || 0)))} />
              records of each vendor
            </label>
            {testBuild && <p className="hint">A test build publishes as the separate test library. The full library stays as it is.</p>}
            <ErrorNote error={planError} />
            {plan && <PlanSummary plan={plan} test={testBuild} />}
            {plan && !plan.up_to_date && (
              confirmStart ? (
                <div className="confirm" role="group" aria-label="Confirm rebuild">
                  <p>
                    {plan.gpu ? 'This uses the GPU' : 'This runs in the background'}
                    {plan.estimated_seconds > 120 ? ` for about ${fmtDuration(plan.estimated_seconds)}` : ''}.
                    You can leave this page; progress is kept on the server.
                  </p>
                  <button type="button" className="button primary" onClick={startRun}>
                    {testBuild ? 'Start the test build' : 'Start the rebuild'}
                  </button>
                  <button type="button" className="button quiet" onClick={() => setConfirmStart(false)}>Not now</button>
                </div>
              ) : (
                <button type="button" className="button primary" onClick={() => setConfirmStart(true)}>
                  {testBuild ? 'Start a test build' : 'Rebuild the library'}
                </button>
              )
            )}
          </>
        )}
      </section>

      {runs.length > 0 && (
        <section aria-labelledby="h-history" className="panel">
          <h2 id="h-history">Recent builds</h2>
          <RunHistory runs={runs} />
        </section>
      )}
    </main>
  )
}

// ---- vendors -------------------------------------------------------------------

function VendorTable({ vendors }: { vendors: Vendor[] }) {
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th scope="col">Vendor</th><th scope="col">Files</th><th scope="col" className="num">Size</th>
            <th scope="col" className="num">Records</th><th scope="col" className="num">Valid</th>
            <th scope="col" className="num">In library</th>
          </tr>
        </thead>
        <tbody>
          {vendors.map((v) => (
            <tr key={v.name}>
              <th scope="row">{v.name}{!v.enabled && <span className="muted"> (disabled)</span>}</th>
              <td>
                {v.resolved_files.length === 0 ? <span className="field-error">No files found</span> : (
                  <span title={v.resolved_files.join('\n')}>
                    {v.format === 'sdf' ? 'SDF' : 'Table'}: {v.resolved_files.length === 1
                      ? v.resolved_files[0].split('/').pop()
                      : `${v.resolved_files.length} files`}
                  </span>
                )}
              </td>
              <td className="num">{fmtBytes(v.total_bytes)}</td>
              <td className="num">{fmtInt(v.last_build?.n_records)}</td>
              <td className="num">{fmtInt(v.last_build?.n_valid)}</td>
              <td className="num">{v.last_build ? fmtInt(v.last_build.n_final) : <span className="muted">not built</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ---- step 1: add data ---------------------------------------------------------

function AddData({ vendors, onCreated }: { vendors: Vendor[]; onCreated: () => void }) {
  const [target, setTarget] = useState('')
  const [newName, setNewName] = useState('')
  const [source, setSource] = useState<'file' | 'url'>('file')
  const [files, setFiles] = useState<File[]>([])
  const [url, setUrl] = useState('')
  const [sending, setSending] = useState<{ sent: number; total: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [over, setOver] = useState(false)
  const abort = useRef<AbortController | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const id = useId()

  const isNew = target === NEW
  const vendor = isNew ? newName.trim() : target

  function addFiles(list: FileList | null) {
    // copy now: the input is cleared right after, which empties this FileList before React runs the updater
    const picked = list ? Array.from(list) : []
    setFiles((cur) => [...cur, ...picked.filter((f) => !cur.some((c) => c.name === f.name && c.size === f.size))])
  }
  function onDrop(e: DragEvent) {
    e.preventDefault()
    setOver(false)
    addFiles(e.dataTransfer.files)
  }

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    if (!vendor) return setError('Choose the vendor this data belongs to.')
    if (isNew && !NAME_RE.test(vendor)) {
      return setError('A vendor name starts with a letter and uses only letters, digits, - and _ (up to 40 characters).')
    }
    if (source === 'file' && files.length === 0) return setError('Choose at least one file.')
    if (source === 'file' && files.some((f) => f.size === 0)) return setError('One of the files is empty.')
    if (source === 'url' && !url.trim()) return setError('Paste a download link.')
    let rec: Upload | null = null
    try {
      rec = await api<Upload>('/uploads', {
        method: 'POST',
        json: source === 'url'
          ? { vendor, new_vendor: isNew, url: url.trim() }
          : { vendor, new_vendor: isNew, files: files.map((f) => ({ name: f.name, size: f.size })) },
      })
      onCreated()
      if (source === 'file') {
        const ctrl = new AbortController()
        abort.current = ctrl
        const total = files.reduce((a, f) => a + f.size, 0)
        let done = 0
        setSending({ sent: 0, total })
        for (const [k, f] of files.entries()) {
          await putFile(rec.upload_id, rec.source.files[k].name, f, (sent) => setSending({ sent: done + sent, total }), ctrl.signal)
          done += f.size
        }
      }
      setFiles([])
      setUrl('')
    } catch (err) {
      if (rec && source === 'file') await api(`/uploads/${rec.upload_id}`, { method: 'DELETE' }).catch(() => undefined)
      setError(errorText(err) || 'The upload was cancelled.')
    } finally {
      setSending(null)
      abort.current = null
      onCreated()
    }
  }

  return (
    <form className="add-data" onSubmit={submit} noValidate>
      <div className="field-row">
        <div className="field">
          <label htmlFor={`${id}-vendor`}>Vendor</label>
          <select id={`${id}-vendor`} value={target} onChange={(e) => setTarget(e.target.value)} disabled={!!sending}>
            <option value="" disabled>Choose a vendor</option>
            {vendors.map((v) => <option key={v.name} value={v.name}>{v.name}: replace its files</option>)}
            <option value={NEW}>A new vendor…</option>
          </select>
        </div>
        {isNew && (
          <label className="field">
            <span>New vendor name</span>
            <input type="text" value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="e.g. ChemDiv"
                   maxLength={40} disabled={!!sending} autoFocus />
          </label>
        )}
      </div>
      <Segmented label="Where the data comes from" value={source} onChange={setSource} options={[
        { value: 'file', label: 'Upload files' }, { value: 'url', label: 'Download from a link' },
      ]} />
      {source === 'file' ? (
        <div className={`dropzone${over ? ' over' : ''}`} onDragOver={(e) => { e.preventDefault(); setOver(true) }}
             onDragLeave={() => setOver(false)} onDrop={onDrop}>
          <p>Drop SDF, SMILES, CSV, TSV or Excel files here, plain or as .gz or .zip.</p>
          <input ref={input} type="file" multiple hidden onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} />
          <button type="button" className="button" onClick={() => input.current?.click()} disabled={!!sending}>Choose files</button>
          {files.length > 0 && (
            <ul className="file-list">
              {files.map((f) => (
                <li key={f.name + f.size}>
                  <span>{f.name}</span><span className="muted">{fmtBytes(f.size)}</span>
                  {!sending && (
                    <button type="button" className="link-button" onClick={() => setFiles((c) => c.filter((x) => x !== f))}>Remove</button>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <div className="field wide">
          <label htmlFor={`${id}-url`}>Download link</label>
          <input id={`${id}-url`} type="url" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://"
                 disabled={!!sending} spellCheck={false} aria-describedby={`${id}-url-hint`} />
          <span id={`${id}-url-hint`} className="hint">
            A direct link to the file. Links behind a login page don’t work; download those and upload the file.
          </span>
        </div>
      )}
      <ErrorNote error={error} />
      {sending ? (
        <div className="sending">
          <p>Uploading {fmtBytes(sending.sent)} of {fmtBytes(sending.total)}</p>
          <Progress value={sending.sent / Math.max(sending.total, 1)} label="Upload progress" />
          <button type="button" className="button quiet" onClick={() => abort.current?.abort()}>Cancel the upload</button>
        </div>
      ) : (
        <button type="submit" className="button primary">{source === 'file' ? 'Upload and check' : 'Download and check'}</button>
      )}
    </form>
  )
}

// ---- step 2: review --------------------------------------------------------------

function UploadPanel({ u, onChange }: { u: Upload; onChange: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirmDiscard, setConfirmDiscard] = useState(false)
  const processing = UPLOAD_ACTIVE.has(u.status)
  const applied = u.applied !== null && u.applied.version === u.version
  const [open, setOpen] = useState(!applied)
  const source = u.source.type === 'url' ? u.source.url ?? '' : u.source.files.map((f) => f.original_name).join(', ')

  async function act(fn: () => Promise<unknown>) {
    setBusy(true)
    setError(null)
    try {
      await fn()
      onChange()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const reprocess = (file: string, o: Record<string, unknown>) =>
    act(() => api(`/uploads/${u.upload_id}/process`, { method: 'POST', json: { overrides: { ...u.overrides, [file]: o } } }))

  const fmtName = u.format === 'sdf' ? 'SDF' : u.format === 'table' ? 'table' : u.format === 'mixed' ? 'mixed SDF and table' : ''
  return (
    <article className="upload" aria-label={`${u.vendor} upload`}>
      <header className="upload-head">
        <div>
          <h3>{u.new_vendor && !applied ? `New vendor ${u.vendor}` : u.vendor}</h3>
          <p className="hint source" title={source}>{u.source.type === 'url' ? 'From ' : ''}{source}</p>
        </div>
        <div className="upload-state">
          <Status status={applied ? 'done' : u.status}>{applied ? 'Applied' : undefined}</Status>
          <span className="hint">{fmtTime(u.created_at)}</span>
        </div>
      </header>

      {processing && u.job && (
        <div className="upload-progress">
          <p>{u.job.message ?? 'Starting'}</p>
          <Progress value={u.job.progress} label="Processing progress" />
        </div>
      )}
      {u.status === 'awaiting_files' && <p className="hint">Waiting for the files. If the upload was interrupted, discard this and upload again.</p>}
      {u.status === 'failed' && <ErrorNote error={u.error} />}

      {u.status === 'ready' && (
        <p className="upload-summary">
          {fmtInt(u.n_records)} records in {u.files.length === 1 ? 'one file' : `${u.files.length} files`} ({fmtName}).
          {applied
            ? ` Applied ${fmtTime(u.applied!.at)}. Rebuild to bring it into the library.`
            : u.new_vendor ? ` Apply to add ${u.vendor} to the vendor list.` : ` Apply to replace ${u.vendor}’s current files.`}
        </p>
      )}

      {u.files.length > 0 && (applied ? (
        <button type="button" className="link-button" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? 'Hide the review' : 'Show the review'}
        </button>
      ) : null)}
      {open && u.files.map((f) => (
        <FileReview key={f.input} f={f} disabled={busy || processing} onReprocess={(o) => reprocess(f.input, o)} />
      ))}

      <ErrorNote error={error} />
      <div className="upload-actions">
        {u.status === 'ready' && !applied && (
          <button type="button" className="button primary" disabled={busy || u.format === 'mixed'}
                  onClick={() => act(() => api(`/uploads/${u.upload_id}/apply`, { method: 'POST' }))}>
            {u.new_vendor && !u.applied ? `Add ${u.vendor}` : `Use for ${u.vendor}`}
          </button>
        )}
        {u.format === 'mixed' && <p className="hint">Upload the SDF and table files separately; one vendor reads one format.</p>}
        {u.used_by.length > 0 ? (
          <p className="hint">In use by {u.used_by.join('; ')}, so it can’t be discarded.</p>
        ) : confirmDiscard ? (
          <>
            <span>Delete the uploaded and converted files?</span>
            <button type="button" className="button danger" disabled={busy}
                    onClick={() => act(() => api(`/uploads/${u.upload_id}`, { method: 'DELETE' }))}>Discard</button>
            <button type="button" className="button quiet" onClick={() => setConfirmDiscard(false)}>Keep</button>
          </>
        ) : (
          <button type="button" className="button quiet" onClick={() => setConfirmDiscard(true)}>Discard…</button>
        )}
      </div>
    </article>
  )
}

function FileReview({ f, disabled, onReprocess }: {
  f: UploadFileResult
  disabled: boolean
  onReprocess: (o: Record<string, unknown>) => void
}) {
  const det = f.detection
  const [delim, setDelim] = useState(det?.delimiter ?? 'tab')
  const [header, setHeader] = useState(!!det?.header)
  const [col, setCol] = useState(det?.smiles_column ?? 0)
  const [sheet, setSheet] = useState(det?.sheet ?? '')
  const [allRows, setAllRows] = useState(false)
  const id = useId()
  useEffect(() => {
    setDelim(det?.delimiter ?? 'tab')
    setHeader(!!det?.header)
    setCol(det?.smiles_column ?? 0)
    setSheet(det?.sheet ?? '')
  }, [det])

  const table = det?.format === 'table'
  const xlsx = det?.container === 'xlsx'
  const layoutChanged = xlsx ? sheet !== det?.sheet : delim !== det?.delimiter
  const changed = table && (layoutChanged || header !== det?.header || col !== det?.smiles_column)

  function reread() {
    const o: Record<string, unknown> = xlsx ? { sheet } : { delimiter: delim }
    if (!layoutChanged) {
      o.smiles_column = col
      o.header = header
    } else if (header !== det?.header) {
      o.header = header  // a new delimiter or sheet gives new columns; let detection pick the SMILES column
    }
    onReprocess(o)
  }

  const r = f.review
  const how = !det ? '' : det.format === 'sdf'
    ? `SDF${det.container === 'gzip' ? ', gzip-compressed' : ''}`
    : xlsx ? `Excel, sheet ${det.sheet}`
      : `${DELIMITERS[det.delimiter ?? 'tab'] ?? det.delimiter}-separated table${det.container === 'gzip' ? ', gzip-compressed' : ''}`
  const warnings = [...(det?.warnings ?? []), ...(r?.warnings ?? [])]
  const actions = r ? Object.entries(r.clean_actions).filter(([k, n]) => k !== 'none' && n > 0) : []
  const rejectExamples = r ? r.reject_examples.filter((x) => !r.rows.some((y) => y.source === x.source)) : []
  // a few accepted rows, then every rejected example: the rejects are what needs checking
  const sample = r ? [...r.rows, ...rejectExamples] : []
  const firstRejects = sample.filter((x) => x.reject).slice(0, 4)
  const shownRows = allRows ? sample
    : [...sample.filter((x) => !x.reject).slice(0, 6 - Math.min(firstRejects.length, 2)), ...firstRejects]

  return (
    <div className="file-review">
      <h4>{f.input}{f.archive && <span className="muted"> from {f.archive}</span>}</h4>
      <p className="hint">
        {how}{f.n_records !== undefined && `, ${fmtInt(f.n_records)} records`}
        {f.n_empty_smiles ? `, ${fmtInt(f.n_empty_smiles)} with an empty SMILES cell` : ''}
      </p>
      {f.error && <ErrorNote error={f.error} />}

      {table && det && (
        <div className="read-settings">
          {xlsx ? (
            (det.sheets?.length ?? 0) > 1 && (
              <div className="field">
                <label htmlFor={`${id}-sheet`}>Sheet</label>
                <select id={`${id}-sheet`} value={sheet} onChange={(e) => setSheet(e.target.value)} disabled={disabled}>
                  {det.sheets!.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
              </div>
            )
          ) : (
            <div className="field">
              <label htmlFor={`${id}-delim`}>Columns separated by</label>
              <select id={`${id}-delim`} value={delim} onChange={(e) => setDelim(e.target.value as typeof delim)}
                      disabled={disabled}>
                {Object.entries(DELIMITERS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </div>
          )}
          <div className="field">
            <label htmlFor={`${id}-col`}>SMILES column</label>
            <select id={`${id}-col`} value={col} onChange={(e) => setCol(Number(e.target.value))}
                    disabled={disabled || layoutChanged}>
              {(det.columns ?? []).map((name, j) => (
                <option key={j} value={j}>
                  {name}{det.column_rates ? ` (${Math.round(100 * (det.column_rates[j] ?? 0))}% parse as SMILES)` : ''}
                </option>
              ))}
            </select>
          </div>
          <label className="check-line">
            <input type="checkbox" checked={header} onChange={(e) => setHeader(e.target.checked)} disabled={disabled} />
            First row is a header
          </label>
          {changed && (
            <button type="button" className="button" onClick={reread} disabled={disabled}>Read again with these settings</button>
          )}
        </div>
      )}

      {r && (
        <>
          <p className="sample-stats">
            Of the first {fmtInt(r.n)} records, {fmtInt(r.ok)} ({pct(r.ok, r.n)}) will enter the library
            {actions.length > 0 && ` (${actions.map(([k, n]) => `${(CLEAN_ACTIONS[k] ?? k).toLowerCase()}: ${fmtInt(n)}`).join(', ')})`}
            {r.rejected > 0
              ? ` and ${fmtInt(r.rejected)} will be skipped: ${Object.entries(r.reject_reasons)
                  .map(([k, n]) => `${fmtInt(n)} ${REJECT_REASONS[k] ?? k}`).join(', ')}.`
              : '.'}
          </p>
          {warnings.map((w) => <p key={w} className="warning" role="note"><span aria-hidden="true">!</span> {w}</p>)}
          <div className="table-wrap">
            <table className="data review-table">
              <caption className="visually-hidden">Sample records as read from the file and as stored in the library</caption>
              <thead><tr><th scope="col">Row</th><th scope="col">As read</th><th scope="col">In the library</th></tr></thead>
              <tbody>
                {shownRows.map((x) => (
                  <tr key={x.source} className={x.reject ? 'rejected' : ''}>
                    <td className="muted">{x.source}</td>
                    <td className="smiles cell">{x.input || <span className="muted">empty</span>}</td>
                    <td>
                      {x.smiles ? (
                        <div className="result-cell">
                          <img src={depictUrl(x.smiles, 150, 100)} alt="" loading="lazy" width={150} height={100} />
                          <div>
                            <span className="smiles">{x.smiles}</span>
                            {x.action && x.action !== 'none' && <span className="hint">{CLEAN_ACTIONS[x.action]}</span>}
                          </div>
                        </div>
                      ) : <span className="reject">Skipped: {REJECT_REASONS[x.reject ?? ''] ?? x.reject}</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {sample.length > shownRows.length || allRows ? (
            <button type="button" className="link-button" onClick={() => setAllRows(!allRows)} aria-expanded={allRows}>
              {allRows ? 'Show fewer rows' : `Show all ${sample.length} sample rows`}
            </button>
          ) : null}
        </>
      )}
    </div>
  )
}

// ---- step 3: rebuild ------------------------------------------------------------

function PlanSummary({ plan, test }: { plan: Plan; test: boolean }) {
  if (plan.up_to_date) {
    return <p>The {test ? 'test library' : 'library'} already matches the vendor list. Nothing needs rebuilding.</p>
  }
  if (plan.publish_only) {
    return <p>Every step is already computed for this vendor list. A rebuild only publishes it, in under a minute.</p>
  }
  const steps = plan.to_run.filter((s) => !s.startsWith('s1:'))
  const reread = plan.vendors_to_ingest
  return (
    <div className="plan">
      <p>
        {reread.length > 0 ? `A rebuild reads ${listText(reread)} and reruns ` : 'A rebuild reruns '}
        {steps.length} later {steps.length === 1 ? 'step' : 'steps'}{plan.gpu ? ', including the GPU similarity search' : ''}.
        {plan.estimated_seconds > 0 && ` Based on the last ${test ? 'test ' : ''}build, it takes about ${fmtDuration(plan.estimated_seconds)}`}
        {plan.unknown_duration.length > 0 && plan.estimated_seconds > 0 && ' plus the time to read the new files'}
        {plan.estimated_seconds > 0 && '.'}
      </p>
      <ol className="stage-plan">
        {plan.stages.map((s) => (
          <li key={s.stage} className={s.cached ? 'reused' : 'runs'}>
            <span>{stageName(s.stage)}</span>
            <span className="hint">{s.cached ? 'reused' : s.last_seconds ? `runs, about ${fmtDuration(s.last_seconds)}` : 'runs'}</span>
          </li>
        ))}
      </ol>
    </div>
  )
}

function RunProgress({ run, log, confirmStop, setConfirmStop, onStop }: {
  run: Run
  log: string
  confirmStop: boolean
  setConfirmStop: (v: boolean) => void
  onStop: () => void
}) {
  const test = !!run.options?.subset
  return (
    <div className="run" aria-live="polite">
      <p>
        <Status status={run.status} /> {test ? `Test build (${fmtInt(run.options!.subset!)} records per vendor)` : 'Rebuild'}
        {' '}started {fmtTime(run.started_at ?? run.created_at)}.
      </p>
      <ol className="stage-run">
        {run.stages.map((s) => (
          <li key={s.stage}>
            <span className="stage-name">{stageName(s.stage)}</span>
            <Status status={s.status} />
            {s.status === 'running' && <Progress value={s.progress} label={`${stageName(s.stage)} progress`} />}
            {s.message && s.status === 'running' && <span className="hint">{s.message}</span>}
          </li>
        ))}
      </ol>
      <details className="log">
        <summary>Build log</summary>
        <pre>{log || 'No output yet.'}</pre>
      </details>
      {confirmStop ? (
        <div className="confirm" role="group" aria-label="Confirm stop">
          <p>Stop the build? Finished steps are kept and reused next time.</p>
          <button type="button" className="button danger" onClick={onStop}>Stop the build</button>
          <button type="button" className="button quiet" onClick={() => setConfirmStop(false)}>Keep running</button>
        </div>
      ) : (
        <button type="button" className="button quiet" onClick={() => setConfirmStop(true)}>Stop the build…</button>
      )}
    </div>
  )
}

function RunHistory({ runs }: { runs: Run[] }) {
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr><th scope="col">Started</th><th scope="col">Build</th><th scope="col">Result</th><th scope="col" className="num">Took</th></tr>
        </thead>
        <tbody>
          {runs.map((r) => {
            const t0 = r.started_at ?? r.created_at
            const secs = t0 && r.finished_at ? (Date.parse(r.finished_at) - Date.parse(t0)) / 1000 : null
            return (
              <tr key={r.run_id}>
                <td>{fmtTime(t0)}</td>
                <td>{r.options?.subset ? `Test, ${fmtInt(r.options.subset)} per vendor` : r.options?.until && r.options.until !== 's8' ? 'Partial' : 'Full'}</td>
                <td><Status status={r.status} />{r.error && r.status === 'failed' && <span className="hint run-error" title={r.error}> {r.error.split('\n')[0].slice(0, 120)}</span>}</td>
                <td className="num">{secs !== null ? fmtDuration(secs) : '–'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
