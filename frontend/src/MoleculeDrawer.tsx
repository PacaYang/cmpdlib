import { useEffect, useRef, useState } from 'react'
import { api, depictUrl, errorText, type Cluster, type MoleculeDetail } from './api'
import { RING_FLAG, element, flagName } from './labels'
import { CopyButton, ErrorNote, fmt1, fmtInt } from './ui'

/** Side panel with one molecule's details, its merged forms and its cluster. */
export default function MoleculeDrawer({ id, subset, onClose, onOpen }: {
  id: number
  subset: boolean
  onClose: () => void
  onOpen: (id: number) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [mol, setMol] = useState<MoleculeDetail | null>(null)
  const [cluster, setCluster] = useState<Cluster | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const d = dialog.current
    if (d && !d.open) d.showModal()  // native modal: focus trap, Esc, inert background
  }, [])

  useEffect(() => {
    setMol(null)
    setCluster(null)
    setError(null)
    const ctrl = new AbortController()
    const q = subset ? '&subset=true' : ''
    api<MoleculeDetail>(`/molecules/${id}?${q.slice(1)}`, { signal: ctrl.signal })
      .then((m) => {
        setMol(m)
        return api<Cluster>(`/clusters/${m.cluster_id}?limit=24${q}`, { signal: ctrl.signal })
      })
      .then(setCluster)
      .catch((e) => { if (!ctrl.signal.aborted) setError(errorText(e)) })
    return () => ctrl.abort()
  }, [id, subset])

  const flags = mol ? Object.entries(mol.flags).filter(([k, v]) => v && k !== RING_FLAG).map(([k]) => flagName(k)) : []
  const halogens = mol ? Object.entries(mol.halogens).filter(([, v]) => v > 0) : []

  return (
    <dialog ref={dialog} className="drawer" aria-labelledby="drawer-title" onClose={onClose}
            onClick={(e) => { if (e.target === dialog.current) dialog.current?.close() }}>
      <div className="drawer-body">
        <div className="drawer-head">
          <h2 id="drawer-title">Molecule {fmtInt(id)}</h2>
          <button type="button" className="button quiet" onClick={() => dialog.current?.close()}>Close</button>
        </div>
        <ErrorNote error={error} />
        {mol && (
          <>
            <img className="drawer-depiction" src={depictUrl(mol.smiles, 480, 340)} alt={`Structure of ${mol.smiles}`}
                 width={480} height={340} />
            <p className="smiles big">{mol.smiles}</p>
            <p><CopyButton text={mol.smiles} label="Copy SMILES" /></p>
            <dl className="facts">
              <div><dt>Molecular weight</dt><dd>{fmt1(mol.mw)} Da</dd></div>
              <div><dt>logP (Crippen)</dt><dd>{mol.logp.toFixed(2)}</dd></div>
              {RING_FLAG in mol.flags && <div><dt>Rings</dt><dd>{mol.flags[RING_FLAG] ? 'yes' : 'none (acyclic)'}</dd></div>}
              <div><dt>Sold by</dt><dd>{mol.vendors.join(', ')}</dd></div>
              <div><dt>PAINS</dt><dd>{mol.pains ? mol.pains_name ?? 'yes' : 'no match'}</dd></div>
              <div><dt>Flagged structures</dt><dd>{flags.length ? flags.join(', ') : 'none'}</dd></div>
              <div><dt>Halogens</dt><dd>{halogens.length ? halogens.map(([k, v]) => `${element(k)} ${v}`).join(', ') : 'none'}</dd></div>
              <div><dt>Cluster</dt><dd>{fmtInt(mol.cluster_id)}{mol.is_centroid ? ', representative' : ''}</dd></div>
            </dl>

            {mol.merged_members.length > 0 && (
              <section>
                <h3>Merged into this entry</h3>
                <p className="hint">Same fingerprint, usually a stereoisomer. Their vendors are included above.</p>
                <ul className="merged">
                  {mol.merged_members.map((m) => (
                    <li key={m.smiles}><span className="smiles">{m.smiles}</span> <span className="muted">{m.vendors.join(', ')}</span></li>
                  ))}
                </ul>
              </section>
            )}

            {cluster && cluster.n_molecules > 1 && (
              <section>
                <h3>Cluster {fmtInt(cluster.cluster_id)}: {fmtInt(cluster.n_molecules)} molecules</h3>
                <p className="hint">Tanimoto similarity of at least 0.8 to the representative (first).</p>
                <ul className="cluster-grid">
                  {cluster.members.map((m) => (
                    <li key={m.id} className={m.id === mol.id ? 'current' : ''}>
                      <button type="button" onClick={() => onOpen(m.id)} disabled={m.id === mol.id}
                              aria-label={`Open ${m.smiles}`}>
                        <img src={depictUrl(m.smiles, 160, 120)} alt="" loading="lazy" width={160} height={120} />
                      </button>
                    </li>
                  ))}
                </ul>
                {cluster.n_molecules > cluster.members.length && (
                  <p className="hint">Showing the first {cluster.members.length}.</p>
                )}
              </section>
            )}
          </>
        )}
      </div>
    </dialog>
  )
}
