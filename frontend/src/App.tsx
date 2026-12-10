import { useCallback, useEffect, useState } from 'react'
import { api, errorText, type LibrarySlot } from './api'
import Browse from './Browse'
import Update from './Update'
import { ErrorNote } from './ui'

type Tab = 'browse' | 'update'
const tabFromHash = (): Tab => (window.location.hash === '#update' ? 'update' : 'browse')

export default function App() {
  const [tab, setTab] = useState<Tab>(tabFromHash)
  const [slots, setSlots] = useState<LibrarySlot[] | null>(null)
  const [slot, setSlot] = useState<'full' | 'subset'>('full')
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const onHash = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const loadSlots = useCallback(() => {
    api<LibrarySlot[]>('/libraries')
      .then((s) => {
        setSlots(s)
        setError(null)
        const full = s.find((x) => x.slot === 'full')
        if (!full?.available && s.find((x) => x.slot === 'subset')?.available) setSlot('subset')
      })
      .catch((e) => setError(errorText(e)))
  }, [])
  useEffect(loadSlots, [loadSlots])

  const library = slots?.find((s) => s.slot === slot)

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#browse" aria-label="vendorlib home">
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
            <path d="M16 3 27.3 9.5v13L16 29 4.7 22.5v-13Z" fill="none" stroke="var(--stain)" strokeWidth="3" />
            <circle cx="16" cy="16" r="5.5" fill="none" stroke="currentColor" strokeWidth="2.2" />
          </svg>
          vendorlib
        </a>
        <nav className="tabs" aria-label="Sections">
          <a href="#browse" aria-current={tab === 'browse' ? 'page' : undefined}>Browse and export</a>
          <a href="#update" aria-current={tab === 'update' ? 'page' : undefined}>Update the library</a>
        </nav>
      </header>
      <ErrorNote error={error && `Can't reach the vendorlib server: ${error}`} />
      {tab === 'browse' ? (
        slots === null ? null : library?.available ? (
          <Browse key={`${slot}:${library.run_id}`} library={library} slots={slots} slot={slot} onSlot={setSlot} />
        ) : (
          <main className="empty-state">
            <h1>No library has been built yet</h1>
            <p>Add vendor files and start a build on the <a href="#update">Update the library</a> page.</p>
          </main>
        )
      ) : (
        <Update onPublished={loadSlots} />
      )}
    </div>
  )
}
