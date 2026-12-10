// MW x logP density of the whole build. Dragging a rectangle sets the MW and logP filter.

import { useMemo, useRef, useState, type PointerEvent } from 'react'
import type { Histogram } from './api'
import { fmtInt } from './ui'

// One hue, light to dark (OKLCH L 0.95 to 0.33); log-scaled counts.
export const RAMP = ['#ddf3fb', '#badce7', '#97c5d4', '#73aebf', '#4f98ab', '#268296', '#006c81', '#00576b', '#004050']

export interface Range { mw_min: number | null; mw_max: number | null; logp_min: number | null; logp_max: number | null }

const W = 420
const H = 300
const M = { l: 44, r: 10, t: 10, b: 40 }
const PW = W - M.l - M.r
const PH = H - M.t - M.b
const MW_TICKS = [0, 200, 400, 600, 800, 1000]
const LOGP_TICKS = [-4, -2, 0, 2, 4, 6, 8, 10]

const snap = (v: number, step: number) => Math.round(v / step) * step
const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)

export default function SpaceMap({ hist, range, onChange }: {
  hist: Histogram
  range: Range
  onChange: (r: Range) => void
}) {
  const svg = useRef<SVGSVGElement>(null)
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)
  const [hover, setHover] = useState<{ i: number; j: number; px: number; py: number } | null>(null)
  const { mw, logp, counts } = hist
  const nm = counts.length
  const nl = counts[0]?.length ?? 0
  const cw = PW / nm
  const ch = PH / nl

  const x = (v: number) => M.l + ((v - mw.min) / (mw.max - mw.min)) * PW
  const y = (v: number) => M.t + PH - ((v - logp.min) / (logp.max - logp.min)) * PH
  const mwAt = (px: number) => mw.min + ((px - M.l) / PW) * (mw.max - mw.min)
  const logpAt = (py: number) => logp.min + ((M.t + PH - py) / PH) * (logp.max - logp.min)

  const max = useMemo(() => Math.max(1, ...counts.flat()), [counts])
  const cells = useMemo(() => {
    const top = Math.log10(max)
    const out: { i: number; j: number; fill: string }[] = []
    counts.forEach((col, i) => col.forEach((n, j) => {
      if (n > 0) {
        const k = top > 0 ? Math.min(RAMP.length - 1, Math.floor((Math.log10(n) / top) * RAMP.length)) : RAMP.length - 1
        out.push({ i, j, fill: RAMP[k] })
      }
    }))
    return out
  }, [counts, max])

  const point = (e: PointerEvent) => {
    const r = svg.current!.getBoundingClientRect()
    return { px: ((e.clientX - r.left) * W) / r.width, py: ((e.clientY - r.top) * H) / r.height }
  }
  const inPlot = (px: number, py: number) => px >= M.l && px <= M.l + PW && py >= M.t && py <= M.t + PH

  function onDown(e: PointerEvent<SVGRectElement>) {
    const { px, py } = point(e)
    e.currentTarget.setPointerCapture(e.pointerId)
    setDrag({ x0: px, y0: py, x1: px, y1: py })
    setHover(null)
  }
  function onMove(e: PointerEvent<SVGRectElement>) {
    const { px, py } = point(e)
    if (drag) {
      setDrag({ ...drag, x1: clamp(px, M.l, M.l + PW), y1: clamp(py, M.t, M.t + PH) })
    } else if (inPlot(px, py)) {
      setHover({ i: clamp(Math.floor((px - M.l) / cw), 0, nm - 1), j: clamp(Math.floor((M.t + PH - py) / ch), 0, nl - 1), px, py })
    } else {
      setHover(null)
    }
  }
  function onUp() {
    if (!drag) return
    setDrag(null)
    if (Math.abs(drag.x1 - drag.x0) < 4 || Math.abs(drag.y1 - drag.y0) < 4) return
    const [ax, bx] = [Math.min(drag.x0, drag.x1), Math.max(drag.x0, drag.x1)]
    const [ay, by] = [Math.min(drag.y0, drag.y1), Math.max(drag.y0, drag.y1)]
    const edge = 2 // a side dragged to the plot edge means "no limit" there (edge cells hold the outliers)
    onChange({
      mw_min: ax <= M.l + edge ? null : snap(clamp(mwAt(ax), mw.min, mw.max), 5),
      mw_max: bx >= M.l + PW - edge ? null : snap(clamp(mwAt(bx), mw.min, mw.max), 5),
      logp_min: by >= M.t + PH - edge ? null : Math.round(clamp(logpAt(by), logp.min, logp.max) * 10) / 10,
      logp_max: ay <= M.t + edge ? null : Math.round(clamp(logpAt(ay), logp.min, logp.max) * 10) / 10,
    })
  }

  const sel = drag
    ? { x0: Math.min(drag.x0, drag.x1), x1: Math.max(drag.x0, drag.x1), y0: Math.min(drag.y0, drag.y1), y1: Math.max(drag.y0, drag.y1) }
    : range.mw_min === null && range.mw_max === null && range.logp_min === null && range.logp_max === null
      ? null
      : {
          x0: x(clamp(range.mw_min ?? mw.min, mw.min, mw.max)), x1: x(clamp(range.mw_max ?? mw.max, mw.min, mw.max)),
          y0: y(clamp(range.logp_max ?? logp.max, logp.min, logp.max)), y1: y(clamp(range.logp_min ?? logp.min, logp.min, logp.max)),
        }

  const binLabel = (lo: number, step: number, k: number, n: number, unit = '') => {
    const a = lo + k * step
    if (k === 0) return `below ${+(a + step).toFixed(1)}${unit}`
    if (k === n - 1) return `${+a.toFixed(1)}${unit} or more`
    return `${+a.toFixed(1)} to ${+(a + step).toFixed(1)}${unit}`
  }

  return (
    <figure className="spacemap">
      <div className="spacemap-plot">
        <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img"
             aria-label={`Density of all ${fmtInt(hist.total)} molecules by molecular weight and logP. Drag a rectangle to filter by both.`}>
          <rect x={M.l} y={M.t} width={PW} height={PH} className="spacemap-bg" />
          {LOGP_TICKS.map((t) => <line key={`gy${t}`} x1={M.l} x2={M.l + PW} y1={y(t)} y2={y(t)} className="spacemap-grid" />)}
          {MW_TICKS.map((t) => <line key={`gx${t}`} y1={M.t} y2={M.t + PH} x1={x(t)} x2={x(t)} className="spacemap-grid" />)}
          <g shapeRendering="crispEdges">
            {cells.map((c) => (
              <rect key={`${c.i}-${c.j}`} x={M.l + c.i * cw} y={M.t + PH - (c.j + 1) * ch} width={cw + 0.3} height={ch + 0.3} fill={c.fill} />
            ))}
          </g>
          {hover && !drag && (
            <rect x={M.l + hover.i * cw} y={M.t + PH - (hover.j + 1) * ch} width={cw} height={ch} className="spacemap-hover" />
          )}
          {sel && (
            <>
              <path className="spacemap-dim" fillRule="evenodd"
                    d={`M${M.l},${M.t}h${PW}v${PH}h${-PW}Z M${sel.x0},${sel.y0}V${sel.y1}H${sel.x1}V${sel.y0}Z`} />
              <rect x={sel.x0} y={sel.y0} width={sel.x1 - sel.x0} height={sel.y1 - sel.y0} className="spacemap-sel" />
            </>
          )}
          {MW_TICKS.map((t) => (
            <text key={`tx${t}`} x={x(t)} y={M.t + PH + 15} textAnchor={t === 0 ? 'start' : t === 1000 ? 'end' : 'middle'} className="spacemap-tick">{t}</text>
          ))}
          {LOGP_TICKS.map((t) => (
            <text key={`ty${t}`} x={M.l - 6} y={y(t) + 4} textAnchor="end" className="spacemap-tick">{t}</text>
          ))}
          <text x={M.l + PW / 2} y={H - 4} textAnchor="middle" className="spacemap-axis">Molecular weight (Da)</text>
          <text transform={`translate(12 ${M.t + PH / 2}) rotate(-90)`} textAnchor="middle" className="spacemap-axis">logP</text>
          <rect x={M.l} y={M.t} width={PW} height={PH} className="spacemap-hit"
                onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => setDrag(null)}
                onPointerLeave={() => !drag && setHover(null)} />
        </svg>
        {hover && !drag && (
          <div className="spacemap-tip" style={{ left: `${(hover.px / W) * 100}%`, top: `${(hover.py / H) * 100}%` }}>
            <strong>{fmtInt(counts[hover.i][hover.j])}</strong> molecules
            <span>MW {binLabel(mw.min, mw.step, hover.i, nm, ' Da')}</span>
            <span>logP {binLabel(logp.min, logp.step, hover.j, nl)}</span>
          </div>
        )}
      </div>
      <figcaption className="spacemap-legend">
        <span>Molecules per cell</span>
        <span className="spacemap-ramp" aria-hidden="true">
          {RAMP.map((c) => <i key={c} style={{ background: c }} />)}
        </span>
        <span className="spacemap-ramp-ends"><span>1</span><span>{fmtInt(max)}</span></span>
      </figcaption>
    </figure>
  )
}
