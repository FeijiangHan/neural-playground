import { GainLimit } from "./GainLimit"
import { useEffect, useMemo, useRef, useState } from "react"
import { ArrowUpRight, Check, Crosshair, Focus, Grid3X3, LoaderCircle, RotateCcw } from "lucide-react"
import { studio, useStudio } from "./studio"
import { caption } from "./research"
import { num, same, signed, tag, unitKey } from "./format"
import { problem } from "./api"
import { probability, tokenName } from "./LayerMovie"
import type { Field, Investigation, Measurement, Peak, Region, Trial } from "./research"
import type { Edit, Unit } from "./types"

type Point = { row: number; col: number; unit: Unit }
type MeasurementResult = { edit: Edit; measure: Measurement | null }
const clamp = (v: number, last: number) => Math.max(0, Math.min(last, v))
const here = (f: Field, row: number, col: number): Point => ({
  row,
  col,
  unit: {
    layer: row,
    kind: col * f.block < 6144 ? "mlp" : row % 4 === 3 ? "full" : "linear",
    channel: f.rows[row][col][0],
  },
})
const point = (f: Field, unit: Unit): Point => ({
  unit,
  row: unit.layer,
  col: Math.floor(((unit.kind === "mlp" ? 0 : 6144) + unit.channel) / f.block),
})
const initial = (f: Field) => {
  let p = here(f, 0, 0),
    max = -1
  f.rows.forEach((row, y) =>
    row.forEach((cell, x) => {
      if (Math.abs(cell[1]) > max) {
        p = here(f, y, x)
        max = Math.abs(cell[1])
      }
    }),
  )
  return p
}
const color = (score: number) => (score >= 0 ? "#57eed1" : "#bd9aff")
const normalized = (v: number, q: number) => Math.min(1, Math.log1p((28 * Math.abs(v)) / q) / Math.log(29))
const location = (p: Point, f: Field) => ({
  top: (100 * (p.row + 0.5)) / f.rows.length + "%",
  left: (100 * (p.col + 0.5)) / f.rows[0].length + "%",
})

function draw(canvas: HTMLCanvasElement, f: Field, scale: number) {
  const ctx = canvas.getContext("2d")
  if (!ctx) return
  const ratio = Math.min(3, Math.max(2, window.devicePixelRatio))
  const w = canvas.clientWidth,
    h = canvas.clientHeight
  if (!w || !h) return
  canvas.width = w * ratio
  canvas.height = h * ratio
  ctx.scale(ratio, ratio)
  const dx = w / f.rows[0].length,
    dy = h / f.rows.length
  ctx.fillStyle = "#191d43"
  ctx.fillRect(0.75 * w, 0, 0.25 * w, h)
  f.rows.forEach((row, j) => {
    if (j % 4 === 3) {
      ctx.fillStyle = "#aacfff0b"
      ctx.fillRect(0, dy * j, w, dy)
    }
    row.forEach((cell, i) => {
      const v = cell[1],
        s = normalized(v, scale)
      const x = (i + 0.5) * dx,
        y = (j + 0.5) * dy
      const a = dx * (0.47 + 0.37 * s),
        b = dy * (0.16 + 0.66 * s)
      ctx.globalAlpha = 0.18 + 0.82 * Math.pow(s, 0.8)
      ctx.fillStyle = color(v)
      if (s > 0.86) {
        ctx.shadowColor = color(v)
        ctx.shadowBlur = 10 * s
      }
      ctx.beginPath()
      ctx.roundRect(x - a / 2, y - b / 2, a, b, a / 2)
      ctx.fill()
      ctx.shadowBlur = 0
      ctx.globalAlpha = 1
    })
  })
  ctx.fillStyle = "#b2c5fd70"
  ctx.fillRect(0.75 * w, 0, 0.75, h)
}

function Plane({
  field: f,
  selected,
  select,
  tests,
}: {
  field: Field
  selected: Point
  select: (p: Point) => void
  tests: Trial[]
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [hover, preview] = useState<Point>()
  const [motion, replay] = useState(0)
  const rows = f.rows.length,
    cols = f.rows[0].length
  const p = hover ?? selected
  const rings = useMemo(() => {
    const list = tests
      .filter((t) => t.edit.applied.length === 1 && t.edit.applied[0].gain !== 1)
      .map((t) => t.edit.applied[0].unit)
    return [...new Map(list.map((u) => [unitKey(u), point(f, u)])).values()]
  }, [f, tests])
  const scale = useMemo(() => {
    const a = f.rows.flatMap((r) => r.map((x) => Math.abs(x[1]))).sort((a, b) => a - b)
    return Math.max(1e-15, a[Math.floor(a.length * 0.99)])
  }, [f])
  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const observer = new ResizeObserver(() => draw(c, f, scale))
    observer.observe(c)
    draw(c, f, scale)
    return () => observer.disconnect()
  }, [f, scale, motion])
  const pick = (row: number, col: number) => {
    const target = rings.find((t) => t.row === row && t.col === col)
    return target ?? here(f, row, col)
  }
  const fromXY = (e: { currentTarget: HTMLElement; clientX: number; clientY: number }) => {
    const r = e.currentTarget.getBoundingClientRect()
    const row = clamp(Math.floor((rows * (e.clientY - r.top)) / r.height), rows - 1)
    const col = clamp(Math.floor((cols * (e.clientX - r.left)) / r.width), cols - 1)
    return pick(row, col)
  }
  function move(key: string) {
    const { row, col } = selected
    if (key === "ArrowDown") return pick(clamp(row + 1, rows - 1), col)
    if (key === "ArrowUp") return pick(clamp(row - 1, rows - 1), col)
    if (key === "ArrowRight") return pick(row, clamp(col + 1, cols - 1))
    if (key === "ArrowLeft") return pick(row, clamp(col - 1, cols - 1))
    if (key === "Home") return pick(0, 0)
    if (key === "End") return pick(rows - 1, cols - 1)
  }
  const effect = f.basis === "gap" ? "lead" : f.basis === "log_odds" ? "target log odds" : "write size"
  return (
    <div className="neural-plane">
      <div className="plane-heading">
        <div>
          <b>196,608</b> <span>channels · {rows} layers</span>
        </div>
        <button
          className="plane-play"
          type="button"
          onClick={() => replay((v) => v + 1)}
          aria-label="Replay neuron map"
        >
          <RotateCcw size={16} />
        </button>
      </div>
      <div className="plane-band">
        <span>MLP · 6,144</span>
        <span>OV · 2,048</span>
      </div>
      <div className="plane-drawing">
        <div className="plane-levels">
          {[0, 4, 8, 12, 16, 20, 23].map((k) => (
            <span key={k} style={{ top: (100 * (k + 0.5)) / rows + "%" }}>
              L{k}
            </span>
          ))}
        </div>
        <div
          className="plane-touch"
          role="slider"
          tabIndex={0}
          aria-label="Inspect a channel block with the arrow keys"
          aria-valuemin={0}
          aria-valuemax={rows * cols - 1}
          aria-valuenow={selected.row * cols + selected.col}
          aria-valuetext={tag(selected.unit)}
          onKeyDown={(e) => {
            const next = move(e.key)
            if (next) {
              e.preventDefault()
              preview(undefined)
              select(next)
            }
          }}
          onPointerMove={(e) => {
            if (e.pointerType === "mouse") preview(fromXY(e))
          }}
          onPointerLeave={() => preview(undefined)}
          onClick={(e) => {
            preview(undefined)
            select(fromXY(e))
          }}
        >
          <div key={motion} className="plane-reveal">
            <canvas ref={canvas} aria-hidden="true" />
            {rings.map((p) => (
              <i className="plane-ring" key={unitKey(p.unit)} style={location(p, f)} />
            ))}
          </div>
          <div className="map-guides" style={location(p, f)}>
            <i />
            <i />
            <b />
          </div>
        </div>
      </div>
      <div className="plane-key">
        <span>
          {f.basis === "write" ? "Estimated " : "Mute Δ "}
          {effect}
        </span>
        {f.basis !== "write" && (
          <>
            <span>
              <i />
              Up
            </span>
            <span>
              <i />
              Down
            </span>
          </>
        )}
        <span>
          <i />
          Tested · {rings.length}
        </span>
      </div>
      <div className="map-readout">
        <Crosshair size={14} /> {tag(p.unit)} <span>{hover ? "Click to select" : "Select a block"}</span>
      </div>
    </div>
  )
}

function CheckResult({ item, inspect }: { item: MeasurementResult; inspect: (e: Edit) => void }) {
  const { job } = useStudio()
  const { edit: e, measure: m } = item
  return (
    <div className="unit-effect">
      <div>
        <b>
          <Check size={14} /> Measured at {Math.round(e.applied[0].gain * 100)}%
        </b>
        <b>
          {tokenName(e.before[0].text)} → {tokenName(e.after[0].text)}
        </b>
      </div>
      <div>
        <span>
          {m
            ? "Goal " + probability(m.before.mass) + " → " + probability(m.after.mass)
            : "Δ lead " + signed(e.delta_margin, 4) + " logits"}
        </span>
        <button type="button" disabled={!!job} className="link" onClick={() => inspect(e)}>
          Inspect <ArrowUpRight size={13} />
        </button>
      </div>
    </div>
  )
}

export function NeuronField({
  r,
  f,
  best,
  inspect,
}: {
  r: Investigation
  f: Field
  best?: Trial
  inspect: (e: Edit) => void
}) {
  const { job } = useStudio()
  const candidate = best?.edit.applied[0].unit ?? r.options?.[r.chosen ?? -1]?.unit
  const first = useMemo(() => initial(f), [f])
  const [pin, set] = useState<Point>()
  const selected = pin ?? (candidate ? point(f, candidate) : first)
  const { unit, row, col } = selected
  const { kind, layer, channel } = unit
  const [zoom, expand] = useState(false)
  const [region, data] = useState<Region & { unit: Unit }>()
  const [error, fail] = useState("")
  const [checking, check] = useState(false)
  const [manual, show] = useState<MeasurementResult>()
  const ready = !job && r.status === "complete"
  const measured = [...(r.manualTests ?? []), ...r.tests].filter(
    (t) => t.edit.applied.length === 1 && same(t.edit.applied[0].unit, unit),
  )
  const tested = measured.find((t) => t === best) ?? measured[0]
  const current = manual && same(manual.edit.applied[0].unit, unit) ? manual : tested
  const key = f.study_id
  useEffect(() => {
    if (!ready) return
    const abort = new AbortController()
    fail("")
    const timer = setTimeout(() => {
      void studio
        .studyRequest<Region>("region", key, { unit: { layer, channel, kind } }, abort.signal)
        .then((info) => {
          if (!abort.signal.aborted && info.study_id === key && info.step === r.step)
            data({ ...info, unit: { layer, channel, kind } })
        })
        .catch((e) => {
          if (!abort.signal.aborted) fail(problem(e))
        })
    }, 75)
    return () => {
      clearTimeout(timer)
      abort.abort()
    }
  }, [layer, channel, kind, key, ready, r.step])
  const peak = f.rows[row][col]
  const cells =
    region?.unit.layer === layer &&
    region.unit.kind === kind &&
    Math.floor(region.unit.channel / f.block) === Math.floor(channel / f.block)
      ? region.cells
      : undefined
  const detail = cells?.find((t) => t[0] === channel) ?? (peak[0] === channel ? peak : undefined)
  const value = detail?.[2] ?? tested?.edit.applied[0].baseline_value
  const label = (same(region?.unit, unit) ? region?.label : null) ?? tested?.edit.applied[0].label
  const select = (p: Point) => {
    if (!checking) {
      set(p)
      show(undefined)
    }
  }
  const criterion =
    f.basis === "log_odds" ? "target log odds" : f.basis === "gap" ? "lead in logits" : "write size"
  const base = Math.floor(channel / f.block) * f.block
  const blockScale = cells ? Math.max(1e-16, ...cells.map((c) => Math.abs(c[1]))) : 1
  const peakStyle = (p: Peak) => ({
    backgroundColor:
      "color-mix(in srgb, " +
      (p[1] < 0 ? "#ac87fb" : "#48d8c2") +
      " " +
      (6 + normalized(p[1], blockScale) * 64) +
      "%,white)",
  })
  async function test(gain: number) {
    if (!r.view || checking || !ready) return
    check(true)
    fail("")
    try {
      const result = await studio.studyRequest<MeasurementResult>("edits", key, {
        step: r.step,
        rival: r.view.b.id,
        changes: [{ ...unit, gain }],
      })
      if (
        result.edit.step !== r.step ||
        result.edit.b !== r.view.b.id ||
        result.edit.a !== r.view.a.id ||
        !same(result.edit.applied[0].unit, unit)
      )
        throw new Error("The measured unit did not match.")
      studio.recordStudyTest(key, result, "neuron map")
      show(result)
    } catch (e) {
      fail(problem(e))
    } finally {
      check(false)
    }
  }
  return (
    <section className="field" aria-label="Neuron map">
      <Plane field={f} selected={selected} select={select} tests={r.tests} />
      <div className="map-detail">
        <div className="map-heading">
          <b>
            {tag(unit)} {value != null && value !== 0 ? (value < 0 ? "−" : "+") : ""}
          </b>
          {candidate && pin && (
            <button
              className="link"
              onClick={() => {
                set(undefined)
                show(undefined)
              }}
            >
              <Focus size={14} /> {best ? "Recommended" : "First pick"}
            </button>
          )}
        </div>
        <p>
          {caption(label) ||
            (ready
              ? value === 0
                ? "Inactive on this prefix"
                : same(region?.unit, unit)
                  ? "No catalog description for this sign."
                  : "Loading signed label…"
              : "Select any block. You can test a channel after the search.")}
        </p>
        {detail && (
          <div className="estimate">
            <span>
              Activation <b>{num(detail[2], 4)}</b>
            </span>
            <span>
              Est. {f.basis === "write" ? "" : "mute Δ "}
              {criterion} <b>{signed(detail[1], 4)}</b>
            </span>
          </div>
        )}
        {error && <p role="alert">{error}</p>}
        {ready && (
          <>
            <GainLimit disabled={checking} />
            <div className="map-actions">
              <button type="button" className="link" aria-expanded={zoom} onClick={() => expand(!zoom)}>
                <Grid3X3 size={14} />
                {zoom ? "Hide" : "See"} {f.block} channels
              </button>
              <button type="button" className="subtle" disabled={checking} onClick={() => void test(0)}>
                Test mute
              </button>
              <button
                type="button"
                className="subtle"
                disabled={checking}
                onClick={() => void test(studio.state.maxGain / 100)}
              >
                Test {studio.state.maxGain}%
              </button>
            </div>
            {zoom && (
              <div className="region">
                <small>
                  Channels {base}–{base + f.block - 1} · shading relative to this block
                </small>
                <div role="group" aria-label="Channels in this block">
                  {cells?.map((p) => (
                    <button
                      style={peakStyle(p)}
                      key={p[0]}
                      aria-pressed={p[0] === channel}
                      disabled={checking}
                      title={criterion + " · " + signed(p[1], 5)}
                      onClick={() => select({ row, col, unit: { ...unit, channel: p[0] } })}
                    >
                      {p[0]}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {checking ? (
              <p className="map-working">
                <LoaderCircle className="spin" size={15} /> Replaying the original prefix…
              </p>
            ) : current ? (
              <CheckResult item={current} inspect={inspect} />
            ) : null}
          </>
        )}
        <details className="map-help">
          <summary>How to read this map</summary>
          <p>
            Each mark shows the strongest estimate by magnitude in {f.block} adjacent channels. Brightness
            uses a log scale capped at the 99th percentile. Rings mark blocks tested individually during the
            search. Select one to start with its tested channel.
          </p>
          <p>
            {f.basis === "write"
              ? "Gradient unavailable. The fallback uses absolute activation times output column norm."
              : "A mute estimate is minus activation times the local derivative of the " +
                criterion +
                ". The sign predicts which way that score moves. Only a fresh run can verify it."}
          </p>
          <p>
            Each OV mark belongs to an attention output projection. Every fourth layer uses full attention.
            The rest use linear attention.
          </p>
        </details>
      </div>
    </section>
  )
}
