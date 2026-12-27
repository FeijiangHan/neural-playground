import { useState } from "react"
import { ArrowUpRight, LoaderCircle, VolumeX, Activity } from "lucide-react"
import { studio, useStudio } from "./studio"
import { problem } from "./api"
import { same, signed, tag, unitKey } from "./format"
import { tokenName, probability } from "./LayerMovie"
import type { Direct, DirectTerm, Investigation, Measurement } from "./research"
import type { Edit, Run, Unit } from "./types"

// All three readouts refer to the same decision prefix. The bars below are additive
// terms in one frozen readout. Mute results always come from a live intervention.
export function Contributions({
  r,
  data: d,
  inspect,
}: {
  r: Investigation
  data: Direct
  inspect: (e: Edit) => void
}) {
  const { job } = useStudio()
  const [index, choose] = useState(() =>
    d.rows.reduce(
      (largest, x, i, a) =>
        Math.max(Math.abs(a[largest].ov.total), Math.abs(a[largest].mlp.total)) <
        Math.max(Math.abs(x.ov.total), Math.abs(x.mlp.total))
          ? i
          : largest,
      0,
    ),
  )
  const [mode, set] = useState<"high" | "low">("high")
  const [pending, busy] = useState<Unit>()
  const [error, fail] = useState("")
  if (!r.view) return null
  const { a, b } = r.view
  const max = Math.max(1e-10, ...d.rows.flatMap((x) => [Math.abs(x.ov.total), Math.abs(x.mlp.total)]))
  const selected = d.rows[index]
  const first = tokenName(a.text),
    second = tokenName(b.text)
  const tested = (u: Unit) =>
    [...(r.manualTests ?? []), ...r.tests].find(
      (t) => t.edit.applied.length === 1 && same(t.edit.applied[0].unit, u) && t.edit.applied[0].gain === 0,
    )?.edit
  async function mute(term: DirectTerm) {
    if (!r.view || !r.field || pending || job) return
    busy(term.unit)
    fail("")
    try {
      const result = await studio.studyRequest<{ edit: Edit; measure: Measurement | null }>(
        "edits",
        r.field.study_id,
        { step: r.step, rival: r.view.b.id, changes: [{ ...term.unit, gain: 0 }] },
      )
      const e = result.edit
      if (
        e.step !== r.step ||
        e.b !== r.view.b.id ||
        e.a !== r.view.a.id ||
        !same(e.applied[0].unit, term.unit)
      )
        throw new Error("This measurement is for another coordinate.")
      studio.recordStudyTest(r.field.study_id, result, "direct attribution")
    } catch (e) {
      fail(problem(e))
    } finally {
      busy(undefined)
    }
  }
  const select = (j: number) => {
    choose(j)
    fail("")
  }
  const keys = ["ov", "mlp"] as const
  return (
    <section className="contributions" aria-label="Direct logit attribution">
      <div className="direct-title">
        How <b>{first}</b> led <b>{second}</b>
      </div>
      <div className="direct-sum">
        {[
          ["Input", d.embedding],
          ["Attention", d.ov],
          ["MLP", d.mlp],
          ["Final lead", d.gap],
        ].map(([label, x]) => (
          <div key={label}>
            <span>{label}</span>
            <b title={String(x)}>{signed(Number(x), 3)}</b>
          </div>
        ))}
      </div>
      <div className="direct-legend">
        <span>
          <i />
          Attention
        </span>
        <span>
          <i />
          MLP
        </span>
        <small>Logits</small>
      </div>
      <div className="direct-bars">
        {d.rows.map((row, i) => (
          <button
            key={row.layer}
            style={{ animationDelay: i * 22 + "ms" }}
            type="button"
            aria-pressed={index === i}
            onClick={() => select(i)}
            aria-label={
              "Layer " + i + " attention " + signed(row.ov.total, 3) + " MLP " + signed(row.mlp.total, 3)
            }
            title={"L" + i + " · " + signed(row.ov.total, 4) + " / " + signed(row.mlp.total, 4)}
          >
            {keys.map((k) => (
              <i
                key={k}
                style={{
                  height: (Math.abs(row[k].total) / max) * 46 + "%",
                  [row[k].total < 0 ? "top" : "bottom"]: "50%",
                }}
              />
            ))}
          </button>
        ))}
      </div>
      <div className="direct-ticks">
        {[0, 4, 8, 12, 16, 20, 23].map((j) => (
          <span key={j} style={{ left: (100 * (j + 0.5)) / d.rows.length + "%" }}>
            L{j}
          </span>
        ))}
      </div>
      <div className="direct-choice">
        <b>Layer {index}</b>
        <div className="switch-pair" role="group" aria-label="Direct contribution direction">
          <button type="button" aria-pressed={mode === "high"} onClick={() => set("high")}>
            Most positive
          </button>
          <button type="button" aria-pressed={mode === "low"} onClick={() => set("low")}>
            Most negative
          </button>
        </div>
      </div>
      {keys.map((k) => {
        const group = selected[k],
          term = group[mode],
          u = term.unit,
          e = tested(u)
        return (
          <div className="direct-group" key={unitKey(u)}>
            <div className="direct-row">
              <span>
                <b>
                  {k === "mlp" ? "MLP" : u.kind === "linear" ? "Linear OV" : "Full OV"}{" "}
                  {signed(group.total, 3)}
                </b>
                <small>
                  Channel {u.channel} · {signed(term.share, 3)}
                </small>
              </span>
              {e ? (
                <button className="link" disabled={!!job} onClick={() => inspect(e)}>
                  Inspect mute <ArrowUpRight size={13} />
                </button>
              ) : (
                <button
                  className="subtle"
                  type="button"
                  disabled={!!job || !!pending || r.status !== "complete"}
                  onClick={() => void mute(term)}
                >
                  {same(u, pending) ? <LoaderCircle size={14} className="spin" /> : <VolumeX size={14} />}Test
                  mute
                </button>
              )}
            </div>
            {e && (
              <div className="direct-check">
                <span title={tag(u)}>
                  Δ if all else fixed <b>{signed(-term.share, 4)}</b>
                </span>
                <span>
                  Measured Δ <b>{signed(e.delta_margin, 4)}</b>
                </span>
                <span>
                  {first} → {tokenName(e.after[0].text)}
                </span>
              </div>
            )}
          </div>
        )
      })}
      {error && <p role="alert">{error}</p>}
      <p>
        Above zero favors “{first}”. Below favors “{second}”. Tap a layer to see each group’s total and one
        channel. Muting that channel can also change later layers.
      </p>
      <details className="map-help">
        <summary>Check the sum · error {d.error.toExponential(1)}</summary>
        <p>
          We project the input embedding and all 196,608 signed writes onto the difference between the two
          output directions. We keep the final normalization scale fixed. The sum reproduces the original lead
          to rounding precision. A fresh intervention measures the full effect.
        </p>
      </details>
    </section>
  )
}

export function ClosingTrace({ run, step, live = false }: { run: Run; step?: number; live?: boolean }) {
  const { model, job } = useStudio()
  const [at, scrub] = useState<number>()
  const close = run.steps.findIndex((s) => s.token_id === model.think_end_id)
  const n = close >= 0 ? close + 1 : run.steps.length
  if (!n || run.steps[0].close_probability == null) return null
  const seq = run.steps.slice(0, n)
  const before = close >= 0 ? seq.slice(0, -1) : seq
  const peak = before.length
    ? before.reduce((a, b) => (a.close_probability! >= b.close_probability! ? a : b)).index
    : 0
  const i = live ? n - 1 : Math.min(n - 1, at ?? step ?? peak)
  const x = (idx: number) => (n < 2 ? 0 : idx / (n - 1)) * 540
  const y = (v: number) => Math.max(3, Math.min(75, 3 - 9 * Math.log10(Math.max(1e-8, v))))
  const path = seq.map((s, j) => (j ? "L" : "M") + x(j) + "," + y(s.close_probability!)).join(" ")
  return (
    <section className={"close-trace" + (live ? " live" : "")} aria-label="End marker trace">
      <div className="close-title">
        <span>
          <Activity size={16} /> Chance of ending thought
        </span>
        <b>{probability(seq[i].close_probability!)}</b>
      </div>
      <div className="close-plot">
        <div className="close-scale">
          <span>100%</span>
          <span>0.01%</span>
          <span>≤10⁻⁶%</span>
        </div>
        <div className="close-curve">
          <svg viewBox="0 0 540 78" aria-hidden="true" preserveAspectRatio="none">
            {[3, 39, 75].map((k) => (
              <line key={k} x1="0" x2="540" y1={k} y2={k} stroke="#cbdaeb" strokeDasharray="4 4" />
            ))}
            <path d={path + " L" + x(n - 1) + ",75 L0,75 Z"} fill="#7a61d320" />
            <path
              d={path}
              stroke="#6e4fc0"
              strokeWidth="1.8"
              strokeLinejoin="round"
              fill="none"
              vectorEffect="non-scaling-stroke"
            />
            {step != null && (
              <line y1="0" y2="77" x1={x(step)} x2={x(step)} stroke="#245ce0" strokeWidth="2" />
            )}
          </svg>
          <i style={{ left: x(i) / 5.4 + "%", top: y(seq[i].close_probability!) / 0.78 + "%" }} />
          {!live && (
            <input
              type="range"
              aria-label="Inspect end-marker probability"
              min={0}
              max={n - 1}
              value={i}
              onChange={(e) => scrub(+e.target.value)}
              aria-valuetext={"Step " + i + ", " + probability(seq[i].close_probability!)}
            />
          )}
        </div>
      </div>
      <div className="close-detail">
        <span>
          t {i} · {tokenName(seq[i].top.find((t) => t.id === seq[i].token_id)!.text)}
        </span>
        {!live && (
          <button type="button" className="link" onClick={() => scrub(peak)}>
            Earlier peak · {peak}
          </button>
        )}
        {!live && (
          <button type="button" className="link" disabled={!!job} onClick={() => studio.step(i)}>
            Inspect <ArrowUpRight size={13} />
          </button>
        )}
      </div>
      <small>
        Full-vocabulary probability of &lt;/think&gt; at each step · log scale
        {!live && " · blue line marks the test"}.
      </small>
    </section>
  )
}
