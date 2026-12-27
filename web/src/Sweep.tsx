import { useState } from "react"
import { ArrowRight, GitBranch, LoaderCircle, Play, Square } from "lucide-react"
import type { Investigation, SweepPoint } from "./research"
import type { Edit } from "./types"
import { studio, useStudio } from "./studio"
import { tag } from "./format"
import { probability, tokenName } from "./LayerMovie"
import { problem } from "./api"

function delta(p: SweepPoint) {
  const n = (p.after - p.before) * 100
  return (
    (n > 0 ? "+" : "") +
    (n !== 0 && Math.abs(n) < 0.001
      ? n.toExponential(1)
      : n.toLocaleString("en-US", { maximumFractionDigits: 3 })) +
    " pp"
  )
}
const describe = (p: SweepPoint) =>
  "Step " +
  p.step +
  " · " +
  tokenName(p.text) +
  " → " +
  tokenName(p.new_text) +
  " · " +
  probability(p.before) +
  " to " +
  probability(p.after)
export function Sweep({
  r,
  source,
  inspect,
}: {
  r: Investigation
  source: Edit
  inspect: (e: Edit, branch?: boolean) => void
}) {
  const { run, job, stopping } = useStudio()
  const [step, choose] = useState(r.step)
  const [retesting, pending] = useState(false)
  const [error, fail] = useState("")
  if (!run) return null
  const s = r.sweep ?? r.sweepProgress,
    loop = r.behavior?.loop,
    timing = r.behavior?.original
  const count = loop
    ? loop.end - loop.start
    : timing
      ? timing.length + Number(timing.closed)
      : run.steps.length
  const width = loop?.period ?? 16
  const title = loop
    ? "Does the effect grow with each copy?"
    : timing
      ? "When can this edit end thinking?"
      : "Where does this edit matter?"
  const target = loop
    ? "each copied token"
    : timing
      ? "the end marker"
      : r.goal
        ? "the target set"
        : "“" + tokenName(source.before[0].text) + "”"
  const action = async (point: SweepPoint, branch = false) => {
    if (retesting || job) return
    pending(true)
    fail("")
    try {
      const e = await studio.retestPoint(source, point)
      if (e) inspect(e, branch)
    } catch (e) {
      fail(problem(e))
    } finally {
      pending(false)
    }
  }
  const points = s?.points ?? []
  const start = s?.start ?? 0
  const picked = points[step - start] ?? points.at(-1)
  const aligned = loop && picked ? points.filter((p) => (p.step - picked.step) % width === 0) : []
  const best = points.reduce<SweepPoint | undefined>(
    (a, b) => (!a || Math.abs(b.after - b.before) > Math.abs(a.after - a.before) ? b : a),
    undefined,
  )
  const maximum = best ? Math.max(1e-10, Math.abs(best.after - best.before)) : 1
  const flips = points.filter((p) => p.winner !== p.a)
  const update = (n: number) => {
    if (!retesting && points.length) {
      choose(Math.max(start, Math.min(start + points.length - 1, n)))
      fail("")
    }
  }
  const direction = (p: SweepPoint) => (p.after === p.before ? "flat" : p.after > p.before ? "up" : "down")
  return (
    <section className="sweep" aria-label="Test across time">
      <h3>{title}</h3>
      <p>
        Apply the same gain{source.applied.length > 1 ? "s" : ""} at {count} steps, one at a time. Each test
        starts from the original text. We measure the probability of {target}.
      </p>
      <div className="sweep-recipe">
        {source.applied.map((a) => (
          <span key={tag(a.unit)}>
            {tag(a.unit)} · {Math.round(a.gain * 100)}%
          </span>
        ))}
      </div>
      {!s && job !== "sweep" && (
        <button type="button" className="primary" disabled={!!job} onClick={() => void studio.sweep()}>
          <Play size={15} />
          Test all {count} steps
        </button>
      )}
      {job === "sweep" && (
        <div className="sweep-busy">
          <LoaderCircle className="spin" size={16} /> Testing {points.length} / {count}
          <button type="button" className="link" disabled={stopping} onClick={() => void studio.stop()}>
            <Square size={13} /> Stop sweep
          </button>
        </div>
      )}
      {r.sweepMessage && <p role="status">{r.sweepMessage}</p>}
      {!!s && (
        <>
          <div className="sweep-matrix">
            <div className="sweep-scale">
              <span>Lower</span>
              <span>Higher</span>
              <span>Winner changed · {flips.length}</span>
            </div>
            <div className="sweep-rows">
              {Array.from({ length: Math.ceil(count / width) }, (_, row) => {
                const base = row * width
                return (
                  <div
                    className="sweep-row"
                    key={base}
                    style={{
                      gridTemplateColumns: "37px repeat(" + Math.min(count, width) + ",minmax(18px,1fr))",
                    }}
                  >
                    <small>{loop ? "× " + (row + 1) : "t " + base}</small>
                    {Array.from({ length: Math.min(count - base, width) }, (_, col) => {
                      const i = base + col,
                        p = points[i]
                      if (!p) return <span key={i} />
                      const pickedNow = p === picked
                      const intensity = Math.sqrt(Math.abs(p.after - p.before) / maximum)
                      return (
                        <button
                          key={i}
                          type="button"
                          aria-pressed={pickedNow}
                          disabled={retesting}
                          aria-label={describe(p)}
                          title={describe(p)}
                          data-step={p.step}
                          className={
                            direction(p) + (p.winner !== p.a ? " changed" : "") + (pickedNow ? " picked" : "")
                          }
                          style={{
                            backgroundColor:
                              "color-mix(in srgb, " +
                              (p.after > p.before ? "#37e2c2" : "#ba93ff") +
                              " " +
                              (6 + 94 * intensity) +
                              "%,#1b2b50)",
                          }}
                          tabIndex={pickedNow ? 0 : -1}
                          onKeyDown={(e) => {
                            const dest: Record<string, number> = {
                              Home: start,
                              End: start + points.length - 1,
                              ArrowLeft: p.step - 1,
                              ArrowRight: p.step + 1,
                              ArrowUp: p.step - width,
                              ArrowDown: p.step + width,
                            }
                            if (!(e.key in dest)) return
                            e.preventDefault()
                            const n = Math.max(start, Math.min(start + points.length - 1, dest[e.key]))
                            update(n)
                            e.currentTarget
                              .closest(".sweep-rows")
                              ?.querySelector<HTMLButtonElement>('[data-step="' + n + '"]')
                              ?.focus()
                          }}
                          onClick={() => update(p.step)}
                        />
                      )
                    })}
                  </div>
                )
              })}
            </div>
            <small>
              {loop
                ? "Each row is one copy. Select a column to compare the same token."
                : "Each cell is one step. Select it to see the result."}{" "}
              Brightness scales with absolute change.
            </small>
          </div>
          {picked && (
            <div className="sweep-read">
              <div>
                <b>t {picked.step}</b>
                <strong>{tokenName(picked.text)}</strong>
                <ArrowRight size={15} />
                <strong>{tokenName(picked.new_text)}</strong>
              </div>
              <div>
                <span>
                  {probability(picked.before)} → {probability(picked.after)}
                </span>
                <b>{delta(picked)}</b>
              </div>
              {aligned.length > 1 && (
                <div className="sweep-pair">
                  {aligned.map((p) => (
                    <button
                      key={p.step}
                      type="button"
                      onClick={() => update(p.step)}
                      aria-pressed={p === picked}
                    >
                      <small>t {p.step}</small>
                      <b>{delta(p)}</b>
                    </button>
                  ))}
                </div>
              )}
              <small>
                {r.sweep && aligned.length > 1 && (
                  <>
                    Winner changed in {aligned.filter((p) => p.a !== p.winner).length} of {aligned.length}{" "}
                    copies.{" "}
                  </>
                )}
                Change in percentage points · IDs {picked.a} → {picked.winner} · replay error{" "}
                {picked.error.toExponential(1)}
              </small>
              {r.sweep && (
                <div className="sweep-actions">
                  <button
                    className="subtle"
                    disabled={!!job || retesting}
                    onClick={() => void action(picked)}
                  >
                    Inspect t {picked.step}
                  </button>
                  {picked.a !== picked.winner && (
                    <button
                      className="primary"
                      disabled={!!job || retesting}
                      onClick={() => void action(picked, true)}
                    >
                      <GitBranch size={15} />
                      Branch at t {picked.step}
                    </button>
                  )}
                </div>
              )}
              {error && <p role="alert">{error}</p>}
            </div>
          )}
          {r.sweep && best && (
            <div className="sweep-peaks">
              <button className="link" onClick={() => update(source.step)}>
                Original test · {source.step}
              </button>
              <button className="link" onClick={() => update(best.step)}>
                Largest shift · {best.step}
              </button>
              {flips.length > 0 && (
                <button
                  className="link"
                  onClick={() => update((flips.find((p) => p.step > step) ?? flips[0]).step)}
                >
                  Next changed winner
                </button>
              )}
            </div>
          )}
          <p>
            Each cell changes a single decision. Create a branch to see what follows. The report beside this
            chart stays at step {r.step}.
          </p>
        </>
      )}
    </section>
  )
}
