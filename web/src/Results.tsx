import { ArrowRight, Check, ChevronRight, LoaderCircle, RotateCcw, SlidersHorizontal, X } from "lucide-react"
import { useState } from "react"
import { studio, useStudio } from "./studio"
import { caption } from "./research"
import { short, signed, tag } from "./format"
import { Stop } from "./Composer"
import type { Edit, Test } from "./types"

export function preferred(tests: Test[]) {
  return [...tests].sort(
    (a, b) =>
      Number(b.edit.visible) - Number(a.edit.visible) ||
      (b.edit.visible ? a.edit.applied.length - b.edit.applied.length : 0) ||
      a.edit.delta_margin - b.edit.delta_margin,
  )[0]?.edit
}

export function ChangeLabel({ e }: { e: Edit }) {
  const win = e.after.find((t) => t.id === e.winner)!
  return (
    <span className="change-label">
      <b>{short(e.before[0])}</b>
      {e.flip && (
        <>
          <ArrowRight size={14} />
          <strong>{short(win)}</strong>
        </>
      )}
    </span>
  )
}

export function Results() {
  const { search, job, edit } = useStudio()
  const [all, show] = useState(false)
  if (!search) return null
  const { tests, finish, checking, options, plan } = search
  const busy = job === "search"
  const visible = tests.filter((t) => t.edit.visible)
  const flips = tests.filter((t) => t.edit.flip)
  const best = tests.find((t) => t.edit.edit_id === search.recommended)?.edit ?? preferred(tests)
  const available = visible.length ? visible : tests.filter((t) => !t.edit.flip)
  const primary = [...available]
    .sort(
      (a, b) =>
        Number(b.edit === best) - Number(a.edit === best) || a.edit.delta_margin - b.edit.delta_margin,
    )
    .slice(0, 3)
  const top = all ? tests : primary
  const planned = Math.min(options.budget, 2 * plan.length * options.per_type)
  return (
    <section className="results" aria-label="Fork search">
      <div className="panel-heading">
        <div>
          {busy ? <LoaderCircle className="spin" /> : <Check />}
          <strong>
            {busy
              ? "Finding a fork"
              : finish === "stopped"
                ? "Search stopped"
                : finish === "error"
                  ? "Search interrupted"
                  : visible.length
                    ? visible.length + " visible " + (visible.length === 1 ? "flip" : "flips")
                    : "No visible flip in this search"}
          </strong>
        </div>
        {busy ? (
          <Stop label="Cancel" />
        ) : (
          <button
            className="icon"
            onClick={() => studio.patch({ resultsOpen: false })}
            aria-label="Hide tests"
          >
            <X />
          </button>
        )}
      </div>
      <p className="summary" role="status">
        {tests.length} tested{busy ? " / " + options.budget + " max" : ""} · {flips.length} ID changes
        {busy && checking !== undefined
          ? " · Testing step " + checking
          : " · " + new Set(tests.map((t) => t.edit.step)).size + " steps"}
      </p>
      {busy && (
        <progress
          max={Math.max(planned, tests.length, 1)}
          value={tests.length}
          aria-label="Tests completed"
        />
      )}
      {!busy && !plan.length && (
        <p className="note">
          Try a longer answer. A test needs a visible token with a readable continuation.
        </p>
      )}
      {!busy && !visible.length && best && (
        <p className="note">
          The recommended test left the smallest Δ for the original lead. Try a wider search for a visible
          flip.
        </p>
      )}
      {!busy && visible.length > 0 && (
        <p className="note">The suggested flip favors a close call with room to compare what follows.</p>
      )}
      <div className="test-list">
        {top.map(({ edit: e }) => (
          <button
            key={e.edit_id}
            className={"test-result" + (edit?.edit_id === e.edit_id ? " picked" : "")}
            aria-description={"Test at step " + e.step + " " + tag(e.applied[0].unit)}
            onClick={() => studio.openTest(e)}
          >
            <span className="test-step">t {e.step}</span>
            <span className="changes">
              <ChangeLabel e={e} />
              <small>
                {e.applied.length === 1 ? tag(e.applied[0].unit) : e.applied.length + " units · Joint mute"}
              </small>
              {e.applied.length === 1 && caption(e.applied[0].label) && (
                <small className="test-caption">{caption(e.applied[0].label)}</small>
              )}
            </span>
            <span className="score">
              <strong>{e.flip ? (e.visible ? "Flip" : "ID flip") : "Tested"}</strong>Δ{" "}
              {signed(e.delta_margin)}
            </span>
            <ChevronRight size={17} />
          </button>
        ))}
      </div>
      <div className="result-actions">
        {(tests.length > primary.length || all) && (
          <button className="link" onClick={() => show(!all)}>
            {all ? "Show highlights" : "All " + tests.length + " tests"}
          </button>
        )}
        {!busy && (
          <>
            <button className="tiny" onClick={() => studio.patch({ dialog: "options" })}>
              <SlidersHorizontal /> Adjust search
            </button>
            {best && (
              <button className="tiny" onClick={() => studio.openTest(best)}>
                <RotateCcw /> Best test
              </button>
            )}
          </>
        )}
      </div>
      <p className="note">
        Ranked by{" "}
        {options.ranking === "sensitivity"
          ? "activation × gradient of the original lead"
          : "estimated write size"}
        . Each test uses a fresh prefix. Δ is the change in the original lead, in logits.
      </p>
    </section>
  )
}
