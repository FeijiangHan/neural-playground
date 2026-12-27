import { useState } from "react"
import { FlaskConical, RotateCcw } from "lucide-react"
import { studio, useStudio } from "./studio"
import { problem } from "./api"
import { same, signed, num, tag } from "./format"
import { tokenName, probability } from "./LayerMovie"
import type { Investigation, RestoreCandidate, Measurement } from "./research"
import type { Edit } from "./types"

const solo = "downstream gain alone"
const both = "downstream restoration"

export function RestoreTest({
  r,
  source,
  proposal: p,
  inspect,
}: {
  r: Investigation
  source: Edit
  proposal: RestoreCandidate
  inspect: (e: Edit) => void
}) {
  const { job } = useStudio()
  const [busy, setBusy] = useState(false)
  const [error, fail] = useState("")
  const only = r.manualTests?.find((t) => t.reason === solo)?.edit
  const joint = r.manualTests?.find((t) => t.reason === both)?.edit
  const a = tokenName(source.before[0].text)
  const b = tokenName(source.after[0].text)
  const changed = joint?.applied.at(-1)
  const restored = joint?.winner === source.a
  const size = (x: number) => Math.abs(x - p.clean) <= 1e-6 * Math.max(1, Math.abs(p.clean))
  async function test() {
    if (!r.field || busy || job) return
    const id = r.field.study_id
    setBusy(true)
    fail("")
    try {
      for (const include of [false, true]) {
        const main = include ? source.applied.map((c) => ({ ...c.unit, gain: c.gain })) : []
        const changes = [...main, { ...p.unit, gain: p.gain }]
        const result = await studio.studyRequest<{ edit: Edit; measure: Measurement | null }>("edits", id, {
          step: r.step,
          rival: source.b,
          changes,
        })
        const e = result.edit,
          last = e.applied.at(-1)
        if (
          !last ||
          e.step !== source.step ||
          e.position !== source.position ||
          e.a !== source.a ||
          e.b !== source.b ||
          e.applied.length !== changes.length ||
          !changes.every(
            (c, j) => same(c, e.applied[j].unit) && c.gain === e.applied[j].gain && e.applied[j].hits === 1,
          ) ||
          last.baseline_value !== p.clean ||
          last.hook_input !== (include ? p.changed : p.clean) ||
          (include && !size(last.value))
        )
          throw new Error("The proposed signal did not reproduce. Run a fresh investigation.")
        studio.recordStudyTest(id, result, include ? both : solo)
      }
    } catch (e) {
      fail(problem(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="restore-check">
      <div>
        <RotateCcw size={16} />
        <b>Can one later signal bring “{a}” back?</b>
      </div>
      <p>
        Keep the edit. At <b>{tag(p.unit)}</b>, try returning the activation from {num(p.changed)} to{" "}
        {num(p.clean)}.
      </p>
      <details>
        <summary>Why this channel?</summary>
        <p>
          Of {p.eligible.toLocaleString("en-US")} later channels we could restore with a legal gain, this one
          pushed hardest toward “{b}” in the fixed readout ({signed(p.contribution)} logits). The test uses{" "}
          {num(p.gain * 100, 3)}% of its edited input.
        </p>
        <p>
          We also run that gain alone on a clean prefix. This checks what the same multiplier does when the
          first edit is absent.
        </p>
      </details>
      {joint && only && changed && !busy ? (
        <div className="restore-outcome" role="status">
          <b>
            {restored
              ? "Original winner recovered"
              : joint.winner === source.winner
                ? "Edited winner held"
                : "A third token won"}
          </b>
          <div className="restore-rows">
            {[
              { title: "Original", tokens: source.before },
              { title: "First edit", tokens: source.after },
              { title: "Later gain alone", tokens: only.after, edit: only },
              { title: "Both changes", tokens: joint.after, edit: joint },
            ].map(({ title, tokens, edit }) => (
              <div key={title}>
                {edit ? (
                  <button type="button" className="link" disabled={!!job} onClick={() => inspect(edit)}>
                    {title} ↗
                  </button>
                ) : (
                  <span>{title}</span>
                )}
                <b>{tokenName(tokens[0].text)}</b>
                <span>{probability(tokens[0].probability)}</span>
              </div>
            ))}
          </div>
          <p>
            Winner and probability in each pass. The later channel reached {num(changed.value, 5)}. This tests
            one route at one step. Other channels can also affect the result.
          </p>
        </div>
      ) : (
        <button className="restore-run" type="button" disabled={!!job || busy} onClick={test}>
          <FlaskConical size={15} />
          {busy ? "Running both tests…" : "Restore one channel"}
        </button>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  )
}
