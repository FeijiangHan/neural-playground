import { useState } from "react"
import { ArrowRight, Check, ShieldCheck } from "lucide-react"
import { studio, useStudio } from "./studio"
import { Progress } from "./Guide"
import type { Investigation, Recheck } from "./research"
import type { Edit, Run } from "./types"
import { tag, tokenText, signed } from "./format"

function example(run: Run) {
  const count = run.diagnostics?.count
  if (count) {
    if (count.letter === "r")
      return "How many r's are in strawberry?" + (count.observed ? "" : " Reply with just the number.")
    return ""
  }
  if (run.diagnostics?.arithmetic?.rule === "larger")
    return "Which number is larger, 9.11 or 9.9? Reply with just the number."
  return "What is 1100 + 920? Reply with just the number."
}
const outcomes = {
  kept: "The control still passed.",
  broke: "The edit broke a correct answer.",
  unclear: "The edited answer could not be verified.",
  skipped: "No comparable answer.",
}
function Outcome({ test, original }: { test: Recheck; original: Edit }) {
  const e = test.edit
  return (
    <div className="check-result" role="status">
      <h3>{outcomes[test.status]}</h3>
      {e ? (
        <p>
          Qwen answered {test.reported} correctly. We applied the same changes at {test.rule?.toLowerCase()}{" "}
          (step {e.step}).{" "}
          {e.flip ? (
            <>
              The first token changed from “{tokenText(e.before[0])}” to “{tokenText(e.after[0])}”.
            </>
          ) : (
            <>The top token stayed the same.</>
          )}{" "}
          {test.status === "kept" && <>The new answer also passed the check for {test.expected}.</>}
        </p>
      ) : (
        <p>{test.reason}</p>
      )}
      <div className="reply-pair">
        <section>
          <div className="mini-label">Control · original</div>
          <p tabIndex={0} dir="auto">
            {test.before}
          </p>
        </section>
        {e && (
          <section className={test.status === "kept" ? "pass" : "hold"}>
            <div className="mini-label">Control · same edit</div>
            <p tabIndex={0} dir="auto">
              {test.after}
            </p>
          </section>
        )}
      </div>
      {e && (
        <details className="method-note">
          <summary>Compare activity at the two decisions</summary>
          <p>
            Unedited signed activations at the aligned output positions. Differences across prompts do not
            identify a cause.
          </p>
          <div className="signed-table">
            <div>
              <b>Channel</b>
              <b>Original task</b>
              <b>Control</b>
            </div>
            {original.applied.map((v, i) => (
              <div key={i}>
                <span>{tag(v.unit)}</span>
                <span>{signed(v.baseline_value)}</span>
                <span>{signed(e.applied[i].baseline_value)}</span>
              </div>
            ))}
          </div>
          <p>
            Each edit lasted one decision. This second prompt generated independently, with a {test.limit}
            -token budget. Identity error {test.identity_error}. A single passing example cannot establish
            general reliability.
          </p>
        </details>
      )}
    </div>
  )
}
export function RecheckPanel({ run, r, edit }: { run: Run; r: Investigation; edit: Edit }) {
  const { job } = useStudio()
  const suggested = example(run)
  const [text, set] = useState(suggested !== run.prompt.text ? suggested : "")
  const test = r.rechecks?.[0]
  return (
    <details className="method-note safety-check">
      <summary>
        <ShieldCheck size={17} />
        Would this change hurt a correct answer?
      </summary>
      <p>
        Try a separate prompt of the same kind. We check that the model gets it right first. Then we apply all{" "}
        {edit.applied.length} recommended gains at the matching position without searching again.
      </p>
      <form
        className="guide-field"
        onSubmit={(e) => {
          e.preventDefault()
          void studio.recheck(text)
        }}
      >
        <label htmlFor="recheck-task">Control prompt</label>
        <div>
          <input
            id="recheck-task"
            value={text}
            type="text"
            disabled={!!job}
            maxLength={8192}
            dir="auto"
            placeholder="Another question with the same format"
            onChange={(e) => set(e.target.value)}
          />
          <button className="stage-action" disabled={!!job || !text.trim() || text === run.prompt.text}>
            Test control <ArrowRight size={14} />
          </button>
        </div>
      </form>
      {r.recheckProgress && (
        <Progress>
          {r.recheckProgress.phase === "original" ? "Checking the new answer" : "Replaying the edit"} ·{" "}
          {r.recheckProgress.count} tokens
        </Progress>
      )}
      {r.recheckMessage && <p role="status">{r.recheckMessage}</p>}
      {test && (
        <>
          <div className="tested-message">
            <Check size={14} /> {test.prompt}
          </div>
          <Outcome test={test} original={edit} />
        </>
      )}
    </details>
  )
}
