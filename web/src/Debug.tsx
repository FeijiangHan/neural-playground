import { useState } from "react"
import {
  ArrowRight,
  Bug,
  CheckCircle2,
  ChevronRight,
  History,
  Repeat2,
  RotateCcw,
  TimerReset,
  Wrench,
} from "lucide-react"
import { TargetProgress } from "./TargetProgress"
import { GainLimit } from "./GainLimit"
import { studio, useStudio } from "./studio"
import { decisionName, Progress } from "./Guide"
import { RecheckPanel } from "./Recheck"
import { Decision, EditActions, ProbRow, ReturnGreedy } from "./Why"
import { probability, tokenName } from "./LayerMovie"
import { short, tag, num, signed } from "./format"
import type { Edit, Run } from "./types"
import type { Audit, Investigation, Trial } from "./research"

function MatchCheck({ run }: { run: Run }) {
  const d = run.diagnostics!
  const count = d.count
  const math = d.arithmetic
  const problem = count ?? math
  if (!problem) return null
  const known = problem.reported != null
  const mismatch = known && (count ? count.expected !== count.reported : math?.status === "mismatch")
  const n = problem.position
  return (
    <div className="story-summary">
      <div className="story-eyebrow">
        <Bug size={16} />
        Independent check {problem.step != null && <span>Step {problem.step}</span>}
      </div>
      <h2>
        {!known
          ? "We need a clearer result."
          : mismatch
            ? count
              ? "I count " + count.expected + ". Qwen counted " + count.reported + "."
              : "Expected " + math!.expected + ". Qwen wrote " + math!.reported + "."
            : "The " + (count ? "count" : "number") + " checks out."}
      </h2>
      {count ? (
        <>
          <div className="letter-check" role="group" aria-label="Character comparison">
            {[["Input", count.word], ...(count.observed ? [["Qwen", count.observed]] : [])].map(
              ([name, value]) => (
                <div key={name}>
                  <span>{name}</span>
                  {Array.from(value).map((ch, i) => (
                    <b
                      key={i}
                      className={(ch === count.letter ? "is-match" : "") + (i + 1 === n ? " first-miss" : "")}
                    >
                      {ch}
                      <small>{i + 1}</small>
                    </b>
                  ))}
                </div>
              ),
            )}
          </div>
          <p>
            “{count.letter}” appears {count.positions.length ? "at " + count.positions.join(", ") : "nowhere"}{" "}
            in “{count.word}”.{" "}
            {n && count.observed ? (
              <>
                The first difference in the list is at letter {n}. Qwen wrote “{count.observed[n - 1]}” where
                the input has “{count.target}”.
              </>
            ) : (
              mismatch && <>Only the result could be checked. We cannot locate an earlier counting mistake.</>
            )}
          </p>
        </>
      ) : (
        <p>
          {math?.rule === "larger"
            ? "The larger number in " + math.expression + " is " + math.expected
            : math?.expression + " = " + math?.expected}
          .{" "}
          {!known
            ? "The independent check needs a complete number or equation."
            : n
              ? "The first different digit is at position " + n + "."
              : "The check compares numerical values."}
        </p>
      )}
      {mismatch && problem.step == null && (
        <p>
          The mismatch does not line up with one editable token. Pick a piece of the answer to test a
          correction below.
        </p>
      )}
    </div>
  )
}

function AuditPlot({ audit, edit, report }: { audit: Audit; edit: Edit; report: Investigation }) {
  const { job, branch } = useStudio()
  const [active, set] = useState(() => edit.applied.map((_, i) => i))
  const row = audit.rows.find(
    (r) => r.included.length === active.length && r.included.every((j) => active.includes(j)),
  )!
  const rows = audit.rows
  const smallest = edit.flip ? rows.find((v) => v.winner === edit.winner) : undefined
  const units = edit.applied.length
  const alternatives =
    report.goal?.source === "replacement" && report.preview?.improved
      ? rows.filter(
          (candidate) =>
            candidate.edit &&
            candidate.included.length === units - 1 &&
            candidate.winner !== edit.winner &&
            candidate.text.trim() &&
            !candidate.text.includes("�") &&
            !candidate.edit.after[0].special,
        )
      : []
  const singles = rows.filter((v) => v.included.length === 1 && v.winner === edit.winner)
  const pairs = rows.filter((v) => v.included.length === 2 && v.winner === edit.winner)
  const label =
    report.goal?.source === "repeat"
      ? "Repeated token"
      : report.goal?.source === "decision"
        ? "Original token"
        : "Target start"
  const target = report.goal?.terms.join(" / ")
  const probabilitySelected = row.p_target ?? row.p_original
  const control = report.control?.measure?.after.mass
  const d = audit.direct
  const p = report.preview
  const replay = branch && row.edit && branch.edit.edit_id === row.edit.edit_id ? branch : undefined
  const sameEnding =
    replay?.finish === "eos" &&
    p?.generated &&
    replay.ids.length === edit.step + p.ids.length &&
    p.ids.every((id, i) => id === replay.ids[edit.step + i])
  const passed = sameEnding && p?.improved && (report.mode === "count" || report.mode === "calculation")
  return (
    <div className="audit-box">
      <div className="chapter-title">
        <div className="mini-label">{rows.length} actual replays · Same step</div>
        <h3>
          {!edit.flip
            ? "The leader held in the recommended test."
            : units === 1
              ? "How much did this channel matter?"
              : !singles.length
                ? "No single change was enough."
                : "A single change was enough."}
        </h3>
        <p>
          {smallest && units > 1 && (
            <>
              Of the {units} individual changes, {singles.length} produced the same winning token as the full
              set. {pairs.length} of the {(units * (units - 1)) / 2} pairs did too.{" "}
            </>
          )}
          Toggle a change to see the recorded result for that combination.
        </p>
      </div>
      {alternatives.length > 0 && (
        <section className="switch-winners" aria-label="Other measured winners">
          <strong>One gain away</strong>
          <p>Reset one gain to 100% and keep the others as recommended. Tap again to restore the group.</p>
          <div>
            {alternatives.map((trial) => {
              const omitted = edit.applied.find((_, i) => !trial.included.includes(i))!
              return (
                <button
                  key={tag(omitted.unit)}
                  disabled={!!job}
                  aria-pressed={row === trial}
                  onClick={() => set(row === trial ? edit.applied.map((_, i) => i) : trial.included)}
                >
                  <b dir="auto">{tokenName(trial.text)}</b>
                  <span>{tag(omitted.unit)} at 100%</span>
                </button>
              )
            })}
          </div>
        </section>
      )}
      <div className="audit-main">
        <div className="unit-switches">
          {edit.applied.map((a, i) => (
            <button
              disabled={!!job}
              key={i}
              aria-pressed={active.includes(i)}
              onClick={() => set(active.includes(i) ? active.filter((j) => j !== i) : [...active, i])}
            >
              <i />
              <b>{tag(a.unit)}</b>
              <span>{active.includes(i) ? Math.round(a.gain * 10000) / 100 : 100}%</span>
            </button>
          ))}
          <div className="chip-list">
            <button disabled={!!job || !active.length} onClick={() => set([])}>
              Original
            </button>
            {smallest && smallest.included.length < units && (
              <button disabled={!!job} onClick={() => set(smallest.included)}>
                Smallest match
              </button>
            )}
            <button
              disabled={!!job || active.length === units}
              onClick={() => set(edit.applied.map((_, i) => i))}
            >
              All on
            </button>
          </div>
        </div>
        <div className="audit-readout" aria-live="polite">
          <div>
            Leading token <b key={row.winner}>{tokenName(row.text)}</b>
          </div>
          <div className="probability-stack">
            <div className="mini-label">
              {label} {target && <>“{target}”</>}
            </div>
            <ProbRow name="Original" p={rows[0].p_target ?? rows[0].p_original} />
            <ProbRow name="Selected" p={probabilitySelected} tone="teal" />
            {control != null && <ProbRow name="Control¹" p={control} tone="gray" />}
          </div>
        </div>
      </div>
      <p className="quiet">
        The switches show the next token only.{" "}
        {control != null && (
          <>
            ¹ Control always uses all {units} gains on other channels matched by layer, type, sign and
            approximate write size.{" "}
          </>
        )}
        The automatic check above uses all {units} changes.
      </p>
      {row.edit && (
        <div className="subset-replay">
          {sameEnding ? (
            <p className="matched-suffix" role="status">
              <CheckCircle2 size={17} />
              {passed ? "This selection passed too. " : "Same ending. "}All {p.ids.length} token IDs from this
              step match the full test.
            </p>
          ) : (
            <p>
              This selection gives “{tokenName(row.text)}”.{" "}
              {replay?.finish === "eos"
                ? "The ending differs from the full test. No separate check has been made."
                : "You can generate a new ending with just these changes."}
            </p>
          )}
          <EditActions edit={row.edit} label="Replay this selection" />
        </div>
      )}
      {d && (
        <details className="method-note writes-note">
          <summary>What contributed to the original lead?</summary>
          <p>
            “{short(edit.before[0])}” led “{short(d.target)}” by {num(d.gap)} logits. The embedding
            contributed {signed(d.embedding)}, attention outputs {signed(d.ov)} and MLP neurons{" "}
            {signed(d.mlp)}. The selected combination now gives a gap of {signed(row.target_gap!)}.
          </p>
          <div className="signed-table">
            <div>
              <b>Channel</b>
              <b>Direct write</b>
              <b>Test alone Δ</b>
            </div>
            {edit.applied.map((a, i) => {
              const single = rows.find((v) => v.included.length === 1 && v.included[0] === i)!
              return (
                <div key={i}>
                  <span>{tag(a.unit)}</span>
                  <span>{signed(d.selected[i])}</span>
                  <span>{signed(single.target_gap! - d.gap)}</span>
                </div>
              )
            })}
          </div>
          <p>
            A positive direct write favors the original token. The next column shows the change in the same
            gap after a fresh single-channel intervention. Negative changes reduce the original lead. Later
            layers can amplify or cancel an earlier write.
          </p>
          <p>
            We hold the final normalization scale fixed to add up clean writes. Reconstruction error{" "}
            {num(d.error)}. The comparison uses one fixed target ID ({d.target.id}) ranked #{d.target.rank} on
            the original run. Probability bars can include more than one token spelling.
          </p>
        </details>
      )}
      <details className="method-note">
        <summary>How to interpret the test</summary>
        <p>
          100% preserves a channel, 0% silences it, and a higher value amplifies it. All switches use the
          exact gains in the tested set. Probability sums the allowed first token IDs
          {report.goal && " (" + report.goal.ids.join(", ") + ")"}. The model then chooses the single highest
          score.
        </p>
        <p>
          The original run and all trials use the same prefix. The identity run changed logits by at most{" "}
          {num(rows[0].max_change)}. The largest replay error across subsets was{" "}
          {num(Math.max(...rows.map((s) => s.replay_error)))}. This search can find ways to influence the
          decision. It cannot identify a unique faulty neuron.
        </p>
        {edit.applied.map((a) => (
          <p key={tag(a.unit)}>
            {tag(a.unit)} · {signed(a.hook_input)} → {signed(a.value)} ·{" "}
            {a.label?.fires || a.label?.writes || a.label?.attends || "No signed description"}
          </p>
        ))}
      </details>
    </div>
  )
}

// Render only simple bold spans in the comparison. Keep exact token pieces in
// the interactive answer and both branch views, including Markdown delimiters.
function readable(text: string) {
  return text
    .split(/(\*\*[^*\n]+\*\*)/g)
    .map((chunk, i) => (i % 2 ? <strong key={i}>{chunk.slice(2, -2)}</strong> : chunk))
}

function Report({ run, r }: { run: Run; r: Investigation }) {
  const { job } = useStudio()
  const best = r.tests.find((t) => t.edit.edit_id === r.recommended)
  const p = r.preview
  const checked = r.mode === "count" || r.mode === "calculation"
  const verified = p?.improved && checked
  const loop = r.mode === "loop"
  const term = r.goal?.terms[0]
  const view = r.view
  const a = view?.a
  const show = checked || r.mode === "replace"
  const suffix =
    r.mode === "calculation"
      ? run.groups
          .filter((g) => g.end <= r.step)
          .map((g) => g.text)
          .join("")
      : ""
  const opening =
    r.mode === "replace"
      ? "Reference"
      : loop
        ? "Exact repetition"
        : r.mode === "shorter"
          ? "Thinking time"
          : "One-step test"
  const title = verified
    ? "The new answer passed the check."
    : p?.improved
      ? r.mode === "replace"
        ? "The new text matches your reference."
        : loop
          ? "Fewer repeated tokens."
          : "The thinking step finished earlier."
      : checked
        ? "No complete fix verified."
        : r.mode === "replace"
          ? "Your reference was not reached."
          : "No improvement verified."
  if (r.status === "busy")
    return (
      <>
        <Progress>
          {r.auditProgress
            ? "Checking combinations · " + r.auditProgress.join(" of ")
            : r.stage === "verified"
              ? "Summarizing the evidence…"
              : r.stage === "checking"
                ? "Generating and checking continuations…"
                : r.tests.length
                  ? "Testing changes · " + r.tests.length + " measured"
                  : r.view
                    ? "Searching for channels…"
                    : "Replaying the original decision…"}
        </Progress>
        <TargetProgress r={r} />
      </>
    )
  if (r.status === "error" || r.status === "stopped")
    return (
      <div className="chapter-title">
        <h3>{r.status === "error" ? "Test interrupted" : "Test stopped"}</h3>
        <p role="status">{r.error || "The original reply is intact."}</p>
        <button
          className="soft-action"
          disabled={!!job}
          onClick={() => {
            if (r.mode === "replace") void studio.debug("replace", r.request?.targets[0], r.start)
            else void studio.debug()
          }}
        >
          <RotateCcw /> Try again
        </button>
      </div>
    )
  return (
    <section className="debug-report">
      <div className="chapter-title">
        <div className="mini-label">
          {opening} · {r.tests.length} interventions at step {r.step}
        </div>
        <h3 className={p?.improved ? "success-title" : "held-title"}>
          {p?.improved ? <CheckCircle2 size={21} /> : <History size={21} />}
          {title}
        </h3>
        {best && a && <Finding r={r} best={best} />}
        {!best && (
          <p>
            None of these trials improved the target probability. This search covers a small part of the
            model.
          </p>
        )}
        {r.mode === "replace" && (
          <p>
            The reference “{term}” came from you. This checks the start of the continuation, without verifying
            factual accuracy.
          </p>
        )}
        {p && loop && (
          <p>
            {p.before_repeated} repeated tokens became {p.after_repeated} in the comparison window. Repeated
            text can be intentional.
          </p>
        )}
        {p?.new_timing && (
          <p>
            Thinking changed from {p.old_timing?.closed ? "" : "at least "}
            {p.old_timing?.length} to {p.new_timing.closed ? "" : "at least "}
            {p.new_timing.length} tokens.{" "}
            {p.same_answer
              ? "The two complete answers matched."
              : "An unchanged final answer was not verified."}
          </p>
        )}
      </div>
      <TargetProgress r={r} />
      {p && (
        <div className="preview-box reply-pair">
          <section>
            <div className="mini-label">
              {r.mode === "calculation" ? "Original number" : show ? "Original from here" : "Original window"}
            </div>
            <p tabIndex={0} dir="auto">
              {readable(suffix + p.before || "End of text")}
            </p>
          </section>
          <section className={p.improved ? "pass" : "hold"}>
            <div className="mini-label">
              {!p.generated
                ? "Same greedy continuation"
                : r.mode === "calculation"
                  ? "Regenerated result"
                  : show
                    ? "Regenerated from here"
                    : "Edited window"}
            </div>
            <p tabIndex={0} dir="auto">
              {readable(suffix + p.after || "End of text")}
            </p>
          </section>
        </div>
      )}
      {best && <EditActions edit={best.edit} label={verified ? "Replay the fix" : "Replay this change"} />}
      {best && r.audit && <AuditPlot key={best.edit.edit_id} audit={r.audit} edit={best.edit} report={r} />}
      {checked && best && <RecheckPanel run={run} r={r} edit={best.edit} />}
      {view && (
        <details className="method-note debug-layers">
          <summary>
            <ChevronRight size={15} />
            Trace the original choice across layers
          </summary>
          <Decision view={view} run={run} step={r.step} edit={best?.edit} />
        </details>
      )}
      {r.note && (
        <details className="method-note">
          <summary>Full explanation and trials</summary>
          <p dir="auto">{r.note}</p>
          <button
            className="soft-action"
            disabled={!!job}
            onClick={() => {
              studio.switchView("lab")
              studio.step(r.step)
              studio.openAgent()
            }}
          >
            Open the investigation in Lab <ArrowRight size={15} />
          </button>
        </details>
      )}
    </section>
  )
}

function Finding({ r, best }: { r: Investigation; best: Trial }) {
  const v = r.view!
  const t = best.measure
  const e = best.edit
  const first = v.rows.findLastIndex((x) => x.winner !== v.a.id) + 1
  const word = short(v.a)
  const name = r.goal?.terms[0]
  const next = short(e.after[0])
  const audit = r.audit,
    direct = audit?.direct
  const idx =
    direct?.selected.reduce((best, v, i) => (Math.abs(v) > Math.abs(direct.selected[best]) ? i : best), 0) ??
    0
  const single = audit?.rows.find((v) => v.included.length === 1 && v.included[0] === idx)
  return (
    <>
      {direct && single && e.applied.length > 1 && (
        <p>
          One channel in layer {e.applied[idx].unit.layer} directly favored “
          {direct.selected[idx] > 0 ? word : short(direct.target)}”. Changing it alone put the target at{" "}
          {probability(single.p_target!)}.{" "}
          {single.winner === e.a
            ? "“" + word + "” still led."
            : "“" + tokenName(single.text) + "” became the leader."}
        </p>
      )}
      <p>
        “{word}” led from layer {first} through the final readout.{" "}
        {t && (
          <>
            Changing {e.applied.length === 1 ? "one channel" : e.applied.length + " channels"} moved the
            chance of starting “{name}” from <b>{probability(t.before.mass)}</b> to{" "}
            <b>{probability(t.after.mass)}</b>.{" "}
          </>
        )}
        {e.flip ? <>The top token changed to “{next}”. </> : <>“{word}” stayed ahead. </>}
        {r.mode === "count" && r.preview?.improved && (
          <>
            We checked the regenerated count
            {r.preview.steps > 0 && studio.state.run?.diagnostics?.count?.observed
              ? " and the full letter list"
              : ""}{" "}
            after Qwen finished.
          </>
        )}
        {r.mode === "calculation" && !r.preview?.improved && e.flip && r.goal?.ids.includes(e.winner) && (
          <>The edited digit is right, but the full number failed the check.</>
        )}
      </p>
    </>
  )
}

function ManualTest({ run, initial }: { run: Run; initial?: number }) {
  const { job, selectedWord } = useStudio()
  const [term, change] = useState("")
  const index = selectedWord ?? initial
  const choices = run.groups.filter((g) => !!g.text.trim())
  const clicked = choices.findIndex((g) => g.start === index)
  const pos = clicked < 0 ? 0 : clicked
  const start = choices[pos]?.start ?? 0
  const e = run.steps[start]
  const selected = decisionName(run, start)
  const finish = run.groups
    .filter((g) => g.start >= start)
    .map((g) => g.text)
    .join("")
    .trimStart()
  const expected = term.trim()
  const duplicate =
    !!expected &&
    finish.startsWith(expected) &&
    (finish.length === expected.length ||
      !(/[a-zA-Z0-9_]$/.test(expected) && /[a-zA-Z0-9_]/.test(finish[expected.length])))
  return (
    <div className="manual-check">
      <div className="chapter-title">
        <h3>What should it have said?</h3>
        <p>
          Select the first incorrect piece of the original answer. Type what you expected there. Qwen will try
          up to four channels at that step, then check the actual continuation.
        </p>
      </div>
      <div className="manual-picker" aria-label="Choose the first mistake" role="group">
        {choices.map((g) => (
          <button
            key={g.start}
            disabled={!!job}
            aria-pressed={start === g.start}
            onClick={() => studio.focusWord(g.start)}
            title={"Step " + g.start}
          >
            {g.text.trim()}
          </button>
        ))}
      </div>
      <form
        className="guide-field"
        onSubmit={(ev) => {
          ev.preventDefault()
          if (term.trim() && !duplicate) void studio.debug("replace", term.trim(), start)
        }}
      >
        <label htmlFor="wanted-term">
          Instead of “{selected}” at step {start}, start with
        </label>
        <div>
          <input
            id="wanted-term"
            maxLength={48}
            dir="auto"
            value={term}
            onChange={(ev) => change(ev.target.value)}
            placeholder="Expected word or phrase"
          />
          <button className="stage-action" disabled={!!job || !term.trim() || duplicate}>
            <Wrench size={15} />
            Test change
          </button>
        </div>
        <GainLimit target disabled={!!job} />
      </form>
      {duplicate ? (
        <p className="quiet">That already matches the original answer.</p>
      ) : (
        <div className="chip-list">
          <span>Suggestions · you can type any word</span>
          {e.top
            .filter((x) => !x.special && x.id !== e.token_id && x.text.trim() && !x.text.includes("�"))
            .slice(0, 3)
            .map((t) => (
              <button key={t.id} onClick={() => change(t.text.trim())}>
                {short(t)} · {probability(t.probability)}
              </button>
            ))}
        </div>
      )}
      <p className="quiet">
        Your reference guides the experiment only. The prompt, recorded prefix and model weights stay intact.
      </p>
    </div>
  )
}

export function Debug({ run }: { run: Run }) {
  const { analysis, job, selectedWord } = useStudio()
  const r = analysis?.request?.audit && analysis.run_id === run.run_id ? analysis : undefined
  const d = run.diagnostics
  const objective = d?.count?.step != null ? "count" : d?.arithmetic?.step != null ? "calculation" : undefined
  const loop = d?.loops?.[0]
  const thinking = d?.thinking
  const available = run.groups.some((g) => !!g.text.trim())
  const hasCheck = !!(d?.count || d?.arithmetic)
  return (
    <>
      {hasCheck ? (
        <MatchCheck run={run} />
      ) : (
        <div className="story-summary">
          <div className="story-eyebrow">
            <Bug size={16} />
            Debug this answer
          </div>
          <h2>
            {loop
              ? "I found a repeated passage."
              : thinking
                ? "Check where thinking stops."
                : "What looks wrong?"}
          </h2>
          <p>
            {loop
              ? "“" + loop.pattern.slice(0, 92) + "” repeats " + loop.copies + " times."
              : thinking
                ? "Qwen used " + (thinking.closed ? "" : "at least ") + thinking.length + " thinking tokens."
                : "There’s no automatic fact check for this prompt. You can test a correction below."}
          </p>
        </div>
      )}
      <div className="story-body">
        {run.sampling ? (
          <ReturnGreedy />
        ) : (
          <>
            {objective && (!r || r.mode !== objective) && (
              <button className="stage-action" disabled={!!job} onClick={() => void studio.debug(objective)}>
                Test the correction <ArrowRight size={15} />
              </button>
            )}
            {loop && (
              <button className="soft-action" disabled={!!job} onClick={() => void studio.debug("loop")}>
                <Repeat2 size={16} />
                Test fewer repeats
              </button>
            )}
            {thinking && thinking.length > 0 && (
              <button className="soft-action" disabled={!!job} onClick={() => void studio.debug("shorter")}>
                <TimerReset size={16} /> Test a shorter thought
              </button>
            )}
            {r && <Report run={run} r={r} key={r.field?.study_id ?? "progress"} />}
            {(!job || job === "investigate") && available && (
              <div className={r ? "more-checks" : ""}>
                {r && r.mode !== "replace" ? (
                  <details className="method-note manual-choice">
                    <summary>Test a different correction</summary>
                    <ManualTest run={run} initial={selectedWord ?? r.step} />
                  </details>
                ) : (
                  <ManualTest run={run} initial={selectedWord ?? r?.step} />
                )}
              </div>
            )}
            {!available && <p>No visible words to select. Try another prompt or a longer run.</p>}
          </>
        )}
      </div>
    </>
  )
}
