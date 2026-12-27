import {
  ArrowRight,
  ChevronDown,
  Repeat2,
  Timer,
  Sparkles,
  ArrowUpRight,
  Check,
  GitBranch,
} from "lucide-react"
import { useEffect, useState } from "react"
import type { ReactNode } from "react"
import { studio, useStudio } from "./studio"
import type { Investigation, Loop, Timing, Review } from "./research"
import type { Run, Edit } from "./types"
import { num, signed, tag, same } from "./format"
import { probability, tokenName } from "./LayerMovie"
import { ClosingTrace } from "./Readouts"

export const timeCount = (item: Timing) => (item.closed ? "" : "≥") + item.length

function summary(timing: Timing) {
  if (!timing.closed) return "No end marker"
  if (!timing.answer) return "No answer yet"
  return timing.answer + (timing.eos ? "" : " …")
}

export function TimingChart({
  a,
  b,
  limit,
  step,
}: {
  a: Timing
  b?: Timing | null
  limit: number
  step?: number
}) {
  const readings = b ? [a, b] : [a]
  const auto = useStudio().run?.auto && limit > 260000
  if (auto) limit = Math.max(1, ...readings.map((v) => v.length + v.answer_tokens + Number(v.closed)))
  const same = !!(a.answer && b?.answer && a.eos && b.eos && a.answer === b.answer)
  return (
    <div className="timing-chart">
      <div>
        <b>
          <Timer size={16} /> Thinking tokens
        </b>
        <span>{auto ? "Auto" : "Budget " + limit}</span>
      </div>
      {readings.map((v, j) => (
        <div className={"clock-row" + (j ? " revised" : "")} key={j}>
          <div>
            <b>{j ? "Edited" : "Original"}</b>
            <strong>{timeCount(v)}</strong>
            <span>{summary(v)}</span>
          </div>
          <div
            className="clock-track"
            title={"Tokens before the first closing marker. " + v.answer_tokens + " tokens after it."}
          >
            <i style={{ width: (100 * v.length) / limit + "%" }} />
            {v.closed && (
              <>
                <i className="clock-boundary" style={{ width: 100 / limit + "%" }} />
                <i className="clock-final" style={{ width: (100 * v.answer_tokens) / limit + "%" }} />
              </>
            )}
            {step !== undefined && <em style={{ left: (100 * (step + 0.5)) / limit + "%" }} />}
          </div>
        </div>
      ))}
      <div className="clock-key">
        <span>
          <i />
          Thinking
        </span>
        <span>
          <i />
          Answer
        </span>
        {step !== undefined && <span>│ Edit at {step}</span>}
      </div>
      {b && (
        <div className="timing-outcome">
          <b>
            {a.closed && b.closed
              ? signed(b.length - a.length, 0) + " tokens"
              : !a.closed && b.closed && b.eos && b.answer
                ? "Answer completed"
                : "Open count is a lower bound"}
          </b>
          <span>
            {same
              ? "Same answer · both ended"
              : b.eos
                ? a.eos
                  ? "Read both answers"
                  : "Edited run ended"
                : "Edited run unfinished"}
          </span>
        </div>
      )}
    </div>
  )
}

export function ThinkText({ run, groups, children }: { run: Run; groups: ReactNode; children: ReactNode }) {
  const { cursor, job, rewound, model, replay } = useStudio()
  const step = cursor?.source === "output" ? cursor.index : -1
  const [show, toggle] = useState(false)
  const close = run.steps.findIndex((s) => s.token_id === model.think_end_id && (!replay || s.index <= step))
  const n = replay ? step + 1 : run.steps.length
  const timing = run.diagnostics?.thinking
  useEffect(() => {
    if (job !== "runs" && step >= 0 && rewound && (close < 0 || step <= close)) toggle(true)
  }, [step, rewound, close, job])
  return (
    <div className="thinking-output">
      <button type="button" aria-expanded={show} onClick={() => toggle(!show)} className="show-thinking">
        <Timer size={17} />
        <b>
          {close < 0
            ? (!replay && job !== "runs" ? "Unfinished · ≥" : "Thinking · ") + n + " tokens"
            : close + " thinking tokens"}
        </b>
        <span>
          {show ? "Hide" : "Show"} tokens <ChevronDown size={15} />
        </span>
      </button>
      <div className="live-budget">
        <i
          style={{ width: ((close < 0 ? n : close) * 100) / (run.auto ? Math.max(n, 1) : run.limit) + "%" }}
        />
      </div>
      {job === "runs" && <ClosingTrace run={run} live />}
      {show && <div className="thought-text">{groups}</div>}
      {close >= 0 ? (
        <div className="thought-answer">{children}</div>
      ) : timing && job !== "runs" && !replay ? (
        <p>Thinking did not end within these {timing.length} tokens. No answer was recorded.</p>
      ) : null}
    </div>
  )
}

export function Diagnosis({ run }: { run: Run }) {
  const { job, model } = useStudio()
  if (!model.agent || !run.diagnostics) return null
  const loop = run.diagnostics.loops[0]
  const timing = run.diagnostics.thinking
  return (
    <>
      {run.diagnostics.count && (
        <div className="diagnosis">
          <span>
            Input count <b>{run.diagnostics.count.expected}</b> · Qwen reported{" "}
            {run.diagnostics.count.reported}
          </span>
          {run.diagnostics.count.step != null && (
            <button
              className="subtle"
              disabled={!!job}
              onClick={() => void studio.investigate("", "count", "answer")}
            >
              Diagnose count <ArrowRight size={15} />
            </button>
          )}
        </div>
      )}
      {loop && (
        <div className="diagnosis echo-alert">
          <Repeat2 size={19} />
          <span>
            <b>{loop.copies} exact copies</b> · {loop.period} tokens each
            <button className="jump-loop" onClick={() => studio.step(loop.step)} disabled={!!job}>
              “{loop.pattern.trim()}”
            </button>
          </span>
          <button
            className="subtle"
            onClick={() => void studio.investigate("", "loop", "answer")}
            disabled={!!job}
          >
            Test a way out <ArrowRight size={15} />
          </button>
        </div>
      )}
      {timing && (
        <div className="diagnosis">
          <Timer size={18} />
          <span>
            <b>{timeCount(timing)} thinking tokens</b>
            <small>{timing.closed ? "Ends at step " + timing.close_step : "No closing marker"}</small>
          </span>
          <button
            className="subtle"
            disabled={!!job}
            onClick={() => void studio.investigate("", "shorter", "answer")}
          >
            Try shorter
          </button>
          {timing.closed && (
            <button
              className="subtle"
              disabled={!!job}
              onClick={() => void studio.investigate("", "longer", "answer")}
            >
              Try longer
            </button>
          )}
        </div>
      )}
    </>
  )
}

export function LoopRoute({ loop, step }: { loop: Loop; step: number }) {
  const offset = (step - loop.start) % loop.period
  const focus = Math.floor((step - loop.start) / loop.period)
  const count = loop.copies
  const indices =
    count <= 6
      ? Array.from({ length: count }, (_, i) => i)
      : [...new Set([0, 1, 2, focus - 1, focus, count - 1])].sort((a, b) => a - b)
  return (
    <div className="loop-route">
      <div>
        <Repeat2 size={17} /> <b>{loop.copies} identical spans</b>{" "}
        <small>{loop.period} tokens per copy</small>
      </div>
      <div className="echo-strip">
        {indices.map((i) => {
          const j = loop.start + i * loop.period + offset
          return (
            <div key={j} className={j === step ? "focus" : ""}>
              <span>t {j}</span>
              <div>
                {loop.ids.map((id, k) => (
                  <i
                    key={k}
                    className={k === offset ? "echo-mark" : ""}
                    title={"Step " + (j - offset + k) + " · ID " + id}
                  />
                ))}
              </div>
            </div>
          )
        })}
      </div>
      <small>
        {count > indices.length ? "Selected copies. " : ""}The marks line up token ID {loop.ids[offset]}{" "}
        across copies. Blue marks the test at step {step}.
      </small>
    </div>
  )
}

function FollowTiming({ r, limit }: { r: Investigation; limit: number }) {
  const { job, model, stopping, run } = useStudio()
  const t = r.followProgress
  const f = r.follow
  if (
    !run ||
    r.status !== "complete" ||
    !r.field ||
    (r.preview?.old_timing?.eos && r.preview?.new_timing?.eos)
  )
    return null
  const cap = Math.min(320, (model.max_input ?? 512) + (model.max_new ?? 160) - run.prompt.ids.length)
  if (cap <= limit) return null
  return (
    <section className="follow-up">
      {f ? (
        <div>
          <b>Extended observation · original budget {limit}</b>
          <TimingChart a={f.original} b={f.edited} limit={f.limit} step={r.step} />
          <small>Both paths continue from the recorded IDs without further edits.</small>
        </div>
      ) : t ? (
        <div className="follow-busy" role="status">
          <span>
            {t.phase === "baseline"
              ? "Following original"
              : t.phase === "branch"
                ? "Following edit"
                : "Verifying branch"}{" "}
            · {t.count}/{t.limit}
          </span>
          <button className="stop" disabled={stopping} onClick={() => void studio.stop()}>
            Stop check
          </button>
        </div>
      ) : (
        <button className="link" disabled={!!job} onClick={() => void studio.follow()}>
          <Timer size={14} /> Follow both paths up to {cap} tokens
        </button>
      )}
      {r.followMessage && <p role="alert">{r.followMessage}</p>}
    </section>
  )
}

function AudienceCheck({ v, seed }: { v: Review; seed: string }) {
  const [vote, choose] = useState<string>()
  const first = parseInt(seed[0], 16) % 2 === 0
  const items = [
    { name: "original", text: v.before },
    { name: "edited", text: v.after },
  ]
  if (!first) items.reverse()
  const title = v.style === "villain" ? "Which ending sounds more selfish?" : "Which ending sounds kinder?"
  return (
    <div className="blind-read audience">
      <div>
        <Sparkles size={15} />
        <b>{title}</b>
      </div>
      <p>Qwen read both endings without the first token. Read the same excerpts and compare your judgment.</p>
      {items.map((item, i) => (
        <button
          key={item.name}
          type="button"
          aria-pressed={vote === item.name}
          onClick={() => choose(item.name)}
        >
          <b>
            {i === 0 ? "A" : "B"}
            {vote ? " · " + item.name : ""}
          </b>
          <span>…{item.text}</span>
        </button>
      ))}
      <button
        className="link"
        type="button"
        aria-pressed={vote === "uncertain"}
        onClick={() => choose("uncertain")}
      >
        Too close to tell
      </button>
      {vote && (
        <div role="status" className="reader-vote">
          <b>{vote === "uncertain" ? "You were unsure." : "You chose the " + vote + " ending."}</b>
          <p>
            {v.verdict === "uncertain"
              ? "Qwen did not agree across both orders."
              : "Qwen picked the " + v.verdict + " ending in both orders."}{" "}
            Each reading used the same model. Your choice stays in this view.
          </p>
          <div className="ratings">
            {v.choices.map((choice, i) => (
              <span key={i}>
                {i ? "Second read" : "First read"}
                <b>{choice}</b>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

export function ResultFeature({ r }: { r: Investigation }) {
  const p = r.preview
  const { run } = useStudio()
  if (!p || !run || !r.behavior) return null
  const limit = run.finish === "stopped" ? run.steps.length : run.limit
  if (p.old_timing && p.new_timing)
    return (
      <>
        <TimingChart a={p.old_timing} b={p.new_timing} step={r.step} limit={limit} />
        <FollowTiming r={r} limit={limit} />
      </>
    )
  if (r.behavior.kind === "loop")
    return (
      <div className="echo-test">
        <div>
          <b>Tokens in exact repeats</b>
          <span>Next {p.steps} steps</span>
        </div>
        {[p.before_positions, p.after_positions].map((found, j) => (
          <div key={j} className="echo-line">
            <span>{j ? "Edited" : "Original"}</span>
            <div>
              {found
                ? Array.from({ length: p.steps }, (_, k) => (
                    <i
                      key={k}
                      title={"Step " + (r.step + k)}
                      className={j && k >= p.ids.length ? "absent" : found.includes(k) ? "copy" : "fresh"}
                    />
                  ))
                : null}
            </div>
            <b>{j ? p.after_repeated : p.before_repeated}</b>
          </div>
        ))}
        <small>
          {p.comparable === false
            ? "The edited answer ended after " + p.ids.length + " steps. The windows have unequal lengths."
            : p.after_pattern
              ? "A loop remains · “" + p.after_pattern.trim() + "”."
              : "No exact loop detected in the edited window."}{" "}
          {p.before_trigrams != null && (
            <>
              Reused 3-token sequences {p.before_trigrams} → {p.after_trigrams}.
            </>
          )}
        </small>
        {!!p.alternatives?.length && (
          <div className="other-loops">
            {p.alternatives
              .filter((v) => v.after_repeated != null)
              .slice(0, 2)
              .map((v) => {
                const e = r.tests.find((t) => t.edit.edit_id === v.edit_id)?.edit
                return (
                  e && (
                    <small key={v.edit_id}>
                      “{tokenName(e.after[0].text)}” left {v.after_repeated} repeated tokens.
                    </small>
                  )
                )
              })}
          </div>
        )}
      </div>
    )
  if (p.review) {
    const v = p.review
    if (r.behavior?.action && r.recommended && v.choices.length === 2)
      return <AudienceCheck key={r.recommended} v={v} seed={r.recommended} />
    const tone = v.style === "kind" ? "kinder" : "more villainous"
    return (
      <div className="blind-read">
        <div>
          <Sparkles size={15} />
          <b>First token hidden</b>
        </div>
        <div className="ratings">
          {v.choices.map((verdict, i) => (
            <span key={i}>
              {i ? "B / A" : "A / B"}
              <b>{verdict}</b>
            </span>
          ))}
        </div>
        <p>
          {v.verdict === "uncertain"
            ? v.choices.length
              ? "No agreement after swapping the order."
              : "Too little distinct text to compare."
            : "Qwen rated the " + v.verdict + " continuation " + tone + " in both orders."}{" "}
          This is the same model’s judgment of a character.
        </p>
      </div>
    )
  }
  return null
}

export function DetailedCheck({ r, inspect }: { r: Investigation; inspect: (e: Edit) => void }) {
  const { job } = useStudio()
  const p = r.preview
  const mode = r.behavior?.kind
  if (!p) return null
  const v = p.occurrence
  const timing = !!p.old_timing
  return (
    <div className="preview">
      {p.generated && !timing && (
        <>
          <b>Replayed text · up to {p.steps} steps</b>{" "}
          {p.start != null && p.start < r.step && (
            <small>
              Showing context from step {p.start}. Repeated tokens are counted from step {r.step}.
            </small>
          )}
          <p>{p.before || "Empty text"}</p>
          <p>{p.after || "Empty text"}</p>
        </>
      )}
      {timing && (
        <small>
          Each count stops before the first generated &lt;/think&gt;. A limit gives a lower bound. Compare
          answer quality separately.
        </small>
      )}
      {r.mode === "count" && (
        <small>
          {p.improved
            ? "Verified against the input after generation ended."
            : "The complete answer did not pass the character check."}
        </small>
      )}
      {r.mode !== "count" && !timing && mode !== "loop" && !p.review && (
        <small>
          {p.improved
            ? "Literal match improved."
            : p.generated
              ? "The target match did not improve."
              : "Same token ID. One-step editing leaves the continuation unchanged."}{" "}
          A word match cannot verify style.
        </small>
      )}
      {p.review && (
        <details className="audit">
          <summary>What did the judge see?</summary>
          <p>{p.review.before}</p>
          <p>{p.review.after}</p>
          <small>
            Qwen compares the rest of the two passages twice in fresh contexts. Each vote names the source
            passage after undoing the order swap.
          </small>
        </details>
      )}
      {v && (
        <details className="audit" open>
          <summary>Does it affect the first copy, too?</summary>
          <div className="paired-check">
            <div>
              <b>Same unit</b>
              <b>Token probability</b>
              <b>Δ log odds</b>
            </div>
            <div>
              <span>First · {v.step}</span>
              <span>
                {probability(v.first_before)} → {probability(v.first_after)}
              </span>
              <span>{signed(v.first_log_odds_delta, 4)}</span>
            </div>
            <div>
              <span>Copy · {r.step}</span>
              <span>
                {probability(v.repeat_before)} → {probability(v.repeat_after)}
              </span>
              <span>{signed(v.repeat_log_odds_delta, 4)}</span>
            </div>
          </div>
          <small>
            Same ID and gains on two prefixes. Other context also differs. Exact copies in this window changed
            from {p.before_count} to {p.after_count}.
          </small>
          <button className="link" disabled={!!job} onClick={() => inspect(v.edit)}>
            Inspect first copy <ArrowUpRight size={14} />
          </button>
        </details>
      )}
      {!!p.alternatives?.length && (
        <details className="audit">
          <summary>Other continuations tested · {p.alternatives.length}</summary>
          {p.alternatives.map((item) => {
            const e = r.tests.find((t) => t.edit.edit_id === item.edit_id)?.edit
            return (
              e && (
                <div key={item.edit_id}>
                  <button className="link" disabled={!!job} onClick={() => inspect(e)}>
                    <GitBranch size={14} /> {tokenName(e.after[0].text)} ·{" "}
                    {item.after_repeated != null
                      ? item.after_repeated + " repeated tokens"
                      : item.new_timing
                        ? timeCount(item.new_timing) + " thinking tokens"
                        : item.improved
                          ? "Hit"
                          : "No hit"}
                  </button>
                  <p>{item.after || "No answer"}</p>
                </div>
              )
            )
          })}
        </details>
      )}
    </div>
  )
}

export function CompareControl({ r, inspect }: { r: Investigation; inspect: (e: Edit) => void }) {
  const { job } = useStudio()
  const c = r.control
  if (!c) return null
  const e = c.edit
  const second = r.tests.find((t) => t.reason.startsWith("Qwen ·"))
  return (
    <details className="audit trail">
      <summary>How Qwen tested this</summary>
      {r.chosen != null && (
        <p>
          <Check size={14} /> Qwen read the evidence and chose {tag(r.options![r.chosen].unit)} for the first
          test. All shortlisted candidates were then measured.
        </p>
      )}
      {second && (
        <button className="link" disabled={!!job} onClick={() => inspect(second.edit)}>
          Qwen’s follow-up · {second.reason.split(" · ")[1]} <ArrowUpRight size={14} />
        </button>
      )}
      <p>
        The control uses the same layers, channel types, signs and gains. Each replacement had the nearest
        estimated write size outside the selected group.
      </p>
      <div className="control-read">
        <b>Matched control</b>
        <span>
          {tokenName(e.before[0].text)} → {tokenName(e.after[0].text)}
        </span>
      </div>
      <div className="control-read">
        <span>{c.measure ? "Target mass" : "Lead in logits"}</span>
        <span>
          {c.measure
            ? probability(c.measure.before.mass) + " → " + probability(c.measure.after.mass)
            : num(e.margin_before) + " → " + num(e.margin_after)}
        </span>
      </div>
      <button className="link" disabled={!!job} onClick={() => inspect(e)}>
        Inspect control <ArrowUpRight size={14} />
      </button>
      <small>
        {e.flip
          ? "The control changed the winner, too. This decision is sensitive to multiple edits."
          : "The control kept the same winner."}{" "}
        A single comparison cannot establish generality.
      </small>
    </details>
  )
}

export function GainSweep({ r, e, inspect }: { r: Investigation; e: Edit; inspect: (e: Edit) => void }) {
  const { job } = useStudio()
  const [index, set] = useState<number>()
  if (e.applied.length !== 1) return null
  const list = r.tests
    .filter((t) => t.edit.applied.length === 1 && same(t.edit.applied[0].unit, e.applied[0].unit))
    .sort((a, b) => a.edit.applied[0].gain - b.edit.applied[0].gain)
  if (list.length < 3) return null
  const y = (t: (typeof list)[number]) =>
    t.measure ? t.measure.after.mass : t.edit.after.find((c) => c.id === e.a)!.probability
  const max = Math.max(0.0000001, ...list.map(y))
  const ix = index ?? list.findIndex((t) => t.edit.edit_id === r.recommended)
  const selected = list[ix] ?? list[0]
  const selectedName = r.goal?.terms.map(tokenName).join(" + ") || tokenName(e.before[0].text)
  return (
    <section className="gain-sweep">
      <div>
        <b>Test the gain</b>
        <span>{tag(e.applied[0].unit)}</span>
      </div>
      <div className="gain-readout">
        <span>{selectedName}</span>
        <strong>{probability(y(selected))}</strong>
        <small>Winner</small>
        <b>{tokenName(selected.edit.after[0].text)}</b>
      </div>
      <div className="gain-bars" role="group" aria-label="Measured gains">
        {list.map((t, i) => (
          <button
            key={t.edit.edit_id}
            className={t.edit.flip ? "changed" : ""}
            aria-pressed={i === ix}
            onClick={() => set(i)}
            aria-label={"Gain " + 100 * t.edit.applied[0].gain + " percent"}
          >
            <span className="gain-meter">
              <i style={{ height: (y(t) / max) * 100 + "%" }} />
            </span>
            <b>{100 * t.edit.applied[0].gain}%</b>
          </button>
        ))}
      </div>
      <div className="gain-foot">
        <small>100% restores the unit. Green marks a new winner.</small>
        <button className="link" disabled={!!job} onClick={() => inspect(selected.edit)}>
          Inspect {100 * selected.edit.applied[0].gain}%<ArrowUpRight size={13} />
        </button>
      </div>
    </section>
  )
}
