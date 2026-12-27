import { useState } from "react"
import { ArrowRight, ChevronDown, FlaskConical, LockKeyhole, Square, Sparkles } from "lucide-react"
import { useStudio, studio } from "./studio"
import { signed, tag } from "./format"
import { probability, tokenName } from "./LayerMovie"
import { TimingChart } from "./Behavior"
import type { Investigation, TransferResult } from "./research"
import type { Edit } from "./types"

function suggestion(r: Investigation, source: string) {
  const zh = /[\u3400-\u9fff]/u.test(source)
  if (r.behavior?.action) return source
  if (r.behavior?.loop)
    return zh ? 'In the deepest cave, she heard an echo. "Hello?' : "钟声在空荡的走廊里回响，滴答，"
  if (r.behavior?.original) return r.behavior.test === "boundary" ? "9*4" : "The capital of France? One word."
  if (r.behavior?.opposite)
    return zh
      ? "在这本故事书里，魔法师的徒弟是个十分"
      : "A prince was sent to judge the contest. The prince was as intelligent as he was"
  return source
}

function LocalTest({ item: t }: { item: TransferResult }) {
  const { job, stopping, analysis } = useStudio()
  const [asked, mark] = useState(false)
  const fixed = t.result,
    local = t.local
  if (!fixed) return null
  if (!local) {
    const progress = analysis?.transferProgress
    return (
      <div className="local-start">
        <small>
          Keep step {fixed.edit.step} and the same target. Qwen can search for different units on this prompt.
        </small>
        {asked && job === "transfer" ? (
          <button type="button" className="subtle" disabled={stopping} onClick={() => void studio.stop()}>
            <Square size={12} />
            Stop search{progress?.phase === "search" ? " · " + progress.count + " tests" : ""}
          </button>
        ) : (
          <button
            type="button"
            className="subtle"
            disabled={!!job}
            onClick={async () => {
              mark(true)
              try {
                await studio.transfer(t.prompt, t)
              } finally {
                mark(false)
              }
            }}
          >
            <Sparkles size={14} />
            Find a local edit
          </button>
        )}
      </div>
    )
  }
  const p = local.preview,
    old = fixed.preview,
    e = local.edit
  const rows = [
    { name: "Fixed", edit: fixed.edit, preview: old, measure: fixed.measure },
    { name: "Local", edit: e, preview: p, measure: local.measure },
  ]
  const measure =
    p?.before_repeated != null
      ? "Tokens in exact repeats"
      : p?.new_timing
        ? "Thinking tokens"
        : local.measure
          ? "Target probability"
          : "Lead in logits"
  const status = p?.new_timing
    ? p.improved
      ? p.same_answer
        ? "Length changed · same answer"
        : "Length changed · check answer"
      : "Length goal unverified"
    : p?.before_repeated != null
      ? p.improved
        ? "Fewer repeated tokens"
        : "Repeat check failed"
      : p
        ? p.improved
          ? "Text check passed"
          : "Text check failed"
        : e?.flip
          ? "Winner changed"
          : "Winner held"
  return (
    <section className="local-test">
      <div>
        <Sparkles size={15} />
        <b>Local search</b>
        <span>{local.trials.length} tests</span>
      </div>
      <small>
        Same input IDs, same baseline and same step {local.step}. The fixed edit was also rechecked.
      </small>
      {!e ? (
        <p>No tested edit improved the score.</p>
      ) : (
        <>
          <b>{measure}</b>
          {rows.map(({ name, edit, preview, measure: m }) => {
            if (!edit) return null
            const text =
              preview?.after_repeated != null
                ? preview.after_repeated
                : preview?.new_timing
                  ? (preview.new_timing.closed ? "" : "≥") + preview.new_timing.length
                  : m
                    ? probability(m.after.mass)
                    : signed(edit.margin_after, 3)
            return (
              <div className="local-row" key={name}>
                <span>{name}</span>
                <strong>{tokenName(edit.after[0].text)}</strong>
                <b>{text}</b>
              </div>
            )
          })}
          <p>{status}</p>
          {e.applied.map((a) => (
            <div className="local-unit" key={tag(a.unit)}>
              <span>{tag(a.unit)}</span>
              <b>{a.gain * 100}%</b>
            </div>
          ))}
          {p?.new_timing ? (
            <small>
              Answer · {p.after || "No answer"}
              {!p.new_timing.eos ? " · incomplete" : ""}
            </small>
          ) : (
            p?.generated && <p className="local-preview">{p.after}</p>
          )}
        </>
      )}
      <details>
        <summary>How Qwen tested this prompt</summary>
        <small>
          {local.qwen_first
            ? "Qwen chose " + tag(local.qwen_first) + " first."
            : "The worker used the estimated order."}{" "}
          Every row is a separate forward test. The last column shows the winner ID.
        </small>
        {local.trials.map((row) => (
          <div className="local-trial" key={row.edit_id} data-chosen={row.edit_id === e?.edit_id}>
            <div>
              <b>
                {row.edit_id === e?.edit_id ? "Selected · " : ""}
                {row.reason}
              </b>
              <br />
              {row.changes.map((a) => tag(a.unit) + " × " + a.gain * 100 + "%").join(", ")}
            </div>
            <b>#{row.winner}</b>
          </div>
        ))}
      </details>
    </section>
  )
}

function Reading({ item: t }: { item: TransferResult }) {
  const data = t.result
  if (!data)
    return (
      <div className="empty-transfer">
        <b>No comparable step</b>
        <p>{t.rule}</p>
        {t.text && <p>{t.text}</p>}
      </div>
    )
  const { edit: e, measure: m, preview: p, goal } = data
  const movement =
    m && goal ? (goal.direction === "avoid" ? -1 : 1) * (m.after.mass - m.before.mass) : -e.delta_margin
  const status = p?.old_timing
    ? p.improved
      ? "Length goal met"
      : "Length goal unverified"
    : p?.before_repeated != null
      ? p.improved
        ? "Fewer repeated tokens"
        : "Repeat check failed"
      : p
        ? p.improved
          ? "Target text changed"
          : "No better text match"
        : e.flip
          ? "Winner changed"
          : "Winner held"
  return (
    <div className="transfer-reading">
      <div className="transfer-verdict">
        <b>{status}</b>
        <span>Step {e.step}</span>
      </div>
      <div className="transfer-choice">
        <b>{tokenName(e.before[0].text)}</b>
        <ArrowRight size={16} />
        <b>{tokenName(e.after[0].text)}</b>
      </div>
      <div className="transfer-score">
        <span>{m ? "Target mass" : "Lead in logits"}</span>
        <b data-direction={movement > 0 ? "up" : "held"}>
          {m
            ? probability(m.before.mass) + " → " + probability(m.after.mass)
            : signed(e.margin_before, 3) + " → " + signed(e.margin_after, 3)}
        </b>
      </div>
      {p?.new_timing && p.old_timing && (
        <TimingChart a={p.old_timing} b={p.new_timing} step={e.step} limit={t.limit} />
      )}
      {p?.before_repeated != null && (
        <div className="transfer-score">
          <span>Repeated tokens · up to {p.steps}</span>
          <b>
            {p.before_repeated} → {p.after_repeated}
          </b>
        </div>
      )}
      {p?.review && p.review.choices.length > 0 && (
        <small>Self-review after hiding the first word · {p.review.verdict}</small>
      )}
      <small>
        {t.rule}.{" "}
        {data.same_signs.every(Boolean)
          ? "All activation signs match."
          : "One or more activation signs differ or are zero."}
      </small>
      {p && !p.old_timing && (
        <div className="preview">
          <p>{p.before || "No visible text"}</p>
          {p.generated ? (
            <p>{p.after || "No visible text"}</p>
          ) : (
            <small>The first token stayed the same. All later greedy decisions are unchanged.</small>
          )}
        </div>
      )}
      <details className="transfer-units">
        <summary>Check the fixed gains</summary>
        {e.applied.map((a) => (
          <div key={tag(a.unit)}>
            <span>
              {tag(a.unit)} · {signed(a.baseline_value, 3)}
            </span>
            <b>{a.gain * 100}%</b>
          </div>
        ))}
      </details>
      <LocalTest item={t} />
    </div>
  )
}

export function Transfer({ r, edit }: { r: Investigation; edit: Edit }) {
  const { job, run, stopping } = useStudio()
  const [draft, type] = useState("")
  const [focus, open] = useState<number>()
  const running = job === "transfer"
  const t = r.transferProgress
  const reports = r.transfers ?? []
  if (!run || !r.field || r.status !== "complete") return null
  const example = suggestion(r, run.prompt.text)
  const heading = t
    ? {
        generate: "Generating a clean answer",
        locate: "Locating a comparable decision",
        test: "Applying the fixed gains",
        check: "Checking the continuation",
        search: "Testing local edits",
        compare: "Checking local continuations",
        baseline: "Following original",
        branch: "Following edit",
      }[t.phase]
    : ""
  return (
    <details className="transfer">
      <summary>
        <FlaskConical size={16} /> Test on another prompt <ChevronDown size={15} />
      </summary>
      <div className="transfer-body">
        <div>
          <LockKeyhole size={14} /> {edit.applied.length} fixed {edit.applied.length === 1 ? "unit" : "units"}{" "}
          · {run.prompt.mode} · {run.finish === "stopped" ? run.steps.length : run.limit} tokens
        </div>
        <p>
          Keep the exact channels and gains. Locate a new step from the clean answer and test once. The
          original stays here.
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (!job && draft.trim()) {
              open(0)
              void studio.transfer(draft)
            }
          }}
        >
          <textarea
            aria-label="New prompt for fixed gains"
            placeholder="Enter another prompt"
            value={draft}
            onChange={(e) => type(e.target.value)}
            rows={2}
            maxLength={8192}
            disabled={!!job}
          />
          <div>
            <button type="button" className="link" disabled={!!job} onClick={() => type(example)}>
              {example === run.prompt.text ? "Edit original" : "Try an example"}
            </button>
            {running ? (
              <button type="button" disabled={stopping} className="stop" onClick={() => void studio.stop()}>
                <Square size={12} fill="currentColor" />
                Stop retest
              </button>
            ) : (
              <button className="primary" type="submit" disabled={!!job || !draft.trim()}>
                Run fixed test <ArrowRight size={14} />
              </button>
            )}
          </div>
        </form>
        {running && t && (
          <div className="transfer-progress" role="status">
            {heading} · {t.count}
            {t.limit ? "/" + t.limit : " tests"}
            {t.limit ? <progress max={t.limit} value={t.count} /> : <progress />}
          </div>
        )}
        {r.transferMessage && <p role="alert">{r.transferMessage}</p>}
        {reports.map((p, i) => (
          <details
            className="transfer-entry"
            key={p.prompt + i}
            open={i === focus}
            onToggle={(e) => {
              if (e.currentTarget.open && focus !== i) open(i)
            }}
          >
            <summary>
              {p.same_prompt ? "Same prompt · " : ""}
              {p.prompt}
            </summary>
            <Reading item={p} />
          </details>
        ))}
      </div>
    </details>
  )
}
