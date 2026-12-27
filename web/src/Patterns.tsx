import { useEffect, useRef, useState } from "react"
import {
  ArrowRight,
  Check,
  ChevronDown,
  ChevronUp,
  Layers,
  Minus,
  Plus,
  Scale,
  Sparkles,
  X,
} from "lucide-react"
import { tokenName } from "./LayerMovie"
import { Progress, decisionName, reduced } from "./Guide"
import { EditActions, odds } from "./Why"
import { studio, useStudio } from "./studio"
import {
  initialSet,
  presetIndex,
  suggestedSet,
  type Triple,
  type Experiment,
  type Contrast,
} from "./contrast"
import { pct, signed, num, tag } from "./format"
import type { Run } from "./types"
import type { Reading } from "./reading"
import examples from "./contrasts.json"

const blank: Triple = { target: "", near: "", other: "" }
const keys = ["target", "near", "other"] as const
function SetEditor({ experiment, update }: { experiment: Experiment; update: (x: Experiment) => void }) {
  const { job } = useStudio()
  const { rows, holdout } = experiment
  function change(i: number, k: string, v: string) {
    update({ ...experiment, rows: rows.map((r, j) => (j === i ? { ...r, [k]: v } : r)) })
  }
  return (
    <div className="set-editor">
      <label>
        Pattern
        <input
          disabled={!!job}
          maxLength={120}
          value={experiment.concept}
          onChange={(e) => update({ ...experiment, concept: e.target.value })}
        />
      </label>
      <div className="editor-head">
        <b>Target</b>
        <b>Control A</b>
        <b>Control B</b>
      </div>
      {rows.map((row, i) => (
        <div key={i}>
          {(i === 0 || i === rows.length - holdout) && (
            <strong className="set-divider">{i === 0 ? "Find candidates" : "Check on new examples"}</strong>
          )}
          <div className="triple">
            <span>{i + 1}</span>
            {keys.map((k, j) => (
              <label key={k}>
                <span>{["Target", "Control A", "Control B"][j]}</span>
                <textarea
                  value={row[k]}
                  disabled={!!job}
                  dir="auto"
                  rows={2}
                  maxLength={240}
                  aria-label={"Row " + (i + 1) + " " + k}
                  onChange={(e) => change(i, k, e.target.value)}
                />
              </label>
            ))}
            <button
              aria-label={"Delete row " + (i + 1)}
              className="icon"
              disabled={!!job || rows.length <= 6 + holdout}
              onClick={() => update({ ...experiment, rows: rows.filter((_, j) => i !== j) })}
            >
              <X size={14} />
            </button>
          </div>
        </div>
      ))}
      <div className="story-row">
        <button
          className="soft-action"
          disabled={!!job || rows.length >= 16}
          onClick={() => update({ ...experiment, rows: [...rows, { ...blank }] })}
        >
          <Plus size={15} />
          Add row
        </button>
        <label>
          Hold out{" "}
          <select
            disabled={!!job}
            value={holdout}
            onChange={(e) => update({ ...experiment, holdout: Number(e.target.value) })}
          >
            {[2, 3, 4, 5, 6]
              .filter((k) => rows.length >= 6 + k)
              .map((k) => (
                <option key={k}>{k}</option>
              ))}
          </select>{" "}
          rows
        </label>
      </div>
    </div>
  )
}

const ideas = [
  {
    title: "Gratitude",
    name: "Gratitude for someone's help",
    near: "Someone helped in a neutral report",
    other: "Complimenting someone without saying thanks",
  },
  {
    title: "Apologies",
    name: "Apologizing for a mistake",
    near: "Reporting a mistake in a neutral way",
    other: "Expressing sympathy for a loss",
  },
  {
    title: "中文示例",
    name: "感谢别人帮了自己",
    near: "只客观描述别人做过的事",
    other: "单纯赞美别人的表现",
  },
]
function Propose({ use }: { use: (e: Experiment) => void }) {
  const { draft, job } = useStudio()
  const [name, setName] = useState(draft?.concept ?? "")
  const [near, setNear] = useState(draft?.controls.near ?? "")
  const [other, setOther] = useState(draft?.controls.other ?? "")
  const chinese = /[\u3400-\u9fff]/.test(name)
  const example = chinese ? ideas[2] : ideas[0]
  const fields = [name, near, other].map((s) => s.toLowerCase().trim())
  const ready = fields.every(Boolean) && new Set(fields).size === 3
  const matches =
    draft?.concept === name.trim() &&
    draft?.controls.near === near.trim() &&
    draft?.controls.other === other.trim()
  const rows = draft?.rows ?? []
  return (
    <div className="draft-offer">
      <div className="chip-list draft-seeds">
        <span>Start with an idea</span>
        {ideas.map((v) => (
          <button
            key={v.title}
            disabled={!!job}
            onClick={() => {
              setName(v.name)
              setNear(v.near)
              setOther(v.other)
            }}
          >
            {v.title}
          </button>
        ))}
      </div>
      <form
        className="guide-field"
        onSubmit={(e) => {
          e.preventDefault()
          if (ready) void studio.suggestSet(name.trim(), { near: near.trim(), other: other.trim() })
        }}
      >
        <label htmlFor="concept-request">What behavior should the examples show?</label>
        <div>
          <input
            disabled={!!job}
            id="concept-request"
            value={name}
            maxLength={120}
            placeholder={example.name}
            dir="auto"
            onChange={(e) => setName(e.target.value)}
          />
        </div>
        <div className="draft-contrasts">
          <label>
            Control A
            <input
              disabled={!!job}
              type="text"
              dir="auto"
              value={near}
              placeholder={example.near}
              maxLength={120}
              onChange={(e) => setNear(e.target.value)}
            />
          </label>
          <label>
            Control B
            <input
              disabled={!!job}
              type="text"
              dir="auto"
              value={other}
              placeholder={example.other}
              maxLength={120}
              onChange={(e) => setOther(e.target.value)}
            />
          </label>
        </div>
        <p className="quiet">
          Give three distinct descriptions. Keep the topic for A and change the intent. For B, keep the tone
          but change the situation.
        </p>
        <button className="soft-action" disabled={!!job || !ready}>
          <Sparkles size={15} /> Draft rows
        </button>
      </form>
      <p className="quiet">
        Qwen suggests new sentences in a separate chat. Check that only the first example in each row fits
        your idea. The model can mislabel controls.
      </p>
      {draft?.status === "busy" && (
        <Progress>
          Writing examples · {["Target", "Control A", "Control B", "Matching rows"][draft.phase ?? 0]}
        </Progress>
      )}
      {matches && draft?.error && <p role="alert">{draft.error}</p>}
      {matches && draft && draft.status !== "busy" && (
        <p>
          {rows.length} rows available for “{draft.concept}”.{" "}
          {rows.length < 8 ? "Fill any empty rows before testing." : ""}
        </p>
      )}
      <div className="chip-list">
        {matches && draft && draft.status !== "busy" && !!rows.length && (
          <button
            disabled={!!job}
            onClick={() =>
              use({
                concept: draft.concept,
                position: "reply",
                rows: [
                  ...rows,
                  ...Array.from({ length: Math.max(0, 8 - rows.length) }, () => ({ ...blank })),
                ],
                holdout: Math.max(2, rows.length - 6),
              })
            }
          >
            Review draft <ArrowRight size={15} />
          </button>
        )}
        <button
          disabled={!!job}
          onClick={() =>
            use({
              concept: name,
              position: "reply",
              holdout: 2,
              rows: Array.from({ length: 8 }, () => ({ ...blank })),
            })
          }
        >
          Write my own rows
        </button>
      </div>
    </div>
  )
}

function Results({ c, run }: { c: Contrast; run: Run }) {
  const [selected, pick] = useState(0)
  const board = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!board.current) return
    board.current.focus({ preventScroll: true })
    board.current.scrollIntoView({ block: "start", behavior: reduced() ? "instant" : "smooth" })
  }, [c])
  const [example, choose] = useState<number>()
  const { candidates, results, trials, request } = c
  if (!results || !candidates) return null
  const a = candidates[selected]
  const { holdout, output, input, probe } = results[selected]
  const t = trials[selected]
  const pairs = [...a.discovery.pairs, ...holdout.pairs]
  const n = a.discovery.pairs.length
  const m = pairs.length - n
  const active =
    example ??
    (pairs.findIndex((p, i) => i >= n && p.gap <= 0) < 0
      ? n
      : pairs.findIndex((p, i) => i >= n && p.gap <= 0))
  const e = pairs[active]
  const maximum = Math.max(1e-12, ...pairs.flatMap((p) => p.values.map(Math.abs)))
  const probeMax = Math.max(1e-12, ...(probe?.values ?? []).map(Math.abs))
  const winner = decisionName(run, request.step)
  const cue = c.cue
  const cueHits = c.cue_outcomes?.filter(Boolean).length ?? 0
  return (
    <div className="pattern-result" tabIndex={-1} ref={board} role="region" aria-label="Search results">
      <div className="chapter-title">
        <div className="mini-label">
          {request.concept} · {c.width?.toLocaleString("en-US")} channels searched
        </div>
        <h3>
          {a.unit.kind === "mlp" ? "A neuron" : "An attention channel"} in layer {a.unit.layer} separated{" "}
          {holdout.wins} of {m} new sets.
        </h3>
        <div className="verdict-line">
          {probe && (
            <div>
              <span>Your prompt</span>
              <strong>{probe.gap > 0 ? "Beat both controls" : "No clear match"}</strong>
            </div>
          )}
          {t ? (
            <>
              <div>
                <span>Mute at step {request.step}</span>
                <strong>{t.edit.flip ? "The leader changed" : "Still “" + winner + "”"}</strong>
              </div>
              <div>
                <span>Chance of “{winner}”</span>
                <strong>
                  {pct(odds(t.edit, "before"), 2)} → {pct(odds(t.edit, "after"), 2)}
                </strong>
              </div>
            </>
          ) : (
            <div>
              <span>Sampled run</span>
              <strong>Read only</strong>
            </div>
          )}
        </div>
        <p>
          {a.score == null
            ? "You brought this channel from the input view."
            : "Ranked using the first " + n + " sets alone."}{" "}
          {a.direction === 1 ? "Higher" : "Lower"} readings favor the target. It beat both controls on{" "}
          {a.discovery.wins} of the {n} search rows.
        </p>
      </div>
      <div className="pattern-board" aria-label="All candidates">
        {candidates.map((v, i) => (
          <button
            key={tag(v.unit)}
            onClick={() => {
              pick(i)
              choose(undefined)
            }}
            aria-pressed={selected === i}
          >
            <span>
              {v.score == null ? "Input pick" : i + 1 + ". " + (v.reference ? "Input pick" : "Search")}
            </span>
            <b>{tag(v.unit)}</b>
            <strong>
              {results[i].holdout.wins}/{m} new
            </strong>
          </button>
        ))}
      </div>
      <div className="feature-caption">
        <span>Catalog hypothesis · {a.direction === 1 ? "positive" : "negative"} sign</span>
        <b>{a.label?.fires || a.label?.attends || a.label?.writes || "No description for this sign."}</b>
        <small>Looked up after selection. The description can disagree with this test.</small>
      </div>
      {probe && request.controls && (
        <div className="contrast-chart prompt-check">
          <div className="mini-label">Your prompt · excluded from the search</div>
          <h3>
            {probe.gap > 0
              ? "Your message stood out from both alternatives."
              : "Your message did not stand out from both alternatives."}
          </h3>
          <div className="triple-bars">
            {probe.values.map((v, i) => (
              <div key={i}>
                <span>
                  <small>{["You", "Control A", "Control B"][i]}</small>
                  <b dir="auto">{[run.prompt.text, request.controls!.near, request.controls!.other][i]}</b>
                </span>
                <div className="split-bar">
                  <i
                    style={{
                      width: (Math.abs(v) / probeMax) * 50 + "%",
                      left: v >= 0 ? "50%" : undefined,
                      right: v < 0 ? "50%" : undefined,
                    }}
                  />
                </div>
                <code>{signed(v)}</code>
              </div>
            ))}
          </div>
          <p className="quiet">
            {request.position === "reply"
              ? "We measured these three messages just before each reply."
              : "We measured these three messages at the last input token."}{" "}
            Bars share a scale within this chart.{" "}
            {probe.gap > 0
              ? "The channel distinguishes these particular examples."
              : "The proposed pattern may not fit this input."}{" "}
            This cannot tell us whether a model feels anything.
          </p>
        </div>
      )}
      <div className="cue-check">
        <h3>Could one token explain the result?</h3>
        {cue ? (
          <p>
            A simple rule picked the target in{" "}
            <strong>
              {cueHits} of {m}
            </strong>{" "}
            new sets. The channel picked it in{" "}
            <strong>
              {holdout.wins} of {m}
            </strong>
            .
            {cueHits >= holdout.wins && cueHits > 0
              ? " A single token did at least as well here. Try varying the wording."
              : holdout.wins > cueHits
                ? " More complex wording patterns could still explain the difference."
                : " Neither test separated a new set."}
          </p>
        ) : (
          <p>
            No single input token separated even one search row. Combinations of words could still explain the
            result.
          </p>
        )}
        <details className="method-note">
          <summary>See the word test</summary>
          {cue && (
            <p>
              Pick the only sentence {cue.present ? "with" : "without"} “{tokenName(cue.text)}” (ID {cue.id}).
              It worked in {cue.discovery} of {n} search rows.{" "}
              {c.cue_outcomes && (
                <>
                  In the new rows the rule{" "}
                  {c.cue_outcomes[active - n] != null
                    ? "and the channel " +
                      (c.cue_outcomes[active - n] === e.gap > 0 ? "agreed" : "disagreed") +
                      " on row " +
                      (active + 1) +
                      "."
                    : "was tested on the same examples."}
                </>
              )}
            </p>
          )}
          <p>
            We tried presence and absence of each visible token ID in the search rows. We kept the rule with
            the most strict wins before testing new rows. This comparison cannot rule out other shortcuts or
            tell us which cues the model actually used.
          </p>
        </details>
      </div>
      <div className="contrast-chart">
        <div className="set-outcomes">
          {[
            ["Discovery", 0, n],
            ["New examples", n, pairs.length],
          ].map(([name, start, stop]) => (
            <div key={name}>
              <div className="mini-label">{name}</div>
              <div>
                {pairs.map(
                  (v, i) =>
                    i >= Number(start) &&
                    i < Number(stop) && (
                      <button
                        key={i}
                        className={v.gap > 0 ? "win" : "miss"}
                        title={request.rows[i].target}
                        aria-pressed={active === i}
                        aria-label={"Row " + (i + 1) + (v.gap > 0 ? " separated" : " missed")}
                        onClick={() => choose(i)}
                      >
                        {v.gap > 0 ? <Check size={15} /> : <Minus size={15} />}
                        <span>{i + 1}</span>
                      </button>
                    ),
                )}
              </div>
            </div>
          ))}
        </div>
        <p className="quiet">
          Select a row. A check means the target beat both controls. A dash includes ties.
        </p>
        <div className="triple-bars" key={active}>
          {e.values.map((v, i) => (
            <div key={i}>
              <span>
                <small>{["Target", "Control A", "Control B"][i]}</small>
                <b dir="auto">{request.rows[active][keys[i]]}</b>
              </span>
              <div className="split-bar">
                <i
                  style={{
                    width: (Math.abs(v) / maximum) * 50 + "%",
                    left: v >= 0 ? "50%" : undefined,
                    right: v < 0 ? "50%" : undefined,
                  }}
                />
              </div>
              <code>{signed(v)}</code>
            </div>
          ))}
        </div>
        <p className="quiet">
          Row {active + 1} {e.gap > 0 ? "passed" : "missed"} · signed advantage {signed(e.gap)}.{" "}
          {request.position === "reply"
            ? "We measured at the start of each reply."
            : "We measured at the last visible input token."}
        </p>
      </div>
      <div className="chapter-title">
        <h3>Did this channel make Qwen say “{winner}”?</h3>
        {t ? (
          <p>
            Muting it at reply step {request.step}{" "}
            {t.edit.flip ? "changed the leading token." : "left the same token in first place."} The
            probability of “{winner}” went from <strong>{pct(odds(t.edit, "before"), 2)}</strong> to{" "}
            <strong>{pct(odds(t.edit, "after"), 2)}</strong>.{" "}
            {t.control && <>A similar-sized control gave {pct(odds(t.control, "after"), 2)}. </>}The test
            covers one decision in this reply.
          </p>
        ) : (
          <p>Sampled runs use read-only comparisons.</p>
        )}
      </div>
      {t && <EditActions edit={t.edit} />}
      {t && !t.edit.flip && (
        <button
          className="link next-test"
          onClick={() => {
            studio.patch({ chapter: "test" })
            document.querySelector(".story-tabs")?.scrollIntoView({ block: "start" })
          }}
        >
          See the strongest change we tested <ArrowRight size={15} />
        </button>
      )}
      <details className="method-note">
        <summary>Positions, score and limitations</summary>
        <p>
          The search ranks each signed channel by its average advantage over the closer competitor, divided by
          its root mean square activation with a projection-specific noise floor. We keep two MLP neurons and
          two attention outputs, then measure them on the reserved rows.{" "}
          {a.score != null && <>Search score {num(a.score)}. </>}Rows {n + 1}–{pairs.length} were excluded
          from ranking.
        </p>
        <p>
          In your prompt we measured {signed(input)} at position {c.input_position}. At the selected decision
          the same channel had activation {signed(output)} at position {c.output_position}.{" "}
          {t && <>Identity error {num(t.identity_error)}.</>}
        </p>
        <p>
          With so many candidates a good match can occur by chance. The examples are few and share wording.
          Their scores describe this set only. They cannot establish human-like understanding or feelings.
        </p>
        <p>
          Row {active + 1} positions ·{" "}
          {c.observed[active].positions
            .map((v, i) => v + " (" + c.observed[active].tokens[i].replaceAll("\n", "↵") + ")")
            .join(", ")}
          .
        </p>
      </details>
    </div>
  )
}

export function Patterns({ run, r }: { run: Run; r: Reading }) {
  const { experiment, contrast, job, inspectInput, channel = 0 } = useStudio()
  const [custom, toggle] = useState(!experiment && presetIndex(run) == null)
  const [editor, expand] = useState(false)
  const [reviewed, confirm] = useState(false)
  const data = experiment ?? suggestedSet(run)
  const matched = examples.find(
    (v, i) => v.name === data.concept && JSON.stringify(initialSet(i).rows) === JSON.stringify(data.rows),
  )
  const [sample] = data.rows
  const item = (inspectInput ?? r.input)?.units[channel]
  const ready =
    data.concept.trim() &&
    data.rows.every((row) => keys.every((k) => row[k].trim())) &&
    (!data.controls || (data.controls.near.trim() && data.controls.other.trim()))
  const reset = (e: Experiment) => {
    studio.patch({ experiment: e, contrast: undefined })
    confirm(false)
  }
  const busy = job === "contrast"
  return (
    <>
      <div className="chapter-title">
        <h3>What does a channel respond to?</h3>
        <p>
          Find a signal that separates a target from two near misses. Then check it on examples the search
          never saw. Each sentence is a separate input.
        </p>
      </div>
      <div className="chip-list" role="group" aria-label="Contrast examples">
        {examples.map((x, i) => (
          <button
            key={x.name}
            aria-pressed={!custom && x.name === data.concept}
            disabled={!!job}
            onClick={() => {
              toggle(false)
              expand(false)
              reset(suggestedSet(run, i))
            }}
          >
            {x.short}
          </button>
        ))}
        <button
          disabled={!!job}
          aria-pressed={custom}
          onClick={() => {
            if (custom) document.querySelector<HTMLInputElement>("#concept-request")?.focus()
            else toggle(true)
          }}
        >
          <Sparkles size={14} />
          Custom set
        </button>
      </div>
      {custom ? (
        <Propose
          use={(value) => {
            reset(value)
            expand(true)
            toggle(false)
          }}
        />
      ) : (
        <>
          <div className="example-card">
            <div className="caption-line">
              <Scale size={17} />
              <strong>{data.concept || "New examples"}</strong>
            </div>
            {!editor && (
              <div className="example-three">
                {keys.map((k, i) => (
                  <div key={k}>
                    <span>{["Target", "Control A", "Control B"][i]}</span>
                    <b dir="auto">{sample[k]}</b>
                    <small>
                      {
                        [
                          data.concept,
                          matched?.near || "Related example",
                          matched?.other || "Alternative example",
                        ][i]
                      }
                    </small>
                  </div>
                ))}
              </div>
            )}
            {editor && <SetEditor experiment={data} update={reset} />}
            <div className="probe-controls">
              <label>
                <input
                  type="checkbox"
                  disabled={!!job}
                  checked={!!data.controls}
                  onChange={(e) =>
                    reset({ ...data, controls: e.target.checked ? { near: "", other: "" } : undefined })
                  }
                />{" "}
                Also compare my prompt with two extra controls
              </label>
              {data.controls && (
                <div>
                  {(["near", "other"] as const).map((k, i) => (
                    <input
                      type="text"
                      key={k}
                      disabled={!!job}
                      maxLength={240}
                      aria-label={"Extra control " + (i + 1)}
                      dir="auto"
                      placeholder={i ? "Change the object" : "Change the attitude"}
                      value={data.controls![k]}
                      onChange={(e) =>
                        reset({ ...data, controls: { ...data.controls!, [k]: e.target.value } })
                      }
                    />
                  ))}
                </div>
              )}
            </div>
            <div className="set-settings">
              <button className="link" disabled={!!job} onClick={() => expand(!editor)}>
                {editor ? "Hide examples" : "Review all " + data.rows.length * 3 + " sentences"}
                {editor ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
              </button>
              <label>
                Measure{" "}
                <select
                  aria-label="Comparison position"
                  disabled={!!job}
                  value={data.position}
                  onChange={(e) => reset({ ...data, position: e.target.value as Experiment["position"] })}
                >
                  <option value="reply">Before the reply</option>
                  <option value="last">Last input token</option>
                </select>
              </label>
            </div>
          </div>
          {!matched && (
            <label className="confirm-pattern">
              <input
                type="checkbox"
                disabled={!!job}
                checked={reviewed}
                onChange={(e) => confirm(e.target.checked)}
              />{" "}
              I checked the target and both controls in each row.
            </label>
          )}
          {busy ? (
            <Progress>
              {!contrast?.candidates
                ? "Finding candidates"
                : !contrast.results
                  ? "Checking new examples"
                  : "Testing on your reply"}{" "}
              ·{" "}
              {contrast?.results
                ? contrast.trials.length + " of " + contrast.candidates?.length + " mutes"
                : (contrast?.observed.length ?? 0) + " of " + data.rows.length + " rows"}
            </Progress>
          ) : (
            <div className="story-row">
              <button
                className="stage-action"
                disabled={!!job || !ready || (!matched && !reviewed)}
                onClick={() => {
                  expand(false)
                  void studio.compareSet({ ...data, step: r.step!, reference: item?.unit })
                }}
              >
                <Layers size={16} />
                {contrast?.status === "complete" ? "Run search again" : "Find channels"}{" "}
                <ArrowRight size={16} />
              </button>
              <p className="quiet">
                {data.rows.length - data.holdout} discovery rows · {data.holdout} new rows
              </p>
            </div>
          )}
          {contrast?.status === "stopped" && <p role="status">Search stopped. No partial rankings shown.</p>}
          {contrast?.error && <p role="alert">{contrast.error}</p>}
          {contrast?.status === "complete" && <Results c={contrast} run={run} />}
        </>
      )}
    </>
  )
}
