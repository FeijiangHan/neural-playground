import { useState } from "react"
import {
  ArrowRight,
  ArrowUp,
  AudioWaveform,
  ChevronRight,
  FlaskConical,
  GitBranch,
  Layers3,
  Microscope,
  RotateCcw,
  Scale,
  VolumeX,
} from "lucide-react"
import { studio, useStudio } from "./studio"
import { short, num, pct, signed, tag, tokenText } from "./format"
import { LayerMovie, probability, tokenName } from "./LayerMovie"
import type { Reading } from "./reading"
import type { Candidate, Edit, Run } from "./types"
import type { Readout } from "./research"
import { Progress, ComparisonReply, decisionName, reduced } from "./Guide"
import { Inputs } from "./InputMap"
import { Patterns } from "./Patterns"
import { suggestedSet } from "./contrast"

export function ProbRow({ name, p, tone = "" }: { name: string; p: number; tone?: string }) {
  return (
    <div className={"prob-row " + tone}>
      <span>{name}</span>
      <div>
        <i style={{ width: p * 100 + "%" }} />
      </div>
      <b>{probability(p)}</b>
    </div>
  )
}

function candidateName(t: Candidate, rival: Candidate) {
  if (t.special || !t.text.trim()) return tokenName(t.text)
  return short(t) === short(rival) ? tokenText(t) : short(t)
}
export function odds(edit: Edit, key: "before" | "after", id = edit.a) {
  return edit[key].find((t) => t.id === id)!.probability
}

export function EditActions({ edit, label = "See the other reply" }: { edit: Edit; label?: string }) {
  const { job, branch } = useStudio()
  const again = branch?.edit.edit_id === edit.edit_id
  return (
    <>
      <div className="story-row">
        {edit.flip && (
          <button disabled={!!job} className="stage-action" onClick={() => void studio.replayEdit(edit)}>
            <GitBranch size={17} />
            {again ? "Replay again" : label}
            <ArrowRight size={16} />
          </button>
        )}
        <button
          className="soft-action"
          disabled={!!job}
          onClick={() => {
            studio.switchView("lab")
            studio.openTest(edit, true)
          }}
        >
          <FlaskConical size={16} /> Adjust in Lab
        </button>
      </div>
      <ComparisonReply editId={edit.edit_id} />
    </>
  )
}

export function ReturnGreedy() {
  const { run, job } = useStudio()
  return (
    <div className="bridge">
      <div>
        <h3>This answer used sampling.</h3>
        <p>
          You can inspect its activations. For a repeatable intervention, generate a new answer by always
          picking the highest score.
        </p>
      </div>
      <button
        className="stage-action"
        disabled={!!job}
        onClick={() => {
          if (!run) return
          studio.patch({
            text: run.prompt.text,
            mode: run.prompt.mode,
            sampling: undefined,
            length: run.auto ? 0 : run.limit,
          })
          void studio.generateAndCheck()
        }}
      >
        <RotateCcw size={16} /> Run greedy
      </button>
    </div>
  )
}

export function Decision({ view, run, step, edit }: { view: Readout; run: Run; step: number; edit?: Edit }) {
  const { model } = useStudio()
  const count = 1 + Object.keys(model.lenses ?? {}).length
  const a = view.a,
    b = view.b
  const end = view.rows.at(-1)!
  const first = view.rows.findLastIndex((v) => v.winner !== end.winner) + 1
  const prev = view.rows[first - 1]
  const d = view.attribution
  return (
    <>
      <div className="chapter-title">
        <h3>
          {run.sampling
            ? "What was most likely?"
            : count > 1
              ? "When does “" + tokenName(a.text) + "” reach the top ten?"
              : first === end.layer
                ? "The logit lens changed leaders at the last layer."
                : first === 0
                  ? "The same token led every logit readout."
                  : "The logit lens kept its leader from layer " + first + "."}
        </h3>
        <p>
          {count === 1 && prev && (
            <>
              At layer {prev.layer}, the logit lens favored “{tokenName(prev.leader)}”.{" "}
            </>
          )}
          The final layer ranked “{tokenName(end.leader)}” first.{" "}
          {run.sampling && <>The sampler picked “{decisionName(run, step)}”. </>}
          {count > 1
            ? "Drag across the chart or tap a lens under First top 10 to compare " + count + " estimates."
            : "Drag across the chart to see the earlier guesses."}
        </p>
      </div>
      <LayerMovie view={view} key={step} edit={edit} />
      <details className="method-note">
        <summary>What an earlier guess means</summary>
        <p>
          The logit lens applies the final normalization and vocabulary projection to the hidden state after
          each layer. {count > 1 && "The other lenses transform that state first. "}
          {count > 1 && prev && (
            <>
              At L{prev.layer}, the logit lens still favored “{tokenName(prev.leader)}”.{" "}
            </>
          )}
          Early leaders can be unrelated fragments. The model actually chooses at the end. Layer and step
          numbers start at zero.
        </p>
        <p>
          Reply step {step}, prefix position {view.position}. ID {a.id} ({tokenText(a)}) vs ID {b.id} (
          {tokenText(b)}). The largest final-layer logit error was {num(view.end_error)}.
        </p>
        {d && (
          <p>
            In the recorded gap of {signed(d.gap)}, the embedding contributes {signed(d.embedding)}, MLP
            writes contribute {signed(d.mlp)} and attention outputs contribute {signed(d.ov)} with the final
            normalization scale held fixed. Reconstruction error {num(d.error)}. Removing a write may also
            change later computations.
          </p>
        )}
      </details>
    </>
  )
}

function Intervention({ r }: { r: Reading }) {
  const [choice, setChoice] = useState(r.recommended)
  const { job, run } = useStudio()
  const e = r.trials.find((t) => t.edit.edit_id === choice)!.edit
  const control = choice === r.recommended ? r.control : null
  const a = e.before[0]
  const winner = e.after[0]
  const after = odds(e, "after")
  const active = choice === r.recommended
  const word = candidateName(a, winner)
  const [before, next] = contextualPair(run!, e.step, a, winner)
  const units = e.applied.length
  return (
    <div className="intervention">
      <div className="chapter-title">
        <h3>
          {e.flip
            ? e.visible
              ? "One step changed the reply."
              : "The winning ID changed."
            : "The same token stayed first."}
        </h3>
        <p>
          We set {units === 1 ? "one output channel" : units + " output channels"} to zero for step {e.step}.
          The model saw exactly the same prompt and reply so far.
        </p>
      </div>
      <div className="transfer-stage">
        <div className="transfer-swap">
          <span>
            <small>Original</small>
            <b>{before}</b>
          </span>
          <ArrowRight />
          <span>
            <small>After mute</small>
            <b>{next}</b>
          </span>
        </div>
        <div className="probability-stack">
          <div className="mini-label">Probability of “{word}”</div>
          <ProbRow name="Original" p={a.probability} />
          <ProbRow name="Muted" p={after} tone="teal" />
          {control && <ProbRow name="Control" p={odds(control, "after")} tone="gray" />}
        </div>
      </div>
      <div className="tested-caption">
        {e.applied.map((x) => (
          <div key={tag(x.unit)}>
            <span>
              <VolumeX size={14} />
              {tag(x.unit)}
            </span>
            <span>{signed(x.hook_input)} → 0</span>
          </div>
        ))}
      </div>
      <p className="quiet">
        {e.flip ? (
          <>
            The new leader “{next}” had {probability(winner.probability)} probability.{" "}
          </>
        ) : (
          <>An unchanged first ID gives the same greedy continuation. </>
        )}
        {control ? (
          <>
            Muting a different set of similar-sized signals{" "}
            {control.flip ? "also changed the leading token." : "kept the original leader."}
          </>
        ) : null}{" "}
        This test applies to this decision only.
      </p>
      <EditActions edit={e} />
      <details className="method-note">
        <summary>Compare all {r.trials.length} actual tests</summary>
        <p>
          We tested two MLP and two attention channels, ranked by{" "}
          {r.trials[0].reason === "size" ? "write size" : "local sensitivity to muting"}. If none changed
          visible text, we tried combinations that reduced the original probability. The highlighted test
          prioritizes a visible change, then the largest drop.
        </p>
        <div className="trial-list">
          {r.trials.map(({ edit }) => (
            <button
              key={edit.edit_id}
              disabled={!!job}
              aria-pressed={e.edit_id === edit.edit_id}
              onClick={() => setChoice(edit.edit_id)}
            >
              <span>{edit.applied.map((x) => tag(x.unit)).join(" + ")}</span>
              <b>
                {pct(odds(edit, "after"), 2)} <ChevronRight size={13} />
              </b>
            </button>
          ))}
        </div>
        {e.applied.map(
          (x) =>
            x.label && (
              <p key={tag(x.unit)}>
                Catalog suggestion for {tag(x.unit)} · {x.label.writes || x.label.fires || x.label.attends}
              </p>
            ),
        )}
        <p>
          At position {e.position} the original leader was {tokenText(a)} (ID {a.id}). After the change the
          leader was {tokenText(winner)} (ID {winner.id}). Each projection hook ran once. Clean replay error{" "}
          {num(e.replay_error)}.{" "}
          {active && (
            <>
              At 100% gain the maximum logit change was {num(r.identity_error!)}.{" "}
              {control && (
                <>
                  The control matches layer, projection, sign and approximate write size. It used{" "}
                  {control.applied.map((x) => tag(x.unit)).join(", ")}.
                </>
              )}
            </>
          )}
        </p>
      </details>
    </div>
  )
}

const chapters = [
  { key: "input", label: "Input", title: "Read input", icon: AudioWaveform },
  { key: "pattern", label: "Pattern", title: "Test a pattern", icon: Scale },
  { key: "layers", label: "Layers", title: "Trace layers", icon: Layers3 },
  { key: "test", label: "Change", title: "Change a signal", icon: VolumeX },
] as const

// Display short contractions with their common prefix. The probabilities always
// refer to the next token alone, conditioned on that prefix.
export function contextualPair(run: Run, step: number, a: Candidate, b: Candidate) {
  const names = [candidateName(a, b), candidateName(b, a)]
  const left = run.groups.find((g) => g.end === step)?.text.trim()
  if (
    left &&
    /^[A-Za-z]{1,15}$/.test(left) &&
    [a, b].some((t) => /^['’](m|re|ve|ll|d|s|t)$/i.test(t.text)) &&
    [a, b].every((t) => t.text.trim() && !t.special && !t.text.includes("�"))
  )
    return [left + a.text, left + b.text]
  return names
}

function Overview({ r, run }: { r: Reading; run: Run }) {
  const { experiment, contrast, job, observing, inspectInput, channel = 0, chapter } = useStudio()
  const proposed = suggestedSet(run)
  const canTest = proposed.controls && !experiment && !contrast && chapter === "input"
  const { a, b, rows } = r.view!
  const win = rows.at(-1)!
  const shift = rows.findLast((row) => row.winner !== win.winner)
  const e = r.trials.find((t) => t.edit.edit_id === r.recommended)?.edit
  const word = candidateName(a, b)
  const [base, rival] = contextualPair(run, r.step!, a, b)
  const [first, last] = e ? contextualPair(run, r.step!, a, e.after[0]) : ["", ""]
  return (
    <div className="story-summary">
      <div className="story-eyebrow">
        <Microscope size={16} />
        Why this answer <span>Step {r.step}</span>
      </div>
      <h2>
        {run.sampling
          ? "Qwen sampled “" + word + "”."
          : r.reason === "echo"
            ? "Qwen echoed “" + word + "”."
            : "Why “" + base + "” over “" + rival + "”?"}
      </h2>
      <p>
        {r.role?.message && <>Qwen classified your message as {r.role.message}. </>}
        {r.role?.reply && <>Its reply {r.role.reply}. </>}
        {run.sampling ? "Before sampling, " : "At this step, "}Qwen gave “{base}”{" "}
        <strong>{probability(a.probability)}</strong> and “{rival}”{" "}
        <strong>{probability(b.probability)}</strong>.
        {shift && a.rank === 1 && (
          <>
            {" "}
            {shift.layer + 1 === win.layer
              ? "The last layer put it ahead."
              : "It stayed ahead from layer " + (shift.layer + 1) + "."}
          </>
        )}
        {e?.flip && (
          <>
            {" "}
            Muting {e.applied.length === 1 ? "one channel" : e.applied.length + " channels"} changed{" "}
            {e.visible ? (
              <>
                “{first}” to “{last}”.
              </>
            ) : (
              "the top token ID."
            )}
          </>
        )}
      </p>
      {canTest && (
        <div className="test-invite">
          <button
            className="link"
            disabled={!!job || observing != null}
            onClick={() => {
              studio.patch({ chapter: "pattern" })
              const input = inspectInput ?? r.input
              void studio.compareSet({ ...proposed, step: r.step!, reference: input?.units[channel]?.unit })
            }}
          >
            <Scale size={15} /> Test for affection <ArrowRight size={15} />
          </button>
          <span>Compare 36 sentences. A pattern can’t prove feelings.</span>
        </div>
      )}
      {r.role && (
        <details className="role-note">
          <summary>How we described the reply</summary>
          <p>
            Qwen classified up to 320 characters of the message and {r.role.inspected} reply tokens separately
            from this run. We kept only labels it chose twice, with the choices in reverse order. This is a
            reading of the text. It cannot reveal feelings, intent or internal causes.
          </p>
        </details>
      )}
    </div>
  )
}
export function Why({ run }: { run: Run }) {
  const { story: r, job, chapter = "input", observing } = useStudio()
  if (!r || r.run_id !== run.run_id) return null
  if (r.status === "stopped" || r.status === "error")
    return (
      <div className="story-body">
        <h3>{r.status === "stopped" ? "Reading stopped" : "Reading interrupted"}</h3>
        <p>{r.error || "The original answer is intact."}</p>
        <button
          className="soft-action"
          disabled={!!job}
          onClick={() => void studio.why(r.request.step, chapter, true)}
        >
          <RotateCcw />
          Try again
        </button>
      </div>
    )
  if (r.status === "busy" || !r.view || r.step == null)
    return (
      <div className="story-body">
        <Progress>
          {r.step == null
            ? "Choosing a word to follow…"
            : !r.input
              ? "Tracing the input · " + r.signals.length + " of " + r.steps.length
              : !r.view
                ? "Reading the layers…"
                : r.trials.length
                  ? "Testing real changes · " + r.trials.length + " measured"
                  : "Checking the recorded decision…"}
        </Progress>
        {r.step != null && (
          <div className="step-wait">
            {r.steps.map((i) => (
              <b key={i} className={r.signals.some((s) => s.step === i) ? "measured" : ""}>
                {decisionName(run, i)}
              </b>
            ))}
          </div>
        )}
      </div>
    )
  const idx = chapters.findIndex((x) => x.key === chapter)
  const next = chapters[idx + 1]
  return (
    <div key={r.step}>
      <Overview r={r} run={run} />
      <div className="story-tabs" role="group" aria-label="Explore the answer">
        <button
          type="button"
          className="to-reply"
          aria-label="Scroll to the original reply"
          title="Scroll to reply"
          onClick={() => window.scrollTo({ top: 0, behavior: reduced() ? "instant" : "smooth" })}
        >
          <ArrowUp size={16} />
        </button>
        {chapters.map(({ key, title, icon: Icon, label }) => (
          <button
            aria-pressed={chapter === key}
            aria-label={title}
            key={key}
            disabled={!!job || observing != null}
            onClick={(e) => {
              const under = e.currentTarget.closest(".story-tabs")!.getBoundingClientRect().top < 4
              studio.patch({ chapter: key })
              if (
                under &&
                (key !== "pattern" || studio.state.contrast?.status !== "complete" || chapter === key)
              )
                requestAnimationFrame(() =>
                  document
                    .querySelector(".story-body")
                    ?.scrollIntoView({ block: "start", behavior: reduced() ? "instant" : "smooth" }),
                )
            }}
          >
            <Icon size={17} />
            <span>{title}</span>
            <small>{label}</small>
          </button>
        ))}
      </div>
      <div className="story-body" key={chapter}>
        {chapter === "input" ? (
          <Inputs r={r} run={run} />
        ) : chapter === "pattern" ? (
          <Patterns run={run} r={r} />
        ) : chapter === "layers" ? (
          <Decision
            view={r.view}
            run={run}
            step={r.step}
            edit={r.trials.find((t) => t.edit.edit_id === r.recommended)?.edit}
          />
        ) : run.sampling ? (
          <ReturnGreedy />
        ) : (
          <Intervention r={r} />
        )}
        {next && (
          <div className="next-chapter">
            <button
              className="link"
              disabled={!!job || observing != null}
              onClick={() => {
                studio.patch({ chapter: next.key })
                document.querySelector(".story-tabs")?.scrollIntoView({ block: "start" })
              }}
            >
              Next · {next.title}
              <ArrowRight size={15} />
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
