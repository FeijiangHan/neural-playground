import { useEffect, useRef, useState } from "react"
import {
  ArrowLeftRight,
  ArrowRight,
  ArrowUpRight,
  CalendarDays,
  Download,
  FlaskConical,
  Languages,
  LockKeyhole,
  Landmark,
  Layers3,
  LoaderCircle,
  MapPin,
  Pencil,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Apple,
} from "lucide-react"
import { uid, stream, request, problem } from "./api"
import { studio, useStudio } from "./studio"
import {
  sameIds,
  checkFrozen,
  type PairCheck,
  validatePair,
  type PairResult,
  type PairRequest,
  type PairProgress,
  type Side,
  type Trial,
} from "./pair"
import { LensPlayback, SteerRead } from "./LensStage"
import { probability, pieceName } from "./lensFormat"
import { caption } from "./research"
import { tag, signed } from "./format"
import type { Candidate } from "./types"

const examples = [
  {
    title: "Lunch plans",
    check: "Reply with one app name. Maps or Calendar?\nCoffee at 4 tomorrow. Remind me.",
    icon: MapPin,
    question: "Does a reminder use the same app as a request for directions?",
    common: "Reply with one app name. Maps or Calendar?\nLunch tomorrow at noon. ",
    a: "Remind me.",
    b: "Take me there.",
  },
  {
    title: "Dinner by the pier",
    check: "Answer with just Calendar or Maps.\nConcert at the park at 8. Get me there.",
    icon: CalendarDays,
    question: "The time and place stay the same. Which app would the assistant pick?",
    common: "Answer with just Calendar or Maps.\nDinner at the pier at 7. ",
    a: "Get me there.",
    b: "Remind me.",
  },
  {
    title: "Apple",
    check: "What does Apple refer to here? Reply with just Fruit or Company.\nI packed an apple for lunch.",
    icon: Apple,
    question: "How does the model tell a snack from a stock?",
    common: "What does Apple refer to here? Reply with just Fruit or Company.\nI ",
    a: "took a bite of the apple.",
    b: "bought a share of Apple.",
  },
  {
    title: "Translate 开",
    check: "把句子翻译成英文，只输出翻译。\n我开了门。",
    icon: Languages,
    question: "One character changes. How does the verb change in English?",
    common: "把句子翻译成英文，只输出翻译。\n我开了",
    a: "灯。",
    b: "车。",
  },
  {
    title: "River bank",
    icon: Landmark,
    question: "Does the model notice the difference between a river and a checkbook?",
    common: "Does “bank” mean money or land? Reply with just Money or Land.\nShe sat by the bank ",
    a: "of the river.",
    b: "with her checkbook.",
  },
]

export function ComparePrompts({ compact = false }: { compact?: boolean }) {
  const { job, model } = useStudio()
  if (!model.pairs) return null
  return (
    <div className={"pair-start" + (compact ? " compact" : "")}>
      <span className="pair-symbol">
        <ArrowLeftRight size={19} />
      </span>
      <button
        disabled={!!job}
        aria-haspopup="dialog"
        aria-describedby="pair-start-description"
        onClick={() => studio.patch({ dialog: "pairs" })}
      >
        <b>Compare prompts</b>
      </button>
      <span id="pair-start-description">Change a few words. Can you switch the answer from inside?</span>
      <ArrowUpRight size={17} />
    </div>
  )
}

function Difference({ text, other }: { text: string; other: string }) {
  const pieces = (s: string) => s.match(/[A-Za-z0-9_]+|[\s\S]/gu) ?? []
  const a = pieces(text),
    b = pieces(other)
  let i = 0,
    j = 0
  while (i < Math.min(a.length, b.length) && a[i] === b[i]) i++
  while (j < Math.min(a.length, b.length) - i && a[a.length - j - 1] === b[b.length - j - 1]) j++
  return (
    <>
      {a.slice(0, i).join("")}
      <mark>{a.slice(i, a.length - j).join("")}</mark>
      {a.slice(a.length - j).join("")}
    </>
  )
}

const exactName = (c: Candidate) => pieceName(c.text, c.id)

function Reply({
  arm,
  prompt,
  other,
  side,
  mode,
}: {
  arm: "A" | "B"
  mode: PairRequest["mode"]
  prompt: string
  other: string
  side: Side
}) {
  return (
    <section className={"pair-arm arm-" + arm}>
      <div className="arm-head">
        <b>
          <span>{arm}</span>
          {arm === "A" ? "Original" : "Comparison"}
        </b>
        <button
          className="link"
          onClick={() => {
            studio.patch({ text: prompt, mode, view: "guide", length: 0, sampling: undefined, dialog: null })
            void studio.generate()
          }}
          aria-label={"Run " + arm + " in Guide"}
        >
          Guide <ArrowUpRight size={14} />
        </button>
      </div>
      <div dir="auto" className="arm-prompt">
        <Difference text={prompt} other={other} />
      </div>
      <div className="arm-response" dir="auto">
        {side.text || "End of reply"}
        {side.finish === "limit" && <small> · window ended</small>}
      </div>
    </section>
  )
}

function PairOdds({ label, value, kind }: { label: string; value: Candidate; kind: string }) {
  return (
    <div className={"pair-odds " + kind}>
      <span>{label}</span>
      <span className="odds-rail" aria-hidden="true">
        <i style={{ width: 100 * value.probability + "%" }} />
      </span>
      <strong title={"Probability " + value.probability}>{probability(value.probability)}</strong>
      <small>#{value.rank.toLocaleString("en-US")}</small>
    </div>
  )
}

function PairLens({ pair }: { pair: PairResult }) {
  const [side, show] = useState(0)
  const [opened, open] = useState(false)
  const selected = pair.sides[side],
    other = pair.sides[1 - side]
  return (
    <details className="pair-detail" onToggle={(e) => open(e.currentTarget.open)}>
      <summary>
        <Layers3 size={17} /> Follow both prompts through 24 layers
      </summary>
      {opened && (
        <div className="lens-stage">
          <LensPlayback
            key={side}
            tracks={selected.tracks}
            baseline={other.tracks}
            startGraph="gap"
            baselineLabel={"Dashes show prompt " + (side ? "A" : "B") + " through the selected lens."}
            a={selected.a}
            b={selected.b}
            top={
              <div className="pair-side">
                <b>Trace</b>
                {["Prompt A", "Prompt B"].map((x, i) => (
                  <button key={x} aria-pressed={side === i} onClick={() => show(i)}>
                    {x}
                  </button>
                ))}
              </div>
            }
          />
          <p className="lens-fine">
            Both views track the same two token IDs. Each lens estimates a preference at intermediate layers.
            Only L23 gives the final model scores.
          </p>
        </div>
      )}
    </details>
  )
}

function Trials({ pair, trial }: { pair: PairResult; trial: Trial }) {
  const t = pair.transfer!
  return (
    <details className="pair-detail">
      <summary>
        <SlidersHorizontal size={17} />
        {t.trials.length} tests · See all units and gains
      </summary>
      <p>
        We ranked changes by their estimated effect on the target’s log odds. We tested up to six single units
        and six groups. We prefer the fewest units that made the target win, then the highest target
        probability.
      </p>
      <p>
        {t.eligible.toLocaleString("en-US")} candidates had a positive estimate and a gain from 0 to{" "}
        {+(100 * pair.request.ceiling).toFixed(3)}%. The 100% check changed logits by at most{" "}
        {t.identity_error?.toExponential(1)}.
      </p>
      <div className="trial-table">
        {t.trials.map((x, i) => (
          <div key={i} className={i === t.selected ? "chosen" : ""}>
            <b>{i === t.selected ? "Pick" : "#" + (i + 1)}</b>
            <span>
              {x.edit.applied.map((a) => (
                <span key={tag(a.unit)}>
                  {tag(a.unit)} × {+a.gain.toFixed(4)}
                </span>
              ))}
            </span>
            <strong>
              {probability(x.target.probability)} <small>#{x.target.rank}</small>
            </strong>
            <button
              className="link"
              aria-label={"Test setting " + (i + 1) + " in Lab"}
              onClick={() => void studio.openTrial(pair, x)}
            >
              Lab <ArrowUpRight size={13} />
            </button>
          </div>
        ))}
      </div>
      {t.control && (
        <p>
          Control units · {t.control.edit.applied.map((a) => tag(a.unit)).join(" / ")}. Each comes from the
          same projection with the same sign and a similar estimated write size. One comparison cannot
          establish specificity.
        </p>
      )}
      {t.shift && <SteerRead data={{ ...t.shift, applied: trial.edit.applied }} />}
    </details>
  )
}

function FrozenResult({ result }: { result: PairCheck }) {
  if (!result.compatible)
    return (
      <div className="frozen-row">
        <span dir="auto">{result.prompt}</span>
        <b>Skipped · Different prefix</b>
        <p dir="auto">{result.original.text || "End of reply"}</p>
        <p>The earlier tokens differ or the reply ended too soon. We left the answer untouched.</p>
      </div>
    )
  const { before, after, original, branch, edit } = result
  const old = before.id === edit.a,
    won = after.id === edit.winner
  const message = old
    ? won
      ? "Already first"
      : "Lost first place"
    : won
      ? "Target took first place"
      : edit.flip
        ? "Another token won"
        : "Same winner"
  return (
    <div className="frozen-row">
      <span dir="auto">{result.prompt}</span>
      <b>{message}</b>
      <div className="frozen-sides">
        <strong dir="auto">
          {original.text || "End of reply"}
          {original.finish === "limit" ? " …" : ""}
        </strong>
        <ArrowRight size={15} />
        <strong dir="auto">
          {branch.text || "End of reply"}
          {branch.finish === "limit" ? " …" : ""}
        </strong>
      </div>
      <p>
        “{exactName(before)}” · {probability(before.probability)} (#{before.rank}) →{" "}
        {probability(after.probability)} (#{after.rank})
      </p>
    </div>
  )
}

function FrozenCheck({
  pair,
  trial,
  append,
}: {
  pair: PairResult
  trial: Trial
  append: (v: PairCheck) => void
}) {
  const req = pair.request
  const example = examples.find((x) => req.first === x.common + x.a && req.second === x.common + x.b)
  const [prompt, write] = useState(example?.check ?? req.first)
  const [error, warn] = useState("")
  const [progress, update] = useState<string>()
  const running = useRef<Task | undefined>(undefined)
  useEffect(
    () => () => {
      const task = running.current
      running.current = undefined
      cancel(task)
    },
    [],
  )
  const fresh = !!prompt.trim() && prompt.trim() !== req.first.trim() && prompt.trim() !== req.second.trim()
  const stop = () => {
    const task = running.current
    running.current = undefined
    cancel(task)
    update(undefined)
  }
  const run = async () => {
    if (!fresh || running.current) return
    const task = { controller: new AbortController(), session_id: uid(), job_id: uid() }
    running.current = task
    update("Reading the new prompt…")
    warn("")
    try {
      const [a] = pair.sides
      await stream(
        "pairs/check",
        {
          session_id: task.session_id,
          job_id: task.job_id,
          run_id: uid(),
          prompt,
          mode: req.mode,
          prefix: a.ids.slice(0, pair.step),
          target_id: a.b.id,
          changes: trial.edit.applied.map((x) => ({ ...x.unit, gain: x.gain })),
        },
        (e) => {
          if (task !== running.current) return
          if (e.event === "pair_progress")
            update(e.phase === "generate" ? e.text || "Reading the new prompt…" : "Retesting the same gains…")
          if (e.event === "done") {
            if (!e.pair_check || e.finish !== "complete")
              throw new Error("The check stopped before completion.")
            checkFrozen(pair, trial, prompt, e.pair_check)
            append(e.pair_check)
          }
        },
        task.controller.signal,
      )
    } catch (e) {
      if (task === running.current) warn(problem(e))
    } finally {
      if (task === running.current) {
        running.current = undefined
        update(undefined)
      }
    }
  }
  return (
    <details className="pair-detail frozen-test">
      <summary>
        <LockKeyhole size={16} />
        Try the same edit on a new prompt{pair.checks?.length ? " · " + pair.checks.length + " checked" : ""}
      </summary>
      <p>
        Keep the units and gains fixed. See if “{exactName(pair.sides[0].b)}” wins at t {pair.step} on a fresh
        request. A switch can make a good answer worse.
      </p>
      <div className="frozen-controls">
        <textarea
          aria-label="New prompt to test"
          rows={3}
          maxLength={8192}
          disabled={!!progress}
          value={prompt}
          onChange={(e) => {
            write(e.target.value)
            warn("")
          }}
          dir="auto"
        />
        {progress ? (
          <button className="stop" onClick={stop}>
            Stop check
          </button>
        ) : (
          <button className="primary" disabled={!fresh} onClick={() => void run()}>
            Test fixed gains
          </button>
        )}
      </div>
      {!fresh && <p>Change the text to try a new prompt.</p>}
      {progress && (
        <p role="status">
          <LoaderCircle size={14} className="spin" /> {progress}
        </p>
      )}
      {error && <p role="alert">{error}</p>}
      <div className="frozen-cases" aria-live="polite">
        {pair.checks?.map((check, i) => <FrozenResult key={i} result={check} />).reverse()}
      </div>
    </details>
  )
}

function Outcome({ pair, append }: { pair: PairResult; append: (v: PairCheck) => void }) {
  const [a, b] = pair.sides,
    t = pair.transfer
  const trial = t?.selected != null ? t.trials[t.selected] : undefined
  const hit = trial?.edit.winner === a.b.id
  const match = !!t?.branch && b.finish === "eos" && t.branch.finish === "eos" && sameIds(t.branch.ids, b.ids)
  const n = trial?.edit.applied.length ?? 0
  const common = pair.prefix.trim()
  const controlHit = t?.control?.edit.winner === a.b.id
  return (
    <>
      <div className="arm-grid">
        <Reply
          arm="A"
          mode={pair.request.mode}
          prompt={pair.request.first}
          other={pair.request.second}
          side={a}
        />
        <Reply
          arm="B"
          mode={pair.request.mode}
          prompt={pair.request.second}
          other={pair.request.first}
          side={b}
        />
      </div>
      <div className="pair-decision" role="status">
        <span>
          {pair.changed ? "First difference" : "Same answer" + (a.finish === "limit" ? " so far" : "")} · t{" "}
          {pair.step}
        </span>
        {pair.changed ? (
          <b>
            {common && <small>After “{common}”</small>}
            <span title={"ID " + a.a.id} dir="auto">
              {exactName(a.a)}
            </span>
            <ArrowLeftRight size={15} />
            <span title={"ID " + a.b.id} dir="auto">
              {exactName(a.b)}
            </span>
          </b>
        ) : (
          <b>Both chose “{exactName(a.a)}” here</b>
        )}
      </div>
      {trial && t?.branch ? (
        <div className={"pair-effect" + (hit ? " hit" : "")}>
          <div className="pair-verdict">
            <div>
              <div className="pair-kicker">
                A after one edit · {n} {n === 1 ? "unit" : "units"}
              </div>
              <strong dir="auto">
                {t.branch.text || "End of reply"}
                {t.branch.finish === "limit" ? " …" : ""}
              </strong>
              <p>
                {match
                  ? "The whole reply matches B through the stop token."
                  : hit
                    ? "B’s token won here. A complete reply match was not established."
                    : trial.edit.flip
                      ? "A different token won. The target still lost."
                      : "The answer stayed the same. None of the tested settings made B’s token win."}{" "}
                {controlHit ? "The control also reached the target." : ""}
              </p>
            </div>
            <div className="pair-bars">
              <b>
                Chance of “{exactName(a.b)}” at t {pair.step}
              </b>
              <PairOdds label="Original A" value={a.b} kind="original" />
              {t.control && <PairOdds label="Control" value={t.control.target} kind="control" />}
              <PairOdds label="Edited A" value={trial.target} kind="edited" />
              <PairOdds label="Prompt B" value={b.b} kind="donor" />
            </div>
          </div>
          <div className="donor-list">
            {trial.edit.applied.map((v, i) => (
              <div key={tag(v.unit)}>
                <strong>{tag(v.unit)}</strong>
                <span dir="auto">{caption(v.label) || "No label for this sign"}</span>
                <small title="Original activation → measured value from B">
                  {signed(v.baseline_value)} → {signed(trial.donor[i])}
                </small>
                <b>{+(100 * v.gain).toFixed(2)}%</b>
              </div>
            ))}
          </div>
          <div className="pair-explain">
            <p>
              A kept its exact prompt. We copied {n === 1 ? "one activation" : "these activations"} from B for
              one prediction.{" "}
              {t.control
                ? "The control used the same gains on other units."
                : "No matched control was available."}{" "}
              Labels are hints.
            </p>
            <button className="primary" onClick={() => void studio.openTrial(pair, trial)}>
              <FlaskConical size={16} /> Adjust in Lab
            </button>
          </div>
        </div>
      ) : (
        <div className="pair-effect no-transfer">
          {pair.changed ? (
            <p>No activation changes met the gain and ranking criteria. No transfer ran.</p>
          ) : (
            <p>
              {a.finish === "limit"
                ? "The measured windows match. Later tokens can still differ."
                : "Both replies match through the stop token."}{" "}
              There’s no different token to transfer. Check how the probability of A’s runner-up “
              {exactName(a.b)}” changed.
            </p>
          )}
          <PairOdds label="Prompt A" value={a.b} kind="original" />
          <PairOdds label="Prompt B" value={b.b} kind="donor" />
        </div>
      )}
      <PairLens pair={pair} />
      {trial && studio.state.model.pair_check && <FrozenCheck pair={pair} trial={trial} append={append} />}
      {trial && <Trials pair={pair} trial={trial} />}
    </>
  )
}

function Progress({
  progress,
  answers,
  stop,
}: {
  progress: PairProgress
  answers: string[]
  stop: () => void
}) {
  const phases = ["generate", "measure", "rank", "test", "continue"]
  const idx = phases.indexOf(progress.phase)
  const what = [
    "Reading prompt " + (progress.arm ? "B" : "A"),
    "Comparing layers",
    "Finding promising units",
    "Retesting prompt A",
    "Checking the continuation",
  ][idx]
  return (
    <div className="pair-running">
      <div className="arm-grid">
        {answers.map((text, i) => (
          <div className={"pair-arm arm-" + (i ? "B" : "A")} key={i}>
            <b>Reply {i ? "B" : "A"}</b>
            <div className="arm-response" dir="auto">
              {text || (idx === 0 && !progress.arm && i ? "Waiting" : "…")}
            </div>
          </div>
        ))}
      </div>
      <div className="phase-track">
        {["Replies", "Lenses", "Search", "Tests", "Replay"].map((x, i) => (
          <span key={x} className={i === idx ? "current" : i < idx ? "done" : ""}>
            {x}
          </span>
        ))}
      </div>
      <div className="pair-runline">
        <b role="status">
          <LoaderCircle size={17} className="spin" />
          {what}
          {progress.phase === "test" ? " · " + progress.count + "/" + progress.total : ""}
        </b>
        <button className="stop" onClick={stop}>
          <Square size={13} /> Stop
        </button>
      </div>
    </div>
  )
}

type Task = { controller: AbortController; session_id: string; job_id: string }
function cancel(task?: Task) {
  if (!task) return
  task.controller.abort()
  void request("cancel", { session_id: task.session_id, job_id: task.job_id }).catch(() => {})
}

function saveRecord(pair: PairResult) {
  const href = URL.createObjectURL(new Blob([JSON.stringify(pair, null, 2)], { type: "application/json" }))
  const a = document.createElement("a")
  a.href = href
  a.download = "prompt-pair-" + uid().slice(0, 8) + ".json"
  a.click()
  setTimeout(() => URL.revokeObjectURL(href), 10000)
}

export function PromptPairs() {
  const { model, text, pairRecord } = useStudio()
  const [first, setFirst] = useState(pairRecord?.request.first ?? examples[0].common + examples[0].a)
  const [second, setSecond] = useState(pairRecord?.request.second ?? examples[0].common + examples[0].b)
  const [ceiling, limit] = useState(String((pairRecord?.request.ceiling ?? 3) * 100))
  const [mode, setMode] = useState<PairRequest["mode"]>(pairRecord?.request.mode ?? "chat")
  const [result, setResult] = useState(pairRecord)
  const [progress, update] = useState<PairProgress>()
  const [error, warn] = useState("")
  const [answers, replies] = useState(["", ""])
  const el = useRef<HTMLDivElement>(null)
  const running = useRef<Task | undefined>(undefined)
  useEffect(
    () => () => {
      const active = running.current
      running.current = undefined
      cancel(active)
    },
    [],
  )
  useEffect(() => {
    el.current?.closest("dialog")?.scrollTo({ top: 0 })
  }, [!!result, !!progress])
  const set = examples.find((x) => first === x.common + x.a && second === x.common + x.b)
  const stop = () => {
    const task = running.current
    running.current = undefined
    cancel(task)
    update(undefined)
    warn("Stopped. Your prompts are ready to edit.")
  }
  const swap = () => {
    setFirst(second)
    setSecond(first)
    warn("")
    setResult(undefined)
  }
  const max = (model.max_gain ?? 100) * 100
  const canStart = !!first.trim() && !!second.trim() && first !== second && +ceiling >= 100 && +ceiling <= max
  const run = async () => {
    if (running.current || !canStart) return
    const task = { controller: new AbortController(), session_id: uid(), job_id: uid() }
    const query = { first, second, mode, ceiling: +ceiling / 100 }
    running.current = task
    setResult(undefined)
    replies(["", ""])
    warn("")
    update({ event: "pair_progress", phase: "generate", arm: 0, count: 0, total: 24 })
    try {
      await stream(
        "pairs",
        { ...query, session_id: task.session_id, job_id: task.job_id, run_id: uid() },
        (e) => {
          if (running.current !== task) return
          if (e.event === "pair_progress") {
            update(e)
            if (e.arm !== undefined) replies((old) => old.map((v, i) => (e.arm === i ? (e.text ?? "") : v)))
          }
          if (e.event === "done") {
            if (!e.pair || e.finish !== "complete")
              throw new Error("The comparison stopped before the final check.")
            validatePair(e.pair, query, model.revision)
            setResult(e.pair)
          }
        },
        task.controller.signal,
      )
    } catch (e) {
      if (running.current === task) warn(problem(e))
    } finally {
      if (running.current === task) {
        running.current = undefined
        update(undefined)
      }
    }
  }
  return (
    <div className="pair-body" ref={el}>
      {progress ? (
        <Progress progress={progress} answers={answers} stop={stop} />
      ) : result ? (
        <>
          <Outcome
            pair={result}
            append={(entry) => {
              const next = { ...result, checks: [...(result.checks ?? []), entry] }
              setResult(next)
              if (studio.state.pairRecord === result) studio.patch({ pairRecord: next })
            }}
          />
          <div className="pair-actions">
            <button onClick={() => setResult(undefined)}>
              <Pencil size={15} />
              Edit prompts
            </button>
            <button onClick={swap}>
              <ArrowLeftRight size={15} />
              Swap A and B
            </button>
            <button onClick={() => void run()}>
              <RotateCcw size={15} />
              Retest
            </button>
            <button onClick={() => saveRecord(result)}>
              <Download size={15} />
              {result.checks?.length ? "Save all prompts & results" : "Save both prompts & results"}
            </button>
          </div>
        </>
      ) : (
        <>
          <div className="pair-hero">
            <div className="pair-kicker">Two inputs · one controlled edit</div>
            <h3>Can a few neurons switch the answer?</h3>
            <p>
              Run two prompts. At the first different token, try copying a few internal values from B into A.
              Watch what changes.
            </p>
          </div>
          <div className="pair-samples" role="group" aria-label="Prompt pairs">
            {examples.map((x) => (
              <button
                key={x.title}
                aria-pressed={set === x}
                onClick={() => {
                  setFirst(x.common + x.a)
                  setSecond(x.common + x.b)
                  setMode("chat")
                  warn("")
                }}
              >
                <x.icon size={16} />
                {x.title}
              </button>
            ))}
            <button
              aria-pressed={!set}
              onClick={() => {
                setFirst(text)
                setSecond("")
                warn("")
                el.current?.querySelector("textarea")?.focus()
              }}
            >
              <Pencil size={15} />
              My own
            </button>
          </div>
          <p className="pair-question">
            {set?.question ?? "Try changing just one detail. Both prompts are editable."}
          </p>
          <div className="pair-fields">
            {([first, second] as const).map((s, i) => (
              <label className={"pair-arm arm-" + (i ? "B" : "A")} key={i}>
                <span className="arm-head">
                  <b>
                    <span>{i ? "B" : "A"}</span>
                    {i ? "Compare with" : "Original prompt"}
                  </b>
                </span>
                <textarea
                  dir="auto"
                  aria-label={i ? "Prompt B" : "Prompt A"}
                  rows={4}
                  value={s}
                  placeholder={i ? "Change one detail…" : "Type a prompt…"}
                  maxLength={8192}
                  onChange={(e) => {
                    ;(i ? setSecond : setFirst)(e.target.value)
                    warn("")
                  }}
                />
              </label>
            ))}
            <button className="pair-swap" aria-label="Swap A and B" title="Swap A and B" onClick={swap}>
              <ArrowLeftRight size={16} />
            </button>
          </div>
          <div className="pair-settings">
            <label>
              Mode{" "}
              <select value={mode} onChange={(e) => setMode(e.target.value as PairRequest["mode"])}>
                <option value="chat">Chat</option>
                <option value="raw">Raw</option>
              </select>
            </label>
            <label>
              Max gain{" "}
              <input
                type="number"
                min={100}
                max={max}
                step="any"
                value={ceiling}
                onChange={(e) => limit(e.target.value)}
              />
              %
            </label>
            <button className="primary" disabled={!canStart} onClick={() => void run()}>
              Compare &amp; test <ArrowRight size={17} />
            </button>
          </div>
          {error && (
            <p className="pair-error" role="alert">
              {error}
            </p>
          )}
          {first === second && first && <p className="pair-error">Change at least one prompt.</p>}
          {!(+ceiling >= 100 && +ceiling <= max) && <p className="pair-error">Choose 100 to {max}%.</p>}
        </>
      )}
      {!progress && (
        <p className="pair-foot">Greedy · first 24 tokens per reply · up to 12 tests · no real apps opened</p>
      )}
    </div>
  )
}
