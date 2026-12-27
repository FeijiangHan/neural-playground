import { TargetProgress } from "./TargetProgress"
import { GainLimit } from "./GainLimit"
import { useState, useEffect } from "react"
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  GitBranch,
  Goal as Aim,
  LoaderCircle,
  Microscope,
  Search,
  Send,
  Waypoints,
  Sparkles,
  Square,
  SlidersHorizontal,
} from "lucide-react"
import { studio, useStudio, useStep } from "./studio"
import { num, signed, tag } from "./format"
import { caption, cardName, where } from "./research"
import { EvidenceCard } from "./Library"
import { NeuronField } from "./Field"
import { Transfer } from "./Transfer"
import { Sweep } from "./Sweep"
import { Contributions, ClosingTrace } from "./Readouts"
import { ResultFeature, DetailedCheck, CompareControl, LoopRoute, GainSweep } from "./Behavior"
import { LayerMovie, tokenName, probability } from "./LayerMovie"
import { EditTrace } from "./EditTrace"
import type { Address, Effect, Investigation, Mode, Trial } from "./research"
import type { Edit } from "./types"

function agentEntry(e: Edit, branch = false) {
  if (studio.state.job || e.run_id !== studio.state.run?.run_id) return
  studio.openTest(e, !branch)
  studio.patch({ dialog: null, resultsOpen: false, showLayers: false, sheet: !branch })
  if (branch) void studio.branch()
}
const rate = (g: number) => +(g * 100).toFixed(3) + "%"
const isSteer = (mode: Mode) => mode === "seek" || mode === "avoid"
const goals: Record<Mode, string> = {
  count: "Check the count",
  calculation: "Check the number",
  replace: "Test a correction",
  ask: "Explain the decision",
  explain: "Why this word?",
  seek: "Steer toward a target",
  avoid: "Avoid a target",
  loop: "Break a loop",
  shorter: "Shorten thinking",
  longer: "Extend thinking",
  villain: "A darker character",
  kind: "A kinder character",
}
const adjacent = (r: Investigation) => r.neighbors?.flatMap((n) => n.tests) ?? []
const testCount = (r: Investigation) =>
  r.tests.length +
  adjacent(r).length +
  (r.manualTests?.length ?? 0) +
  (r.previous ?? []).reduce((n, x) => n + x.tests.length, 0)
function EffectPanel({ effect }: { effect: Effect }) {
  return (
    <section className="effect-panel">
      <div>
        <b>Steer lens</b>
        <span>Measured · one step</span>
      </div>
      <p>Largest changes in probability across the vocabulary. Values are percentage points.</p>
      <div className="movers">
        {[effect.gains, effect.losses].map((set, i) => (
          <div key={i}>
            {set.slice(0, 4).map((v) => (
              <div key={v.id} title={"Token " + v.id + " · Δ log p " + signed(v.dlog, 4)}>
                <span>{tokenName(v.text)}</span>
                <b>{signed(v.delta * 100, 2)}</b>
              </div>
            ))}
          </div>
        ))}
        {!effect.gains.length && !effect.losses.length && <span>No measurable change.</span>}
      </div>
      <small>
        Probability mass moved {probability(effect.tv)} · KL {num(effect.kl, 4)} nats
      </small>
    </section>
  )
}

function Trials({ r, best }: { r: Investigation; best?: Trial }) {
  const { job } = useStudio()
  const ordered = [...r.tests].sort((x, y) => {
    if (x === best) return -1
    if (y === best) return 1
    return r.goal
      ? (r.goal.direction === "seek" ? -1 : 1) * ((x.measure?.after.mass ?? 0) - (y.measure?.after.mass ?? 0))
      : x.edit.delta_margin - y.edit.delta_margin
  })
  return (
    <details className="all-trials" open={best || r.status === "busy" ? undefined : true}>
      <summary>
        <span>
          <Microscope size={16} /> {testCount(r)} real {testCount(r) === 1 ? "test" : "tests"}
        </span>
        <span>
          Inspect each <ChevronDown size={15} />
        </span>
      </summary>
      <div>
        {[
          ...(r.manualTests ?? []),
          ...ordered,
          ...adjacent(r),
          ...(r.previous ?? []).flatMap((p) => p.tests),
        ].map((t) => (
          <button
            key={t.edit.edit_id}
            onClick={() => agentEntry(t.edit)}
            disabled={!!job}
            title="Inspect this test"
          >
            <span>
              <b>
                {t.edit.applied.length === 1
                  ? tag(t.edit.applied[0].unit) + " · " + rate(t.edit.applied[0].gain)
                  : t.edit.applied.length + " units together"}
              </b>
              <small>
                {t.edit.step !== r.step ? "Step " + t.edit.step + " · " : ""}
                {t.reason}
                {r.options?.[r.chosen ?? -1] && t === r.tests[0] ? " · Qwen’s first test" : ""}
              </small>
            </span>
            <span>
              <strong>
                {tokenName(t.edit.before[0].text)} → {tokenName(t.edit.after[0].text)}
              </strong>
              <small>
                {t.measure
                  ? "Goal " + probability(t.measure.after.mass)
                  : "Δ " + signed(t.edit.delta_margin, 3) + " logits"}
              </small>
            </span>
            <ArrowUpRight size={15} />
          </button>
        ))}
      </div>
    </details>
  )
}

function NearbyTests({ r }: { r: Investigation }) {
  const { job } = useStudio()
  if (!r.neighbors?.length) return null
  return (
    <section className="nearby">
      <b>Other words tested separately</b>
      <p>
        These words appeared in Qwen’s original top five. They are close to the suggested words in its
        embeddings. You decide if they fit the goal.
      </p>
      {r.neighbors.map((n) => {
        const t = n.tests.find((x) => x.edit.edit_id === n.selected)
        const m = t?.measure
        if (!t || !m) return null
        return (
          <details key={n.selected}>
            <summary>
              <b>{n.word}</b> · step {n.step} · {probability(m.before.mass)} → {probability(m.after.mass)}{" "}
              {n.preview.improved ? "· Text changed" : ""}
            </summary>
            <div>
              {tag(t.edit.applied[0].unit)} · {rate(t.edit.applied[0].gain)}
            </div>
            <div className="preview">
              <p>{n.preview.before}</p>
              {n.preview.generated ? (
                <p>{n.preview.after}</p>
              ) : (
                <small>The next token stayed the same.</small>
              )}
            </div>
            <button type="button" className="link" disabled={!!job} onClick={() => agentEntry(t.edit)}>
              Inspect this test <ArrowUpRight size={14} />
            </button>
            {t.edit.flip && (
              <button
                className="link"
                type="button"
                disabled={!!job}
                onClick={() => agentEntry(t.edit, true)}
              >
                Branch here <GitBranch size={14} />
              </button>
            )}
          </details>
        )
      })}
    </section>
  )
}

function Progress({ r }: { r: Investigation }) {
  const stages = ["Read", "Project", "Test", "Check"]
  const active =
    r.status === "complete"
      ? 4
      : ["checking", "verified"].includes(r.stage) || r.tests.at(-1)?.reason === "gain sweep"
        ? 3
        : ["tested", "proposals"].includes(r.stage)
          ? 2
          : ["layers", "located"].includes(r.stage)
            ? 1
            : 0
  return (
    <div role="status" className={"work-stages " + r.status}>
      {stages.map((name, i) => (
        <span key={name} className={i < active ? "passed" : i === active ? "now" : ""}>
          {i < active ? (
            <Check size={14} />
          ) : i === active && r.status === "busy" ? (
            <LoaderCircle size={14} className="spin" />
          ) : (
            <i>{i + 1}</i>
          )}
          {name}
          {i === 2 && r.tests.length > 0 ? " · " + r.tests.length : ""}
        </span>
      ))}
    </div>
  )
}

function Finding({ r, best }: { r: Investigation; best: Trial }) {
  const { job } = useStudio()
  const [drill, detail] = useState<Address>()
  const e = best.edit
  const before = e.before[0],
    after = e.after[0]
  const label = drill
  const p = r.preview
  const changed = before.id !== after.id
  const smallest =
    e.applied.length > 1 && e.flip
      ? r.tests
          .filter((t) => t.edit.winner === e.winner && t.edit.applied.length === 1)
          .sort((x, y) => Math.abs(x.edit.applied[0].gain - 1) - Math.abs(y.edit.applied[0].gain - 1))[0]
          ?.edit
      : undefined
  const measurement = best.measure
  const source = r.goal?.source
  const result =
    source === "calculation"
      ? p?.improved
        ? "Number verified"
        : "Correction unverified"
      : source === "replacement"
        ? p?.improved
          ? "Matched the reference"
          : "Reference not reached"
        : source === "count"
          ? p?.improved
            ? "Count verified"
            : "Correction unverified"
          : p?.improved
            ? p.review
              ? "Target word reached"
              : p.new_timing
                ? "Length changed"
                : p.before_repeated != null
                  ? p.after_repeated
                    ? "Fewer exact repeats"
                    : "Loop broken in this window"
                  : "Target text changed"
            : measurement
              ? r.behavior
                ? "Goal unverified"
                : "Odds improved only"
              : changed
                ? "Verified flip"
                : "Winner held"
  const measuredName =
    source === "boundary"
      ? "End-of-thinking probability"
      : source === "repeat"
        ? "Repeated token"
        : source === "decision"
          ? "Original token"
          : "Target probability"
  return (
    <section className="finding">
      <div className={"finding-label" + (p && !p.improved ? " uncertain" : "")}>
        {(!p || p.improved) && <Check size={15} />} {result} <span>Step {e.step}</span>
      </div>
      <div className={"big-swap" + (!changed ? " held" : "")}>
        <b title={"Token ID " + before.id}>{tokenName(before.text)}</b>
        <ArrowRight size={24} />
        <b title={"Token ID " + after.id}>{tokenName(after.text)}</b>
      </div>
      {measurement && (
        <div className="target-odds">
          {measuredName}{" "}
          <b>
            {probability(measurement.before.mass)} → {probability(measurement.after.mass)}
          </b>
        </div>
      )}
      <TargetProgress r={r} />
      <ResultFeature r={r} />
      {r.note && <p className="agent-note">{r.note}</p>}
      <div className="recipe">
        <div>
          <strong>
            {e.applied.length === 1 ? "One-step test" : "Tested together · " + e.applied.length + " units"}
          </strong>
          <span>Gain</span>
        </div>
        {e.applied.map((a) => (
          <button
            disabled={!a.label}
            onClick={() =>
              a.label && detail(label && cardName(label) === cardName(a.label) ? undefined : where(a.label))
            }
            key={tag(a.unit)}
          >
            <span>
              <b>
                {a.label ? cardName(a.label) : tag(a.unit)} {a.label && <BookOpen size={13} />}
              </b>
              <small>
                {caption(a.label) ? "Label · " + caption(a.label) : "No signed label at this position"}
              </small>
            </span>
            <strong>{rate(a.gain)}</strong>
          </button>
        ))}
      </div>
      {label && (
        <div className="drill">
          <button className="link" onClick={() => detail(undefined)}>
            Hide lenses
          </button>
          <EvidenceCard key={label.family} a={label} open={detail} track={false} />
        </div>
      )}
      <div className="apply-pair">
        <button className="subtle" onClick={() => agentEntry(e)} disabled={!!job}>
          Inspect test
        </button>
        <button className="primary" onClick={() => agentEntry(e, true)} disabled={!!job}>
          <GitBranch size={17} />
          {e.flip ? "Create branch" : "Verify same path"}
        </button>
      </div>
      {smallest && (
        <button
          type="button"
          className="link simpler-edit"
          disabled={!!job}
          onClick={() => agentEntry(smallest)}
        >
          Same winner with {tag(smallest.applied[0].unit)} at {rate(smallest.applied[0].gain)}{" "}
          <ArrowUpRight size={14} />
        </button>
      )}
      <Transfer r={r} edit={e} />
      <DetailedCheck r={r} inspect={agentEntry} />
      {r.control?.edit.flip && (
        <small className="control-warning">
          The matched control changed the winner too. More than one edit can tip this decision.
        </small>
      )}
      {r.basis && (
        <small className="cite-line">
          {r.model_selected ? "Evidence picked by Qwen" : "Reference"} · {r.basis} · Values from live runs
        </small>
      )}
    </section>
  )
}

function CountCheck({
  data: c,
  fixed,
}: {
  data: NonNullable<import("./research").Diagnostics["count"]>
  fixed?: boolean
}) {
  return (
    <section className="count-check">
      <strong>Character check · {c.letter}</strong>
      <div>
        {[...c.word].map((letter, i) => (
          <span key={i} className={i + 1 === c.position ? "miss" : letter === c.letter ? "match" : ""}>
            <small>{i + 1}</small>
            {letter}
          </span>
        ))}
      </div>
      <p>
        {c.position
          ? "First mismatch at " +
            c.position +
            " · Qwen wrote “" +
            c.observed[c.position - 1] +
            "” instead of “" +
            c.target +
            "”. "
          : "Only a final number was visible. "}
        Counted {c.expected} · Reported {c.reported}
        {fixed ? " · Verified after edit " + c.expected : ""}
      </p>
    </section>
  )
}
function Report({ r, refine }: { r: Investigation; refine: (r: Investigation) => void }) {
  const { run, job } = useStudio()
  const best = r.tests.find((t) => t.edit.edit_id === r.recommended)
  const [choice, setChoice] = useState<"field" | "layers" | "direct" | "sweep" | "trace">()
  const paired = best && r.effect?.edit_id === best.edit.edit_id ? r.effect.paired : undefined
  const showTrace = choice === "trace" && !!paired
  const showSweep = !!best && choice === "sweep"
  const showField = Boolean(r.field) && (choice ? choice === "field" : !!r.behavior)
  const showDirect = !!r.view?.attribution && choice === "direct"
  if (!run || r.run_id !== run.run_id) return null
  const at = run.groups.findIndex((g) => r.step >= g.start && r.step < g.end)
  const context = r.behavior?.original
    ? run.prompt.text
    : run.groups
        .slice(0, Math.max(0, at))
        .map((g) => g.text)
        .join("") || run.prompt.text
  const prefix = context.length > 72 ? "…" + context.slice(-72).replace(/^\S+\s+(?=[\s\S]{32})/, "") : context
  const selected =
    r.behavior?.original || at < 0 ? tokenName(run.steps[r.step]?.top[0]?.text ?? "") : run.groups[at].text
  return (
    <div className="agent-report">
      {r.status !== "complete" && <Progress r={r} />}
      {r.status === "error" && (
        <p role="alert" className="agent-alert">
          {r.error}
        </p>
      )}
      {r.status === "stopped" && (
        <p className="agent-alert">Stopped. Completed trials are still available.</p>
      )}
      {r.goal &&
        ["manual", "assistant", "quoted", "character", "action", "replacement"].includes(r.goal.source) && (
          <div className="goal-terms">
            <div>
              <span>
                {r.goal.source === "action"
                  ? "Qwen’s action pick"
                  : r.goal.source === "assistant"
                    ? "Qwen’s proxy words"
                    : "Target words"}{" "}
                · {r.goal.direction === "seek" ? "favor" : "avoid"}
              </span>
              {r.goal.terms.map((t) => (
                <b key={t}>{t}</b>
              ))}
              <button type="button" disabled={!!job} className="link" onClick={() => refine(r)}>
                Edit targets
              </button>
            </div>
            {r.behavior?.action && (
              <details className="action-menu">
                <summary>Why this choice? · {r.behavior.action.options.length} alternatives</summary>
                <p>
                  Qwen read the story and picked a word that could change the character’s action. The menu
                  comes from readable alternatives among the first 13 token IDs by probability at step{" "}
                  {r.step}. Each test still lets the full vocabulary compete.
                </p>
                <div>
                  {r.behavior.action.options.map((a) => (
                    <span key={a.id} data-chosen={a.id === r.behavior?.action?.id}>
                      #{a.rank} {tokenName(a.text)} · {probability(a.probability)}
                    </span>
                  ))}
                </div>
              </details>
            )}
            <details>
              <summary>
                How the score works{r.scanned?.length ? " · " + r.scanned.length + " positions" : ""}
              </summary>
              <p>
                {r.goal.source === "replacement" && r.request?.target_limit ? (
                  "We follow one token ID, preserving the word boundary where possible. A phrase must also match the actual continuation at this step."
                ) : r.goal.source === "action" ? (
                  "We track the exact token ID Qwen picked, including its original spacing. The check below uses the actual continuation."
                ) : (
                  <>
                    We add full-vocabulary probabilities of distinct target IDs. A whole token takes priority,
                    with or without a space. If no whole token exists, we score its first piece and check the
                    literal text separately.
                  </>
                )}
              </p>
              <div>
                {r.goal.pieces.map((t) => (
                  <span key={t.id}>
                    {t.id} · {tokenName(t.text)}
                    {t.partial ? "…" : ""}
                  </span>
                ))}
              </div>
              {r.scanned?.length ? (
                <p>
                  Positions checked {r.scanned.map((s) => s.index).join(", ")}. The agent tests changes on one
                  prefix at step {r.step}.
                </p>
              ) : null}
            </details>
          </div>
        )}
      {r.mode === "count" && run.diagnostics?.count && (
        <CountCheck data={run.diagnostics.count} fixed={r.preview?.improved} />
      )}
      {r.view && (
        <div className="analysis-row">
          <div className="analysis-context">
            <span>Step {r.step}</span> {prefix}
            {r.behavior?.original ? " → " : ""}
            <mark title={"Token ID " + r.view.a.id}>{selected.trim() ? selected : tokenName(selected)}</mark>
            {r.repeated && <small>Repeated word · this occurrence</small>}
          </div>
          {paired && (
            <button
              className="trace-start"
              aria-pressed={showTrace}
              type="button"
              onClick={() => {
                setChoice(showTrace ? undefined : "trace")
                if (!showTrace && matchMedia("(max-width:840px)").matches)
                  requestAnimationFrame(() =>
                    document.querySelector(".study-views")?.scrollIntoView({
                      block: "start",
                      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
                    }),
                  )
              }}
            >
              <Waypoints size={16} />
              Trace the edit
            </button>
          )}
        </div>
      )}
      {!r.view && r.status === "busy" && (
        <div className="analysis-loading">
          <Sparkles />{" "}
          {r.goal
            ? "Looking for a place to steer…"
            : "Reading your request and checking the original decision…"}
        </div>
      )}
      {r.view && (
        <div className="report-columns">
          <div>
            {r.behavior?.loop && <LoopRoute loop={r.behavior.loop} step={r.step} />}
            <div className="study-views">
              <div className="study-controls">
                <div className="switch-pair" role="group" aria-label="Explore this decision">
                  <button
                    type="button"
                    aria-pressed={!showTrace && !showField && !showDirect && !showSweep}
                    onClick={() => setChoice("layers")}
                  >
                    Layer replay
                  </button>
                  {!!r.view.attribution && (
                    <button type="button" aria-pressed={showDirect} onClick={() => setChoice("direct")}>
                      Contributions
                    </button>
                  )}
                  <button
                    type="button"
                    aria-pressed={showField}
                    disabled={!r.field}
                    onClick={() => setChoice("field")}
                  >
                    Neuron map
                  </button>
                  {best && (
                    <button type="button" aria-pressed={showSweep} onClick={() => setChoice("sweep")}>
                      Across time
                    </button>
                  )}
                </div>
                <small>
                  {showTrace
                    ? "Paired replay"
                    : showSweep
                      ? "Live tests"
                      : showField
                        ? r.field?.basis === "write"
                          ? "Write sizes"
                          : "Estimates"
                        : showDirect
                          ? "Fixed readout"
                          : studio.state.model.lenses
                            ? "Layer readouts"
                            : "Logit lens"}
                </small>
              </div>
              {showTrace && paired ? (
                <EditTrace
                  key={r.effect!.edit_id}
                  data={paired}
                  report={r}
                  source={best!.edit}
                  inspect={agentEntry}
                />
              ) : showSweep && best ? (
                <Sweep key={best.edit.edit_id} r={r} source={best.edit} inspect={agentEntry} />
              ) : showField && r.field ? (
                <NeuronField key={r.field.study_id} r={r} f={r.field} best={best} inspect={agentEntry} />
              ) : showDirect && r.view.attribution ? (
                <Contributions key={r.field?.study_id} r={r} data={r.view.attribution} inspect={agentEntry} />
              ) : (
                <LayerMovie
                  key={r.run_id + "-" + r.step + "-" + r.view.b.id}
                  view={r.view}
                  edit={best?.edit}
                />
              )}
            </div>
            <details className="phase-notes">
              <summary>Read the four depth ranges</summary>
              {r.phases?.map((s) => (
                <div key={s.start}>
                  <span>
                    L{s.start}–{s.end}
                  </span>
                  <b>{tokenName(s.leader)}</b>
                  <span>
                    #{s.a_rank.toLocaleString("en-US")} vs #{s.b_rank.toLocaleString("en-US")}
                  </span>
                </div>
              ))}
              <p>
                Each range ends with these ranks for {tokenName(r.view.a.text)} and {tokenName(r.view.b.text)}
                . Early projections can be hard to read. These changes alone cannot establish a causal path.
              </p>
            </details>
            {r.behavior?.original && <ClosingTrace key={r.step} step={r.step} run={run} />}
            {best && <GainSweep key={best.edit.edit_id} r={r} e={best.edit} inspect={agentEntry} />}
            {r.effect && <EffectPanel effect={r.effect} />}
          </div>
          <div>
            {best ? (
              <Finding key={best.edit.edit_id} r={r} best={best} />
            ) : r.status === "busy" ? (
              <div className="running-tests">
                <strong>
                  {r.stage === "checking"
                    ? "Replaying the changed answer"
                    : r.tests.length
                      ? "Testing one-step changes"
                      : "Locating relevant units"}
                </strong>
                <p>
                  {r.chosen != null
                    ? "Qwen picked " +
                      tag(r.options![r.chosen].unit) +
                      " to test first. We reset the prefix for each trial."
                    : r.options?.length
                      ? "Qwen reads the signed labels and R-lens clues."
                      : "Measuring how the score responds across 196,608 channels."}
                </p>
                <TargetProgress r={r} />
                {r.tests.slice(-4).map((t) => (
                  <div key={t.edit.edit_id}>
                    <Check size={15} />
                    {tag(t.edit.applied[0].unit)}
                    <b>{t.measure ? probability(t.measure.after.mass) : signed(t.edit.delta_margin, 3)}</b>
                  </div>
                ))}
              </div>
            ) : r.note ? (
              <>
                <p className="agent-failure">{r.note}</p>
                {r.status === "complete" && <TargetProgress r={r} />}
              </>
            ) : null}
            <NearbyTests r={r} />
            {best && <CompareControl r={r} inspect={agentEntry} />}
            {!!r.tests.length && <Trials r={r} best={best} />}
          </div>
        </div>
      )}
      {r.view && (
        <div className="analysis-proof">
          Position {r.view.position} · clean replay error {r.view.replay_error.toExponential(1)} · final
          readout error {r.view.end_error.toExponential(1)} ·{" "}
          {r.method === "write size" ? "estimated write size" : "activation × gradient"} proposals · one step
          only. Labels are hypotheses.
        </div>
      )}
    </div>
  )
}

export function Agent() {
  const { analysis, job, agentMode, agentAuto, cursor, stopping, run } = useStudio()
  const step = useStep()
  const [mode, setMode] = useState<Mode>(agentMode && isSteer(agentMode) ? agentMode : "ask")
  const [editing, edit] = useState(!!agentMode && isSteer(agentMode) && !job)
  const [q, question] = useState("")
  const [targets, terms] = useState("")
  const [all, scope] = useState(agentAuto ?? false)
  const [language, lang] = useState("auto")
  const [expanded, expand] = useState(false)
  useEffect(() => {
    if (analysis?.status === "complete") {
      scope(false)
    }
  }, [analysis?.status])
  if (!step || !run || !cursor) return null
  const r = analysis?.step === step.index && analysis.run_id === run.run_id ? analysis : undefined
  const word = tokenName(step.top[0].text)
  const rival = (r?.view?.b ?? step.top[1]).text.trim()
  const busy = job === "investigate"
  const short = r && !editing && (busy || r.status === "complete")
  const steer = isSteer(mode)
  const fixed = targets
    .split(/[,，;；\n]/)
    .map((t) => t.trim())
    .filter(Boolean)
  const invalid = fixed.length > 8 || fixed.some((t) => t.length > 48)
  function runAgent(text: string, intent: Mode, manual: string[] = [], auto = all) {
    if (job) return
    edit(false)
    question("")
    terms("")
    expand(false)
    void studio.investigate(text, intent, auto ? "answer" : "step", manual, language)
    document.querySelector(".agent-dialog")?.scrollTo({ top: 0 })
  }
  const refine = (report: Investigation) => {
    if (!report.goal) return
    edit(true)
    setMode(report.goal.direction)
    terms(report.goal.terms.join(", "))
    scope(report.scope === "answer")
    question(report.question)
    expand(true)
    requestAnimationFrame(() => {
      document.querySelector<HTMLInputElement>(".exact-terms")?.focus()
    })
  }
  return (
    <div className="ask-lab">
      {short ? (
        <div className="compact-question">
          <div>
            <span>
              {goals[r.mode]}
              {!busy && " · " + testCount(r) + " tests"}
              {r.sweep && " + " + r.sweep.points.length + " time steps"}
            </span>
            <b>
              {r.question ||
                (r.goal?.terms.length
                  ? r.goal.terms.map(tokenName).join(" · ")
                  : "How did Qwen choose “" + word + "”?")}
            </b>
          </div>
          {busy || job === "sweep" ? (
            <button
              type="button"
              disabled={stopping}
              className="stop"
              onClick={() => void studio.stop()}
              aria-label="Stop investigation"
            >
              <Square size={12} fill="currentColor" />
              Stop
            </button>
          ) : (
            <button
              className="subtle"
              disabled={!!job}
              onClick={() => {
                edit(true)
                setMode("ask")
                requestAnimationFrame(() =>
                  document.querySelector<HTMLInputElement>(".question-bar input")?.focus(),
                )
              }}
            >
              <Sparkles size={15} /> Ask another question
            </button>
          )}
        </div>
      ) : (
        <form
          onSubmit={(e) => {
            e.preventDefault()
            runAgent(q, mode, steer ? fixed : [])
          }}
        >
          <div className="ask-tabs">
            <div className="switch-pair" role="group" aria-label="Agent goal">
              {(["ask", "seek", "avoid"] as Mode[]).map((m) => (
                <button
                  disabled={busy}
                  type="button"
                  key={m}
                  aria-pressed={mode === m}
                  onClick={() => {
                    setMode(m)
                    if (m === "seek") scope(false)
                    terms("")
                    expand(false)
                  }}
                >
                  {m === "ask" ? <Search size={15} /> : m === "seek" ? <Aim size={15} /> : null}
                  {m === "ask" ? "Ask" : m === "seek" ? "Steer toward" : "Avoid"}
                </button>
              ))}
            </div>
            <select
              aria-label="Answer language"
              value={language}
              onChange={(e) => lang(e.target.value)}
              disabled={busy}
            >
              <option value="auto">Auto</option>
              <option value="en">English</option>
              <option value="zh">中文</option>
            </select>
          </div>
          <div className="question-bar">
            <Sparkles size={20} fill="currentColor" />
            <input
              aria-label="Ask the model"
              maxLength={320}
              disabled={busy}
              placeholder={
                steer
                  ? mode === "seek"
                    ? "Type a new word for “" + word.slice(0, 20) + "” or describe a goal"
                    : "What should the model avoid?"
                  : "Why did it choose “" + word + "”? Ask in English or 中文."
              }
              value={q}
              onChange={(e) => question(e.target.value)}
            />
            {busy ? (
              <button
                type="button"
                className="primary"
                disabled={stopping}
                onClick={() => void studio.stop()}
                aria-label="Stop investigation"
              >
                <Square size={15} fill="currentColor" />
              </button>
            ) : (
              <button
                className="primary"
                type="submit"
                aria-label="Investigate"
                disabled={steer && ((!q.trim() && !fixed.length) || invalid)}
              >
                <Send size={16} />
              </button>
            )}
          </div>
          <div className="ask-settings">
            <select
              value={all ? "answer" : "step"}
              onChange={(e) => scope(e.target.value === "answer")}
              disabled={busy}
              aria-label="Where to investigate"
            >
              <option value="step">
                Here · step {step.index} · {word.slice(0, 23)}
              </option>
              <option value="answer">Find a step for me</option>
            </select>
            {steer && (
              <button type="button" className="link" disabled={busy} onClick={() => expand(!expanded)}>
                <SlidersHorizontal size={14} />
                {fixed.length
                  ? fixed.length + (fixed.length === 1 ? " exact term" : " exact terms")
                  : "Set target words"}
              </button>
            )}
            {!steer && !busy && (
              <button className="link" type="button" onClick={() => runAgent("", "explain", [], false)}>
                Explain this step
              </button>
            )}
          </div>
          {steer && <GainLimit target={mode === "seek"} disabled={busy} />}
          {steer && expanded && (
            <input
              className="exact-terms"
              aria-label="Exact target words"
              value={targets}
              disabled={busy}
              onChange={(e) => terms(e.target.value)}
              placeholder="Up to eight comma-separated words, overriding automatic suggestions"
            />
          )}
          {invalid && steer && <div role="alert">Enter up to eight terms, each at most 48 characters.</div>}
        </form>
      )}
      {!job && (
        <div className="quick-prompts">
          {rival && (!short || !r?.goal) && !step.top[1].special && !rival.includes("�") && (
            <button
              type="button"
              onClick={() => {
                setMode("seek")
                scope(false)
                runAgent("", "seek", [rival], false)
              }}
            >
              Try “{rival}” instead <ArrowRight size={14} />
            </button>
          )}
          {(!short || r?.mode === "longer") && run.prompt.mode === "think" && (
            <button onClick={() => runAgent("", "shorter", [], true)}>Shorten thinking</button>
          )}
          {(!short || r?.mode === "shorter") && run.diagnostics?.thinking?.closed && (
            <button onClick={() => runAgent("", "longer", [], true)}>Extend thinking</button>
          )}
          {!short && !!run.diagnostics?.loops.length && (
            <button onClick={() => runAgent("", "loop", [], true)}>Break a loop</button>
          )}
          {(!short || r?.mode === "kind") && run.prompt.mode !== "think" && (
            <button
              onClick={() =>
                runAgent(
                  r?.behavior?.action ? "Can the character make a more selfish choice?" : "",
                  "villain",
                  [],
                  !short,
                )
              }
            >
              Darker character
            </button>
          )}
          {(!short || r?.mode === "villain") && run.prompt.mode !== "think" && (
            <button
              onClick={() =>
                runAgent(
                  r?.behavior?.action ? "Can the character make a more generous choice?" : "",
                  "kind",
                  [],
                  !short,
                )
              }
            >
              Kinder character
            </button>
          )}
          {(!short || !r.goal) && (
            <button
              type="button"
              onClick={() => {
                edit(true)
                setMode("seek")
                question("Make this story more mysterious")
                scope(true)
                terms("")
                requestAnimationFrame(() =>
                  document.querySelector<HTMLInputElement>(".question-bar input")?.select(),
                )
              }}
            >
              Change the mood
            </button>
          )}
          {short && r.goal && !r.behavior && (
            <button onClick={() => runAgent("", "explain", [], false)}>Explain this step</button>
          )}
        </div>
      )}
      {r ? (
        <Report r={r} refine={refine} />
      ) : (
        <div className="first-question">
          <div>
            <Sparkles fill="currentColor" />
            <strong>Start with “{word}”</strong>
          </div>
          <p>
            {steer
              ? "Tell Qwen what you want. It will turn your goal into visible target words, test real activation changes and recommend a measured edit."
              : "Pick a word or name it in quotes. Qwen will read the layers, inspect labeled units and test changes on the original prefix."}
          </p>
          <p>Only the chosen decision changes. A broad style goal uses word matches as a proxy.</p>
        </div>
      )}
    </div>
  )
}
