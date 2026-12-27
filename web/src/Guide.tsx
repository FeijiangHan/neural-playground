import { useEffect, useLayoutEffect, useRef } from "react"
import {
  ArrowRight,
  ArrowUpRight,
  Bug,
  Calculator,
  Check,
  ChevronDown,
  ChevronLeft,
  Download,
  FlaskConical,
  GitBranch,
  Heart,
  Lightbulb,
  LoaderCircle,
  Pencil,
  Plus,
  ScanText,
  Trash2,
  X,
} from "lucide-react"
import { Composer, Status, Stop, locationLabel } from "./Composer"
import { tokenName } from "./LayerMovie"
import { ComparePrompts } from "./PromptPairs"
import { Silk } from "./Silk"
import { Why } from "./Why"
import { Debug } from "./Debug"
import { studio, useStudio } from "./studio"
import type { Branch, Group, Run } from "./types"
import { short } from "./format"
import { chosen } from "./types"

const samples = [
  { name: "I love you", detail: "Does it recognize affection?", prompt: "I love you", icon: Heart },
  {
    name: "An extra r",
    detail: "Can you catch the mistake?",
    prompt: "How many r's are in strawberrry?",
    icon: ScanText,
  },
  {
    name: "Check the math",
    detail: "Can one change fix a sum?",
    prompt: "What is 2047 + 958? Reply with just the number.",
    icon: Calculator,
  },
]

function Welcome() {
  const { text, job, model } = useStudio()
  return (
    <main className="guide-start">
      <Silk />
      <h1>
        What made it <span>say that?</span>
      </h1>
      <p className="guide-sub">Ask a model anything. Follow a word through its layers or test a fix.</p>
      <Status />
      {model.status === "ready" && (
        <button
          type="button"
          className="guide-model"
          aria-haspopup="dialog"
          onClick={() => studio.patch({ dialog: "info" })}
        >
          <strong>{model.checkpoint?.replace("Qwen/", "")}</strong>
          {locationLabel(model.location === "remote", model.device)}
          <span>Ready</span>
          <ChevronDown size={13} />
        </button>
      )}
      <Composer compact key={studio.homeKey} />
      <div className="quick-starts" role="group" aria-label="Example prompts">
        {samples.map(({ name, detail, prompt, icon: Icon }) => (
          <button
            key={name}
            title={prompt}
            disabled={!!job}
            aria-pressed={text === prompt}
            onClick={() => {
              studio.patch({ text: prompt, mode: "chat", length: 0, sampling: undefined, error: "" })
              const field = document.querySelector<HTMLTextAreaElement>('textarea[aria-label="Prompt"]')
              field?.focus({ preventScroll: true })
              field?.setSelectionRange(prompt.length, prompt.length)
            }}
          >
            <span className="sample-icon">
              <Icon size={20} />
            </span>
            <span>
              <b>{name}</b>
              <small>{detail}</small>
            </span>
            {text === prompt ? <Check size={16} /> : <ArrowUpRight size={16} />}
          </button>
        ))}
      </div>
      <ComparePrompts />
      <p className="guide-credit">
        Neural Time Machine <span /> An AI Edge Gallery prototype
      </p>
    </main>
  )
}

export function AnswerActions({ lab = false }: { lab?: boolean }) {
  const { panel, job, run, selectedWord, story, cursor, rewound } = useStudio()
  if (!run) return null
  const picked = lab
    ? rewound && cursor?.source === "output"
      ? cursor.index
      : undefined
    : (selectedWord ?? story?.step)
  const check = run.diagnostics
  const issue =
    check?.arithmetic?.status === "mismatch" ||
    !!(check?.count && check.count.reported !== check.count.expected)
  return (
    <div
      className={"answer-actions" + (lab ? " lab-actions" : "")}
      role="group"
      aria-label="Explain or debug this answer"
    >
      <button
        aria-pressed={!lab && panel === "why"}
        aria-label="Why this answer?"
        className="why-button"
        disabled={!!job}
        onClick={() => void studio.why(picked)}
      >
        <Lightbulb size={18} />
        Why this answer?
      </button>
      <button
        aria-pressed={!lab && panel === "debug"}
        className="debug-button"
        aria-label="Debug"
        disabled={!!job}
        onClick={() => void studio.debug()}
      >
        <Bug size={18} /> Debug{" "}
        {issue && <span className="issue-dot" title="Answer differs from the independent check" />}
      </button>
      {!lab && panel && (
        <button
          className="icon close-panel"
          aria-label="Back to answer"
          title="Back to answer"
          disabled={!!job}
          onClick={() => studio.backToAnswer()}
        >
          <X />
        </button>
      )}
    </div>
  )
}

export function highlight(groups: Group[], index?: number) {
  return groups.map((g) =>
    index != null && g.start <= index && index < g.end ? <mark key={g.start}>{g.text}</mark> : g.text,
  )
}

function Answer({ run }: { run: Run }) {
  const { selectedWord, story, job, panel, analysis, model } = useStudio()
  const ref = useRef<HTMLDivElement>(null)
  const live = run.finish === "running"
  const close =
    run.prompt.mode === "think" ? run.steps.findIndex((s) => s.token_id === model.think_end_id) : -1
  const thoughts =
    run.prompt.mode === "think" ? run.groups.filter((g) => close === -1 || g.start < close) : []
  const shown =
    run.prompt.mode === "think" ? run.groups.filter((g) => close >= 0 && g.start > close) : run.groups
  const focus =
    panel === "why"
      ? story?.step
      : panel === "debug" && analysis?.status === "busy"
        ? analysis.step
        : selectedWord
  useLayoutEffect(() => {
    const div = ref.current
    if (!div) return
    if (live) div.scrollTop = div.scrollHeight
    else if (focus != null) {
      const m = div.querySelector<HTMLElement>("[aria-pressed=true]")
      if (m) div.scrollTop = Math.max(0, m.offsetTop - div.clientHeight / 2)
    } else if (div.scrollHeight > div.clientHeight) div.scrollTop = 0
  }, [run.steps.length, live, focus])
  function text(groups: Group[]) {
    if (live) return groups.map((v) => v.text).join("")
    return groups.map((g) => {
      const chosen = g.start <= (focus ?? -1) && (focus ?? -1) < g.end
      if (!g.text.trim() && !chosen) return g.text
      const lead = g.text.match(/^\s*/)?.[0] ?? ""
      return (
        <span key={g.start}>
          {lead}
          <button
            className="answer-token"
            aria-pressed={chosen}
            disabled={!!job}
            aria-label={"Inspect " + (g.text.trim() || "space") + " at step " + g.start}
            onClick={() => {
              if (panel === "debug") {
                studio.focusWord(g.start)
                const manual = document.querySelector<HTMLDetailsElement>(".manual-choice")
                if (manual) manual.open = true
                requestAnimationFrame(() => document.querySelector<HTMLElement>("#wanted-term")?.focus())
              } else void studio.why(g.start, "layers")
            }}
          >
            {g.text.slice(lead.length) || "↵"}
          </button>
        </span>
      )
    })
  }
  return (
    <div className="guide-output">
      <div className="guide-caption">
        <img src="/mark.svg" width="19" height="19" alt="" />
        {model.checkpoint?.split("/").at(-1) ?? "Reply"}
        <span className="reply-state" role="status">
          {live
            ? "Generating"
            : run.finish === "eos"
              ? ""
              : run.finish === "stopped"
                ? "Stopped"
                : run.finish === "error"
                  ? "Interrupted"
                  : "Limit reached"}{" "}
          {run.steps.length} tokens
        </span>
        {live && <Stop />}
      </div>
      <div
        ref={ref}
        dir="auto"
        className={"answer-copy" + (run.prompt.mode === "raw" ? " mono" : "")}
        aria-label="Original answer"
      >
        {!!thoughts.length && (
          <details
            className="guide-thinking"
            key={String(close >= 0)}
            open={close < 0 || (focus != null && focus < close)}
          >
            <summary>
              <ChevronDown size={15} />
              Thinking text
            </summary>
            {text(thoughts)}
          </details>
        )}
        {text(shown)}
        {live && <i className="guide-caret" />}
        {!run.groups.length && !live && (
          <span className="quiet">
            {run.steps.length ? "The model emitted no visible text." : "No tokens recorded. Try again."}
          </span>
        )}
      </div>
      {!live && !!run.steps.length && (
        <>
          <div className="action-footer">
            <AnswerActions />
            {!panel && (
              <small>{run.sampling ? "Sampled · read only" : "Or tap any word to explore it"}</small>
            )}
          </div>
        </>
      )}
    </div>
  )
}

export function ComparisonReply({ editId }: { editId: string }) {
  const { branch, job, run } = useStudio()
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (box.current && branch?.edit.edit_id === editId)
      box.current.scrollIntoView({ block: "nearest", behavior: reduced() ? "instant" : "smooth" })
  }, [branch?.branch_id, editId])
  if (!run || !branch || branch.edit.edit_id !== editId) return null
  return (
    <div className="alternate-box" ref={box}>
      <div className="caption-line">
        <GitBranch size={17} />
        <b>One-step replay</b>
        {job === "branches" ? (
          <Stop />
        ) : (
          <button
            className="icon"
            aria-label="Close replay"
            onClick={() => studio.patch({ branch: undefined })}
          >
            <X />
          </button>
        )}
      </div>
      <div className="reply-pair">
        <ReplayPass title="Original" run={run} step={branch.edit.step} />
        <ReplayPass title="After the edit" run={run} branch={branch} step={branch.edit.step} />
      </div>
      <p className="quiet">
        {branch.edit.step === 0
          ? "This changes the first reply token."
          : branch.edit.step === 1
            ? "Both runs share the first reply token."
            : "Both runs share the first " + branch.edit.step + " reply tokens."}{" "}
        The model continues normally after the highlighted step.
      </p>
    </div>
  )
}

function ReplayPass({
  title,
  run,
  branch,
  step,
}: {
  title: string
  run: Run
  branch?: Branch
  step: number
}) {
  const box = useRef<HTMLDivElement>(null)
  const item = branch ?? run
  const live = item.finish === "running"
  useLayoutEffect(() => {
    const b = box.current
    if (!b) return
    const mark = b.querySelector("mark")
    if (mark) b.scrollTop = Math.max(0, mark.offsetTop - 28)
  }, [branch?.branch_id, item.groups.length, live])
  return (
    <section>
      <div className="mini-label">{title}</div>
      <div className="replay-pass" tabIndex={0} ref={box} dir="auto">
        {highlight(item.groups, step)}
        {live ? (
          <i className="guide-caret" />
        ) : item.finish !== "eos" ? (
          <small> {item.finish === "limit" ? "Limit reached" : item.finish}</small>
        ) : item.groups.every((g) => g.end <= step) ? (
          <small> End of reply</small>
        ) : null}
      </div>
    </section>
  )
}

export function reduced() {
  return matchMedia("(prefers-reduced-motion: reduce)").matches
}
export function Progress({ children }: { children: React.ReactNode }) {
  return (
    <div className="activity-progress">
      <LoaderCircle className="spin" size={17} />
      <span role="status">{children}</span>
      <Stop label="Stop" />
    </div>
  )
}
export function LabLink({ step, label = "Explore in Lab" }: { step?: number; label?: string }) {
  const { job } = useStudio()
  return (
    <button
      className="link inspect-lab"
      disabled={!!job}
      onClick={() => {
        if (step != null && studio.state.cursor?.index !== step) studio.focusWord(step)
        studio.switchView("lab")
      }}
    >
      <FlaskConical size={15} />
      {label}
      <ArrowRight size={14} />
    </button>
  )
}

function Session({ run }: { run: Run }) {
  const { job, panel, editor, story, analysis } = useStudio()
  const stage = panel === "why" ? story?.status : analysis?.request?.audit ? analysis.status : undefined
  const report = useRef<HTMLElement>(null)
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [run.run_id])
  useEffect(() => {
    if (!panel || !report.current || editor) return
    const target = report.current
    const id = requestAnimationFrame(() => {
      const y = target.getBoundingClientRect().top
      const top = innerWidth > 810 ? Math.min(168, innerHeight * 0.17) : 80
      if (y > top + 36 || y < 25)
        window.scrollBy({ top: y - top, behavior: reduced() ? "instant" : "smooth" })
    })
    return () => cancelAnimationFrame(id)
  }, [panel, editor, stage])
  return (
    <main className={"guide-session" + (panel ? " has-panel" : "")}>
      <h1 className="accessible-title">Explore this reply</h1>
      <div className="session-bar">
        <button
          className="link"
          onClick={() => {
            studio.reset()
            window.scrollTo(0, 0)
          }}
        >
          <Plus size={17} />
          New prompt
        </button>
        <div />
        {!job && !!run.steps.length && (
          <>
            <LabLink step={panel === "why" ? story?.step : undefined} />
            <button
              className="icon"
              title="Export experiment"
              aria-label="Export experiment"
              onClick={() => studio.patch({ dialog: "export" })}
            >
              <Download />
            </button>
          </>
        )}
      </div>
      <div className="exchange">
        {editor ? (
          <Composer compact />
        ) : (
          <div className="guide-question">
            <div>
              <div className="mini-label">You</div>
              <p tabIndex={0} dir="auto">
                {run.prompt.text}
              </p>
            </div>
            <button
              className="icon"
              title="Edit prompt"
              aria-label="Edit prompt"
              disabled={!!job}
              onClick={() => {
                studio.original()
                studio.patch({ editor: true })
                requestAnimationFrame(() =>
                  document.querySelector<HTMLTextAreaElement>('textarea[aria-label="Prompt"]')?.focus(),
                )
              }}
            >
              <Pencil size={17} />
            </button>
          </div>
        )}
        {!editor && <Answer run={run} />}
      </div>
      {!editor && panel && (
        <section
          aria-label={panel === "why" ? "Why this answer" : "Debug answer"}
          className={"story-panel panel-" + panel}
          ref={report}
          key={panel}
        >
          {panel === "why" ? <Why run={run} /> : <Debug run={run} />}
        </section>
      )}
      {!editor && !job && panel && (
        <div className="story-exit">
          <button
            className="link"
            onClick={() => {
              studio.backToAnswer()
              window.scrollTo({ top: 0, behavior: reduced() ? "instant" : "smooth" })
            }}
          >
            <ChevronLeft size={15} /> Back to answer
          </button>
          <button className="link" onClick={() => studio.reset()}>
            <Trash2 size={15} />
            Clear session
          </button>
        </div>
      )}
    </main>
  )
}
export function Guide() {
  const { run } = useStudio()
  return run ? <Session key={run.run_id} run={run} /> : <Welcome />
}

export function decisionName(run: Run, step: number) {
  const span = run.groups.find((g) => g.start <= step && g.end > step)
  const t = run.steps[step] ? chosen(run.steps[step]) : undefined
  return span?.text.trim() || (t ? (t.special || !t.text.trim() ? tokenName(t.text) : short(t)) : "…")
}
