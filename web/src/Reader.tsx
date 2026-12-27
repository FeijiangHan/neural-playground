import { useEffect, useMemo, useRef, useState } from "react"
import {
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  Download,
  GitBranch,
  History,
  Sparkles,
  Goal,
  PencilLine,
  RotateCcw,
  ScanLine,
  Trash2,
} from "lucide-react"
import { Composer, Stop } from "./Composer"
import { AnswerActions } from "./Guide"
import { Layers } from "./Layers"
import { Results } from "./Results"
import { Diagnosis, ThinkText, TimingChart } from "./Behavior"
import { studio, useStudio, useStep } from "./studio"
import { simpleRange, tag, words } from "./format"
import type { Branch, Finish, Group, Run } from "./types"

const finishLabel: Record<Finish, string> = {
  running: "Generating",
  limit: "Token limit",
  eos: "End token",
  stopped: "Stopped",
  error: "Interrupted",
}
export const textOf = (groups: Group[]) => groups.map((g) => g.text).join("")

function Text({ input = false, groups }: { input?: boolean; groups: Group[] }) {
  const { cursor, run, job, rewound, replay } = useStudio()
  const parent = useRef<HTMLSpanElement>(null)
  const source = input ? "input" : "output"
  const i = cursor?.source === source && (input || job !== "runs") ? cursor.index : -1
  const pieces = useMemo(() => words(groups), [groups])
  useEffect(() => {
    if (i < 0 || input || !rewound) return
    const node = parent.current?.querySelector(".selected-word")
    const box = node?.getBoundingClientRect()
    const viewport = document.querySelector(".book")?.getBoundingClientRect()
    if (node && box && viewport && (box.top < viewport.top + 12 || box.bottom > viewport.bottom - 12))
      node.scrollIntoView({ block: "center", behavior: "instant" })
  }, [i, input, rewound])
  return (
    <span ref={parent} className="words">
      {pieces.map((g) => {
        const selected = i >= g.start && i < g.end
        const echo = !input && run?.diagnostics?.loops.find((l) => g.start >= l.start && g.start < l.end)
        const future = !input && i >= 0 && g.start > i && rewound && !replay
        const label =
          (input ? "Input" : "Output") +
          " " +
          simpleRange(g.start, g.end - 1) +
          " " +
          (g.text.trim() || "whitespace")
        const disabled = !run || job === "runs" || job === "branches"
        const choose = () => {
          if (!disabled) studio.go({ source, index: g.start }, { sheet: true, keepFilters: true })
        }
        const props = {
          "data-start": g.start,
          "data-end": g.end,
          "aria-pressed": selected,
          title: label,
          "aria-label": label,
          onClick: choose,
          className:
            "word" +
            (selected ? " selected-word" : "") +
            (future ? " future" : "") +
            (input ? " in" : "") +
            (echo ? (g.start >= echo.start + echo.period ? " echo-copy" : " echo-first") : ""),
        }
        // A native button forms its own inline block. A newline inside it cannot
        // break the surrounding text, even under white-space: pre-wrap.
        if (/[\r\n]/.test(g.text))
          return (
            <span
              key={source + g.start}
              {...props}
              role="button"
              data-break={!g.text.trim()}
              aria-disabled={disabled}
              tabIndex={disabled ? -1 : 0}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault()
                  if (!event.repeat) choose()
                }
              }}
            >
              {g.text}
            </span>
          )
        return (
          <button key={source + g.start} {...props} disabled={disabled}>
            {g.text}
          </button>
        )
      })}
    </span>
  )
}

function PromptBar({ run }: { run: Run }) {
  const { editor, cursor, job } = useStudio()
  const [full, expand] = useState(false)
  if (editor) return <Composer compact />
  const long = run.prompt.text.length > 140 || run.prompt.text.split("\n").length > 2
  return (
    <div className={"prompt-read" + (run.prompt.mode === "raw" ? " code-read" : "")}>
      <div className="prompt-label">
        <span className="section-label">
          {run.prompt.mode === "chat"
            ? "Prompt"
            : run.prompt.mode === "think"
              ? "Thinking enabled"
              : "Raw completion"}
        </span>
        <span className="hint">
          {run.prompt.ids.length} input tokens{run.prompt.mode !== "raw" ? " incl. template" : ""}
        </span>
        <div className="tools">
          <button
            className="tiny edit-prompt"
            aria-label="Edit prompt"
            disabled={job === "runs" || job === "branches"}
            onClick={() => {
              if (studio.state.playing) studio.replay()
              studio.patch({ editor: true, sheet: false, resultsOpen: false, showLayers: false })
            }}
          >
            <PencilLine />
            <span>Edit prompt</span>
          </button>
          <button
            className="icon"
            title="Generate again"
            disabled={!!job}
            aria-label="Generate again"
            onClick={studio.retry}
          >
            <RotateCcw />
          </button>
          <button
            className="icon"
            title="Clear session"
            aria-label="Clear session"
            onClick={() => studio.reset()}
          >
            <Trash2 />
          </button>
        </div>
      </div>
      <div
        className={"prompt-content" + (long && !full && cursor?.source !== "input" ? " clamped" : "")}
        dir="auto"
      >
        <Text input groups={run.prompt.groups} />
      </div>
      {long && cursor?.source !== "input" && (
        <button className="link" onClick={() => expand(!full)}>
          {full ? "Collapse" : "Show full prompt"}
        </button>
      )}
    </div>
  )
}

function SplitReport({ run, branch }: { run: Run; branch: Branch }) {
  const orig = run.diagnostics?.thinking
  const { analysis } = useStudio()
  if (orig && branch.timing)
    return (
      <>
        <TimingChart
          a={orig}
          b={branch.timing}
          limit={run.finish === "stopped" ? run.steps.length : run.limit}
          step={branch.edit.step}
        />
        <div className="compare-timing">
          <b>One change at step {branch.edit.step}</b>
          <span>
            {branch.edit.applied
              .map((x) => tag(x.unit) + " × " + +(100 * x.gain).toFixed(2) + "%")
              .join(" · ")}
          </span>
          <button className="subtle" onClick={studio.original}>
            <ArrowLeft size={16} /> Back to original
          </button>
        </div>
        <details className="all-outputs">
          <summary>Compare all generated tokens</summary>
          <ForkText run={run} branch={branch} />
        </details>
      </>
    )
  if (orig && branch.finish === "running")
    return (
      <div className="live-time">
        <TimingChart
          a={orig}
          limit={run.finish === "stopped" ? run.steps.length : run.limit}
          step={branch.edit.step}
        />
        <p>Replaying the edited path · {branch.ids.length} tokens</p>
        <div className="live-budget">
          <i
            style={{
              width:
                (100 * branch.ids.length) /
                  (run.auto ? Math.max(1, branch.ids.length, run.steps.length) : run.limit) +
                "%",
            }}
          />
        </div>
      </div>
    )
  return (
    <>
      {analysis?.recommended === branch.edit.edit_id && analysis?.preview?.before_repeated != null && (
        <div className="branch-metric">
          <b>Exact loop tokens</b>
          <span>
            {analysis.preview.before_repeated} → {analysis.preview.after_repeated} in the first{" "}
            {analysis.preview.steps} steps
          </span>
        </div>
      )}
      <ForkText run={run} branch={branch} />
    </>
  )
}

function ForkText({ run, branch }: { run: Run; branch: Branch }) {
  const [side, toggle] = useState<"a" | "b">("b")
  const start = useRef<[number, number]>([0, 0])
  const n = branch.common
  // Keep partial byte sequences in the two arms until each has decoded fully.
  const complete = run.groups.filter((g) => g.end <= n && !g.incomplete)
  const boundary = complete.at(-1)?.end ?? 0
  const a = run.groups.filter((g) => g.start >= boundary)
  const b = branch.groups.filter((g) => g.start >= boundary)
  const same =
    !branch.edit.flip && branch.finish !== "running" && n === branch.ids.length && n === run.steps.length
  const pending = branch.ids.length === branch.edit.step && branch.finish === "running"
  return (
    <div className="comparison" aria-label="Branch comparison">
      <p className="article shared" dir="auto">
        {textOf(complete)}
      </p>
      {pending ? (
        <span className="hint">Starting the edited continuation…</span>
      ) : same ? (
        <div className="match-note">
          <span className="original-dot" />
          <span className="edited-dot" />
          Identical continuation · All {n} token IDs match
        </div>
      ) : (
        <>
          <svg
            className="fork-drawing"
            viewBox="0 0 600 38"
            preserveAspectRatio="none"
            fill="none"
            aria-hidden="true"
          >
            <path d="M300 0 C300 29 145 3 145 36" stroke="var(--blue)" strokeWidth="2" />
            <path d="M300 0 C300 29 455 3 455 36" stroke="var(--green)" strokeWidth="2" />
          </svg>
          <div className="phone-switch" aria-label="Compare continuations">
            {(["a", "b"] as const).map((s) => (
              <button
                key={s}
                aria-pressed={side === s}
                onPointerUp={(e) => {
                  if (e.pointerType === "touch") toggle(s)
                }}
                onClick={() => toggle(s)}
              >
                {s === "a" ? "Original" : "Edited"}
              </button>
            ))}
          </div>
          <div
            className={"arms side-" + side}
            onTouchStart={(e) => {
              start.current = [e.touches[0].clientX, e.touches[0].clientY]
            }}
            onTouchEnd={(e) => {
              const dx = e.changedTouches[0].clientX - start.current[0]
              const dy = e.changedTouches[0].clientY - start.current[1]
              if (Math.abs(dx) > 36 && Math.abs(dx) > Math.abs(dy) * 1.4) toggle(dx < 0 ? "b" : "a")
            }}
          >
            {([a, b] as const).map((list, index) => (
              <div className={"arm " + (index ? "edited" : "original")} key={index}>
                <div className="arm-title">
                  <span className={index ? "edited-dot" : "original-dot"} />
                  {index ? "Edited" : "Original"}
                  <small>{finishLabel[index ? branch.finish : run.finish]}</small>
                </div>
                <div className="article" dir="auto">
                  <mark>{list[0]?.text}</mark>
                  {textOf(list.slice(1))}
                  {index === 1 && branch.finish === "running" ? (
                    <span className="caret" />
                  ) : (
                    !list.length && <i className="hint">No visible continuation</i>
                  )}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
      <div className="branch-receipt">
        <GitBranch />
        <span>
          {n} shared output IDs · One-step edit at t = {branch.edit.step}
          <br />
          {branch.edit.applied
            .map((x) => tag(x.unit) + " × " + +(100 * x.gain).toFixed(2) + "%")
            .join("  /  ")}
        </span>
        {branch.finish !== "running" && (
          <button className="subtle" onClick={studio.original}>
            <ArrowLeft /> Back to original
          </button>
        )}
      </div>
    </div>
  )
}

export function Reader() {
  const {
    run,
    branch,
    branches,
    job,
    cursor,
    showLayers,
    resultsOpen,
    search,
    replay,
    playing,
    rewound,
    editor,
  } = useStudio()
  const step = useStep()
  const viewport = useRef<HTMLElement>(null)
  const liveEnd = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (job === "runs") liveEnd.current?.scrollIntoView({ block: "nearest" })
  }, [job, run?.steps.length])
  useEffect(() => {
    if (branch && !editor) viewport.current?.scrollTo({ top: 0 })
  }, [branch?.branch_id, editor])
  if (!run) return null
  const generated = job === "runs"
  const output = replay && step ? run.groups.filter((g) => g.end <= step.index + 1) : run.groups
  const close = run.steps.findIndex((t) => t.token_id === studio.state.model.think_end_id)
  return (
    <main className="book" ref={viewport} aria-label="Model response">
      <h1 className="lab-title">Neural Playground · Lab</h1>
      <PromptBar run={run} />
      {studio.state.pairRecord && (
        <button
          className="pair-reopen"
          aria-haspopup="dialog"
          disabled={!!job || playing}
          onClick={() => studio.patch({ dialog: "pairs" })}
        >
          Back to prompt comparison
        </button>
      )}
      {run.sampling && (
        <div className="sampling-note">
          Sampled · T {run.sampling.temperature} · P {run.sampling.top_p} · K {run.sampling.top_k || "all"} ·
          Seed {run.sampling.seed}
          <br />
          Choose Run greedy for edits and agent tests.
        </div>
      )}
      <section className={"answer" + (run.prompt.mode === "raw" ? " raw" : "")}>
        <div className="answer-heading">
          <div className="response-type">
            <span className={branch ? "double-dot" : "original-dot"} />
            <h2>{branch ? "Two paths" : replay ? "Replay" : generated ? "Generating" : "Original"}</h2>
          </div>
          <span className="hint answer-count">
            {replay && step ? step.index + 1 + " / " + run.steps.length : run.steps.length + " tokens"}
            {!generated && !replay && !branch && " · " + finishLabel[run.finish]}
          </span>
          <div className="tools">
            {generated || job === "branches" ? (
              <Stop />
            ) : (
              <>
                {!branch && rewound && !playing && (
                  <button className="tiny home" onClick={studio.original} aria-label="Back to original">
                    <ArrowLeft />
                    <span>Original</span>
                  </button>
                )}
                {branch && (
                  <button
                    className="tiny resume-edit"
                    disabled={!!job}
                    onClick={() => studio.resumeEdit()}
                    title="Keep all gains and make another branch"
                  >
                    <ArrowLeft size={14} /> Adjust gains
                  </button>
                )}
                {branches.length > 0 && (
                  <button
                    className="tiny"
                    disabled={!!job}
                    aria-label="Branch history"
                    onClick={() => studio.patch({ dialog: "history" })}
                  >
                    <History />
                    {branches.length}
                    <ChevronDown />
                  </button>
                )}
                <button
                  className="icon"
                  title="Export experiment"
                  aria-label="Export experiment"
                  disabled={!!job || playing}
                  onClick={() => studio.patch({ dialog: "export" })}
                >
                  <Download />
                </button>
              </>
            )}
          </div>
        </div>
        {branch ? (
          <SplitReport key={branch.branch_id} run={run} branch={branch} />
        ) : (
          <div className="article original-text" dir="auto" aria-label="Original answer">
            {run.prompt.mode === "think" ? (
              <ThinkText
                key={run.run_id}
                run={run}
                groups={<Text groups={close < 0 ? output : output.filter((g) => g.start <= close)} />}
              >
                {close >= 0 && <Text groups={output.filter((g) => g.start > close)} />}
              </ThinkText>
            ) : (
              <Text groups={output} />
            )}
            {generated && <span className="caret" ref={liveEnd} />}
            {!generated && !output.length && (
              <span className="hint">
                {run.steps.length
                  ? "No visible text at this position."
                  : "No tokens recorded. Generate again."}
              </span>
            )}
          </div>
        )}
        {!branch && !generated && !!run.steps.length && !playing && !replay && studio.state.model.reading && (
          <AnswerActions lab />
        )}
        {!run.sampling && !branch && !generated && !!step && !playing && !replay && <Diagnosis run={run} />}
        {!run.sampling &&
          !branch &&
          !generated &&
          !!step &&
          !playing &&
          !replay &&
          studio.state.model.agent && (
            <div className="assistant-entry">
              <div className="assistant-title">
                <Sparkles size={19} fill="currentColor" />
                <b>Ask Qwen</b>
              </div>
              <button
                className="ask-why"
                title="Explain this word"
                disabled={!!job}
                onClick={() => void studio.investigate("", "explain")}
              >
                Why <strong>{step.top[0].text.trim() || "this token"}</strong>?
              </button>
              <button className="ask-steer" disabled={!!job} onClick={() => studio.openAgent("seek")}>
                <Goal size={16} />
                Steer toward…
              </button>
              <button className="ask-any" disabled={!!job} onClick={() => studio.openAgent("ask")}>
                {studio.state.analysis?.status === "complete" && studio.state.analysis?.step === step.index
                  ? "Report & questions"
                  : "Ask a question"}{" "}
                <ChevronRight size={14} />
              </button>
            </div>
          )}
        {!branch && !generated && !!run.steps.length && (
          <div className="reader-footer">
            <button
              className="model-view"
              disabled={playing || !!job}
              aria-expanded={showLayers}
              onClick={() => {
                studio.patch({ showLayers: !showLayers, resultsOpen: false, sheet: false })
                if (!showLayers)
                  requestAnimationFrame(() =>
                    document.querySelector(".layers")?.scrollIntoView({ block: "nearest" }),
                  )
              }}
            >
              <ScanLine /> Model view <ChevronDown size={15} />
            </button>
            {search && (
              <button
                className="tiny"
                aria-expanded={resultsOpen}
                onClick={() => studio.patch({ resultsOpen: !resultsOpen, showLayers: false })}
              >
                Tests ({search.tests.length})<ChevronDown />
              </button>
            )}
            {!search && (
              <span className="hint guide">
                {cursor?.source === "input"
                  ? "Select an output word to test an edit."
                  : replay
                    ? "Playing recorded decisions."
                    : "Select any word to rewind."}
              </span>
            )}
          </div>
        )}
      </section>
      {!branch && resultsOpen && search && <Results />}
      {!branch && showLayers && <Layers />}
    </main>
  )
}
