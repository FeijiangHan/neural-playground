import { useRef, useState } from "react"
import { Workflow, Theater, Hourglass, Repeat2, TimerReset, Sparkles, Scale } from "lucide-react"
import scenes from "./cases.json"
import type { Mode as Question } from "./research"
import {
  SlidersHorizontal,
  ArrowUp,
  BookOpen,
  Braces,
  Check,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Cpu,
  Languages,
  Library,
  LoaderCircle,
  RotateCcw,
  Square,
  Sparkle,
  X,
} from "lucide-react"
import { studio, useStudio } from "./studio"
import type { Mode } from "./types"

const symbols: Record<string, typeof Workflow> = {
  why: Workflow,
  loop: Repeat2,
  timing: TimerReset,
  finish: Hourglass,
  voice: Theater,
  choice: Scale,
}
const descriptions: Record<string, string> = {
  why: "Follow a close call",
  loop: "Catch repeated text",
  timing: "Compare token counts",
  finish: "Try to finish in time",
  voice: "Change a trait",
  choice: "Let Qwen pick a verb",
}
type Scene = (typeof scenes)[number]

function Experiments({ selected, choose }: { selected?: Scene; choose: (s: Scene) => void }) {
  const { model } = useStudio()
  return (
    <section className="case-shelf" aria-label="Guided experiments">
      <div className="case-head">
        <span>
          <Sparkles size={16} fill="currentColor" /> Guided experiments
        </span>
        <small>Pick one, edit the prompt, then run it.</small>
      </div>
      <div className="case-grid">
        {scenes
          .filter((x) => x.format !== "think" || model.thinking)
          .map((x) => {
            const Icon = symbols[x.key]
            return (
              <button
                className={"case " + x.key}
                aria-description={descriptions[x.key]}
                title={x.prompt}
                key={x.key}
                aria-pressed={x.key === selected?.key}
                onClick={() => choose(x)}
              >
                <span>
                  <Icon strokeWidth={2.1} size={22} />
                  <ChevronRight size={16} />
                </span>
                <b>{x.name}</b>
                <small aria-hidden="true">{descriptions[x.key]}</small>
              </button>
            )
          })}
      </div>
    </section>
  )
}

export const examples = [
  {
    name: "Midnight mystery",
    mode: "chat",
    symbol: BookOpen,
    className: "story",
    prompt: "Write a three-sentence mystery about a scientist who opens a box at midnight. Surprise me.",
  },
  { name: "Python completion", mode: "raw", symbol: Braces, className: "code", prompt: "from django.conf" },
  {
    name: "Last train · 中文",
    mode: "chat",
    symbol: Languages,
    className: "train",
    prompt: "用三句话写一个发生在深夜地铁里的故事，最后一句出现一个意想不到的物品。",
  },
] as const

export function locationLabel(remote: boolean, device?: string) {
  if (
    /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) ||
    (navigator.maxTouchPoints > 0 && window.innerWidth <= 1024)
  )
    return "Connected host"
  return !remote ? "Local computer" : device && device !== "cuda" ? "Connected host" : "Remote GPU"
}

export function Header() {
  const { model, run, view, job, playing } = useStudio()
  return (
    <header className="mast">
      <div className="shell mast-inner">
        <button
          className="brand"
          aria-label="Neural Playground · Back to home"
          title="Back to home · Clear this session"
          onClick={() => {
            studio.reset()
            window.scrollTo(0, 0)
            requestAnimationFrame(() =>
              document
                .querySelector<HTMLTextAreaElement>('textarea[aria-label="Prompt"]')
                ?.focus({ preventScroll: true }),
            )
          }}
        >
          <img src="/mark.svg" alt="" width={34} height={34} />
          <span>Neural Playground</span>
        </button>
        {model.reading ? (
          <nav className="view-switch" aria-label="Workspace">
            <button
              aria-pressed={view === "guide"}
              disabled={!!job || playing}
              onClick={() => studio.switchView("guide")}
            >
              Guide
            </button>
            <button
              aria-pressed={view === "lab"}
              disabled={!!job || playing}
              onClick={() => studio.switchView("lab")}
            >
              Lab
            </button>
          </nav>
        ) : (
          <span className="mast-crumb">{run ? "Neural Time Machine" : "Gallery prototype"}</span>
        )}
        <div className="mast-end">
          {model.atlas && view === "lab" && (
            <button
              className="atlas-open"
              aria-label="Neuron library"
              onClick={() => studio.library()}
              title="Search labels and lenses"
              disabled={!!studio.state.job || studio.state.playing}
            >
              <Library size={17} />
              <span>Neuron library</span>
            </button>
          )}
          <button
            className="model-pill"
            title="Model details"
            aria-haspopup="dialog"
            onClick={() => studio.patch({ dialog: "info" })}
          >
            <span className={"status-light " + model.status} />
            <strong>{model.checkpoint?.replace("Qwen/", "") ?? "Model"}</strong>
            <span className="compute">
              {model.location ? locationLabel(model.location === "remote", model.device) : "Connecting"}
            </span>
            <span className="status-label">{model.status === "ready" ? "Ready" : model.status}</span>
            <ChevronDown size={15} />
          </button>
          <button
            className="icon help"
            onClick={() => studio.patch({ dialog: "about" })}
            aria-label="How it works"
            title="How it works"
          >
            <CircleHelp />
          </button>
        </div>
      </div>
    </header>
  )
}

export function Status() {
  const { model } = useStudio()
  if (model.status === "ready") return null
  const failed = ["error", "offline"].includes(model.status)
  return (
    <div className={"load-state " + (failed ? "failed" : "")} role="status">
      {failed ? <Cpu /> : <LoaderCircle className="spin" />}
      <div>
        <b>{failed ? "Model unavailable" : "Preparing the model"}</b>
        <div>
          {model.error || "Loading weights and checking the projection layers. You can write a prompt now."}
        </div>
      </div>
      {failed && (
        <button className="subtle" onClick={() => void studio.check(model.status === "error")}>
          <RotateCcw /> Retry
        </button>
      )}
    </div>
  )
}

export function Stop({ label = "Stop" }: { label?: string }) {
  const { stopping } = useStudio()
  return (
    <button className="stop" disabled={stopping} onClick={() => void studio.stop()}>
      <Square size={12} fill="currentColor" />
      {stopping ? "Stopping…" : label}
    </button>
  )
}

function Illustration() {
  return (
    <svg className="cover-art" aria-hidden="true" viewBox="0 0 256 133" fill="none">
      <defs>
        <linearGradient id="fork-a" x1="0%" x2="100%" y1="80%" y2="20%">
          <stop stopColor="#bac9fa" stopOpacity="0" />
          <stop offset=".48" stopColor="#779aff" />
          <stop offset="1" stopColor="#204bdf" />
        </linearGradient>
        <linearGradient id="fork-b" x1="0%" x2="100%" y1="20%" y2="80%">
          <stop stopColor="#b8c6fe" stopOpacity="0" />
          <stop offset=".48" stopColor="#a186ef" />
          <stop offset="1" stopColor="#00ac90" />
        </linearGradient>
      </defs>
      {Array.from({ length: 11 }, (_, i) => (
        <g key={i}>
          <path
            d={
              "M0 " +
              (34 + i * 6) +
              " C 50 " +
              (34 + i * 6) +
              " 74 95 120 68 S175 " +
              (9 + i * 3) +
              " 242 " +
              (9 + i * 3)
            }
            stroke="url(#fork-a)"
            strokeWidth="1.2"
          />
          <path
            d={
              "M0 " +
              (91 - i * 5) +
              " C 52 " +
              (100 - i * 5) +
              " 77 42 120 68 S175 " +
              (122 - i * 3) +
              " 242 " +
              (122 - i * 3)
            }
            stroke="url(#fork-b)"
            strokeWidth="1.2"
          />
        </g>
      ))}
      <g stroke="white" strokeWidth="3">
        <circle cx="120" cy="68" r="7" fill="#7561ef" />
        <circle cx="242" cy="24" r="6.6" fill="#265ee6" />
        <circle cx="242" cy="107" r="6.6" fill="#00987d" />
      </g>
    </svg>
  )
}

export function Composer({ compact = false }: { compact?: boolean }) {
  const { model, job, text, length, mode, run, pinnedRequest, sampling } = useStudio()
  const [settings, expand] = useState(false)
  const [prefs, setPrefs] = useState(false)
  const guide = studio.state.view === "guide"
  const [scene, choose] = useState<Scene>()
  const active = !pinnedRequest && scene?.format === mode ? scene : undefined
  const [custom, ask] = useState<string>()
  const investigating = !pinnedRequest && Boolean(active || custom !== undefined)
  const cancelQuestion = () => {
    if (scene && length === scene.limit) studio.patch({ length: 0 })
    choose(undefined)
    ask(undefined)
  }
  const field = useRef<HTMLTextAreaElement>(null)
  const loading = job === "runs"
  const example = (text: string, mode: Mode) => {
    cancelQuestion()
    studio.patch({ text, mode, error: "", ...(scene ? { length: 0 } : {}) })
    field.current?.focus()
  }
  return (
    <section className={"compose " + (compact ? "small" : "")} aria-label="Prompt editor">
      {!compact && (
        <div className="cover">
          <div>
            <div className="overline">
              <Sparkle size={16} fill="currentColor" /> Interactive model lab
            </div>
            <h1>Neural Time Machine</h1>
            <p>Ask why a word won. Change one step and watch the answer unfold.</p>
          </div>
          <Illustration />
        </div>
      )}
      {!compact && <Status />}
      {!compact && model.status === "ready" && !model.reading && (
        <p className="hint">Restart the inference server to enable Guide, Why this answer and Debug.</p>
      )}
      {model.status === "ready" && !model.sampling && (
        <p className="hint">Restart the server to enable automatic length and sampling.</p>
      )}
      <form
        className={"prompt-box" + (guide && !prefs ? " quick" : "")}
        onSubmit={(e) => {
          e.preventDefault()
          if (loading) return
          if (pinnedRequest) void studio.guided()
          else if (custom !== undefined)
            void studio.guided(custom.trim() ? "ask" : "explain", custom, "answer")
          else if (active)
            void studio.guided(active.action as Question, active.question, active.scope as "step" | "answer")
          else void studio.generateAndCheck()
        }}
      >
        <div className="prompt-head">
          <div className="mode-select" aria-label="Prompt format">
            {(["chat", "raw", "think"] as const)
              .filter((m) => m !== "think" || model.thinking)
              .map((m) => (
                <button
                  type="button"
                  aria-pressed={mode === m}
                  key={m}
                  onClick={() => {
                    cancelQuestion()
                    studio.patch({ mode: m })
                  }}
                >
                  {mode === m && <Check size={14} />}
                  {m === "chat" ? "Chat" : m === "think" ? "Think" : "Raw completion"}
                </button>
              ))}
          </div>
          <span className="hint format">
            {mode === "raw"
              ? "Exact text · No template"
              : mode === "think"
                ? "Native template · Thinking on"
                : "Native template · Thinking off"}
          </span>
          {text && (
            <button
              type="button"
              className="icon"
              aria-label="Clear prompt"
              title="Clear prompt"
              onClick={() => example("", mode)}
            >
              <X />
            </button>
          )}
        </div>
        <textarea
          aria-label="Prompt"
          ref={field}
          dir="auto"
          value={text}
          spellCheck={false}
          placeholder={
            mode === "raw"
              ? "Start a sentence or paste some code…"
              : guide
                ? "Ask anything, or try an example below…"
                : "Ask a question or start a story…"
          }
          className={mode === "raw" ? "mono" : ""}
          onChange={(e) => studio.patch({ text: e.target.value })}
          onKeyDown={(e) => {
            if (
              (e.metaKey || e.ctrlKey || (guide && !e.shiftKey)) &&
              e.key === "Enter" &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault()
              e.currentTarget.form?.requestSubmit()
            }
          }}
        />
        {investigating && (
          <div className="question-draft">
            <label htmlFor="after-generation">
              Investigate after generation <span>Separate from your prompt</span>
            </label>
            <div className="case-prompt">
              <Sparkles fill="currentColor" size={16} />
              <textarea
                rows={2}
                id="after-generation"
                aria-label="Investigate after generation"
                dir="auto"
                maxLength={320}
                value={custom ?? active?.question ?? ""}
                onKeyDown={(e) => {
                  if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !e.nativeEvent.isComposing)
                    e.currentTarget.form?.requestSubmit()
                }}
                placeholder="Which word was a close call, and what would change it?"
                onChange={(e) =>
                  ask(active && e.currentTarget.value === active.question ? undefined : e.currentTarget.value)
                }
              />
              <button
                type="button"
                aria-label="Remove investigation"
                className="icon"
                onClick={cancelQuestion}
              >
                <X size={16} />
              </button>
            </div>
          </div>
        )}
        {mode === "think" && (
          <small className="think-warning">
            {length
              ? "The budget includes thinking. Qwen may run out of tokens before answering."
              : "Thinking and answering continue until Qwen finishes or you press Stop."}
          </small>
        )}
        {model.sampling && (
          <div className="decode">
            <button
              type="button"
              className="decode-toggle"
              aria-expanded={settings}
              onClick={(e) => {
                if (settings && !e.currentTarget.form?.reportValidity()) return
                expand(!settings)
              }}
            >
              <SlidersHorizontal size={15} /> Decoding{" "}
              <strong>{sampling ? "Sample · " + sampling.temperature : "Greedy"}</strong>
              <ChevronDown size={15} />
            </button>
            <div hidden={!settings}>
              <div className="decode-panel">
                <div className="mode-select">
                  <button
                    type="button"
                    aria-pressed={!sampling}
                    onClick={() => studio.patch({ sampling: undefined })}
                  >
                    Greedy
                  </button>
                  <button
                    type="button"
                    disabled={investigating}
                    aria-pressed={!!sampling}
                    onClick={() =>
                      studio.patch({
                        sampling: sampling ?? { temperature: 0.7, top_p: 0.9, top_k: 20, seed: 42 },
                      })
                    }
                  >
                    Sample
                  </button>
                </div>
                <p>
                  {investigating
                    ? "Guided tests use Greedy. Remove the investigation to sample."
                    : sampling
                      ? "Explore sampled words and activations. Use Greedy for edits and agent tests. Change the seed for a new draw."
                      : "Recommended for experiments. Always pick the highest score so edits are repeatable."}
                </p>
                {sampling && (
                  <div className="decode-fields">
                    {(
                      [
                        ["temperature", "Temperature", 0.01, 2, 0.01],
                        ["top_p", "Top P", 0.01, 1, 0.01],
                        ["top_k", "Top K", 0, 248320, 1],
                        ["seed", "Seed", 0, 4294967295, 1],
                      ] as const
                    ).map(([key, label, min, max, step]) => (
                      <label key={key}>
                        {label}
                        <input
                          type="number"
                          required
                          min={min}
                          max={max}
                          step={step}
                          defaultValue={sampling[key]}
                          onChange={(e) =>
                            studio.patch({ sampling: { ...sampling, [key]: e.target.valueAsNumber } })
                          }
                        />
                      </label>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
        <div className="prompt-tools">
          {guide && (
            <button
              type="button"
              className="guide-prefs"
              title="Generation settings"
              aria-description="Generation settings"
              aria-expanded={prefs}
              onClick={(e) => {
                if (prefs && !e.currentTarget.form?.reportValidity()) return
                if (!prefs) expand(true)
                setPrefs(!prefs)
              }}
            >
              <SlidersHorizontal size={17} />{" "}
              {prefs ? "Done" : mode === "chat" ? "Chat" : mode === "think" ? "Think" : "Raw"}
              {!prefs && sampling && <span>Sample</span>}
              {!prefs && !!length && <span>{length} tokens</span>}
              <ChevronDown size={14} />
            </button>
          )}
          <label className="length" title="Leave blank to generate until the model ends or you press Stop">
            <span>Max tokens</span>
            <input
              type="number"
              inputMode="numeric"
              aria-label="Maximum new tokens"
              value={length || ""}
              min="1"
              max={model.max_new ?? 160}
              placeholder={model.sampling ? "Auto" : String(model.max_new ?? 160)}
              onChange={(e) => studio.patch({ length: Number(e.target.value) })}
            />
          </label>
          <div className="prompt-actions">
            {compact && run && (
              <button
                type="button"
                className="link"
                onClick={() =>
                  studio.patch({
                    editor: false,
                    text: run.prompt.text,
                    mode: run.prompt.mode,
                    length: run.auto ? 0 : run.limit,
                    sampling: run.sampling,
                  })
                }
              >
                Cancel
              </button>
            )}
            {!compact && <kbd>{/Mac/i.test(navigator.platform) ? "⌘" : "Ctrl"} ↵</kbd>}
            {model.agent && !sampling && !investigating && !pinnedRequest && !compact && (
              <button
                className="subtle generate-explain"
                type="button"
                onClick={() => {
                  ask("")
                  requestAnimationFrame(() => document.getElementById("after-generation")?.focus())
                }}
              >
                <Sparkles size={16} /> Add a question
              </button>
            )}
            {loading ? (
              <Stop />
            ) : (
              <button
                type="submit"
                className="primary generate"
                disabled={!text.trim() || model.status !== "ready"}
              >
                {pinnedRequest ? "Generate & trace" : investigating ? "Generate & test" : "Generate"}{" "}
                <ArrowUp size={19} />
              </button>
            )}
          </div>
        </div>
      </form>
      {!compact && model.agent && !pinnedRequest && (
        <Experiments
          selected={active}
          choose={(s) => {
            choose(s)
            ask(undefined)
            studio.patch({
              mode: s.format as Mode,
              text: s.prompt,
              length: s.limit,
              sampling: undefined,
              error: "",
            })
            requestAnimationFrame(() =>
              document.querySelector(".prompt-box")?.scrollIntoView({ block: "nearest" }),
            )
          }}
        />
      )}
      {studio.state.view === "lab" && (
        <div className="examples">
          <span>Try a prompt</span>
          {examples.map((x) => (
            <button key={x.name} onClick={() => example(x.prompt, x.mode)} disabled={loading}>
              <x.symbol className={x.className} size={17} />
              {x.name}
              <ChevronRight className="example-arrow" size={15} />
            </button>
          ))}
        </div>
      )}
      {!compact && pinnedRequest && (
        <div className="guided-action">
          <b>
            Trace {pinnedRequest.family.toUpperCase()} · L{pinnedRequest.layer} · {pinnedRequest.channel}{" "}
            {pinnedRequest.pole === 1 ? "+" : "−"}
          </b>
          <span>Choose a prompt to find where this unit is most active.</span>
          <button
            className="icon"
            aria-label="Remove trace request"
            onClick={() => studio.patch({ pinnedRequest: undefined })}
          >
            <X />
          </button>
        </div>
      )}

      {!compact && (
        <div className="explain-line">
          <div>
            <span>01</span>
            <b>Explore</b>
            <p>Look inside a word and see what else the model considered.</p>
          </div>
          <div>
            <span>02</span>
            <b>Rewind</b>
            <p>Slide back to a close decision or let the model find one.</p>
          </div>
          <div>
            <span>03</span>
            <b>Rewrite</b>
            <p>Mute a neuron for one step and compare both continuations.</p>
          </div>
        </div>
      )}
      {!compact && (
        <div className="start-meta">
          <Cpu size={15} />
          {model.checkpoint || "Model loading"} ·{" "}
          {model.location ? locationLabel(model.location === "remote", model.device) : "Connecting"} ·{" "}
          {sampling ? "Sampling" : "Greedy decoding"}
        </div>
      )}
    </section>
  )
}
