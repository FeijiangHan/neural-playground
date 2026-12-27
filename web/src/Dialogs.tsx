import { chosen } from "./types"
import { useEffect, useRef, useState } from "react"
import { ArrowRight, Check, ChevronRight, Download, GitFork, X } from "lucide-react"
import { studio, useStudio } from "./studio"
import { tag, tokenText } from "./format"
import { ChangeLabel } from "./Results"
import { locationLabel } from "./Composer"
import { LibraryView } from "./Library"
import { LensDialog } from "./LensStage"
import { PromptPairs } from "./PromptPairs"
import { Agent } from "./Agent"
import type { Options } from "./types"

function SearchSettings() {
  const { options, run } = useStudio()
  const [draft, update] = useState(options)
  function set(key: keyof Options, value: number | boolean | string) {
    const updated = { ...draft, [key]: value }
    if (["groups", "positions", "per_type"].includes(key))
      updated.budget = Math.min(156, updated.positions * (2 * updated.per_type + (updated.groups ? 1 : 0)))
    update(updated)
  }
  return (
    <form
      className="search-settings"
      onSubmit={(e) => {
        e.preventDefault()
        studio.find(draft)
      }}
    >
      <p>Look for the closest decisions with a visible continuation. Test each mute on a clean prefix.</p>
      <label>
        Steps to check
        <input
          min="1"
          max="12"
          value={draft.positions || ""}
          type="number"
          required
          onChange={(e) => set("positions", Number(e.target.value))}
        />
      </label>
      <label>
        Units per type at each step
        <input
          min="1"
          max="6"
          type="number"
          required
          value={draft.per_type || ""}
          onChange={(e) => set("per_type", Number(e.target.value))}
        />
      </label>
      <label>
        Maximum tests
        <input
          min="1"
          max="156"
          type="number"
          required
          value={draft.budget || ""}
          onChange={(e) => set("budget", Number(e.target.value))}
        />
      </label>
      <label>
        Rank candidates by
        <select value={draft.ranking} onChange={(e) => set("ranking", e.target.value)}>
          <option value="sensitivity">Activation × gradient</option>
          <option value="write">Estimated write size</option>
        </select>
      </label>
      <label>
        Try joint mutes if needed
        <input type="checkbox" checked={draft.groups} onChange={(e) => set("groups", e.target.checked)} />
      </label>
      <p className="note">
        Up to {Math.min(draft.budget, draft.positions * draft.per_type * 2)} single mutes across MLP and
        attention OV. {draft.groups ? "Spare tests can mute up to four units together." : ""} A flip is
        possible, never guaranteed.
      </p>
      <button className="primary" disabled={!run || run.steps.length < 2}>
        <GitFork /> Find a fork
      </button>
    </form>
  )
}

function ModelDetails() {
  const { model: m } = useStudio()
  const layers = [...new Set(m.sites?.map((s) => s.layer))]
  return (
    <div className="model-detail">
      <h3>{m.checkpoint}</h3>
      <p>
        {locationLabel(m.location === "remote", m.device)} · {m.status}
      </p>
      {m.error && <p>{m.error}</p>}
      {m.status === "ready" && (
        <>
          <dl>
            <dt>Hardware</dt>
            <dd>{m.hardware}</dd>
            <dt>Compute</dt>
            <dd>
              {m.device} · {m.dtype}
            </dd>
            <dt>Backend</dt>
            <dd>{m.backend}</dd>
            <dt>Libraries</dt>
            <dd>
              torch {m.torch} · HF {m.transformers}
            </dd>
            <dt>Vocabulary</dt>
            <dd>{m.vocab_size?.toLocaleString("en-US")} IDs</dd>
            <dt>Limits</dt>
            <dd>
              {m.max_input} input IDs · {m.max_new?.toLocaleString()} {m.sampling ? "total context" : "out"}
            </dd>
            <dt>Revision</dt>
            <dd>{m.revision}</dd>
            <dt>Readouts</dt>
            <dd>{["Logit", ...Object.values(m.lenses ?? {}).map((v) => v.name)].join(" · ")}</dd>
          </dl>
          {m.lenses && Object.keys(m.lenses).length < 3 && (
            <p className="note">
              Some fitted readouts are unavailable. Check the model revision and run{" "}
              <code>python -m tools.fetch_maps --check</code> on the model host.
            </p>
          )}
          {!m.lenses && (
            <p className="note">
              This server predates the fitted lenses and prompt pairs. Restart the model server from the
              updated project to enable them.
            </p>
          )}
          <p>
            Greedy by default. Sampling uses a fixed seed. Each step uses a fresh prefix. Chat keeps thinking
            off. Think opens the model’s native thinking block. Raw completion uses the exact text.
          </p>
          <details>
            <summary>
              {layers.length} layers · {m.sites?.length} projection inputs
            </summary>
            {m.sites?.map((site) => (
              <div className="site" key={site.path}>
                <code>{site.path}</code>
                <b>{site.width}</b>
              </div>
            ))}
          </details>
        </>
      )}
      <p className="note">
        Requests go to the connected model host. This app keeps answers in memory. Clear the session to remove
        the current answer from the host.
      </p>
    </div>
  )
}

function History() {
  const { branches, branch } = useStudio()
  return (
    <div className="branch-list">
      <p>Each branch starts from the original answer with a single edit.</p>
      <button className="subtle" onClick={studio.original}>
        Back to original
      </button>
      {branches.map((b, i) => (
        <button
          className="history-item"
          key={b.branch_id}
          aria-pressed={b.branch_id === branch?.branch_id}
          onClick={() => studio.openTest(b.edit, false, b)}
        >
          <span>
            #{i + 1} · t {b.edit.step}
          </span>
          <div>
            <ChangeLabel e={b.edit} />
            <small>{b.edit.applied.map((a) => tag(a.unit) + " × " + a.gain).join(", ")}</small>
          </div>
          <ChevronRight />
        </button>
      ))}
    </div>
  )
}

function Tokens() {
  const { run, cursor } = useStudio()
  const [source, set] = useState(cursor?.source ?? "output")
  const view = useRef<HTMLDivElement>(null)
  useEffect(() => {
    view.current
      ?.querySelector('[aria-pressed="true"]')
      ?.scrollIntoView({ block: "center", behavior: "instant" })
  }, [source])
  if (!run) return null
  const list =
    source === "input"
      ? run.prompt.ids.map((id, i) => ({
          id,
          text: run.prompt.pieces[i],
          framed: i < run.prompt.start || i >= run.prompt.end,
        }))
      : run.steps.map((s) => ({ id: s.token_id, text: tokenText(chosen(s)), framed: false }))
  return (
    <div className="token-dialog">
      <div className="mode-select">
        <button aria-pressed={source === "input"} onClick={() => set("input")}>
          Input
        </button>
        <button aria-pressed={source === "output"} onClick={() => set("output")}>
          Output
        </button>
      </div>
      <p className="note">
        {source === "input"
          ? "Input includes template tokens. Labels show raw tokenizer pieces."
          : "Choose the exact prediction to rewind. ␣ marks a space, ↵ a newline."}{" "}
        Indexing starts at 0.
      </p>
      <div className="token-list" ref={view}>
        {list.map((x, index) => (
          <button
            key={index}
            aria-pressed={cursor?.source === source && cursor.index === index}
            aria-label={source + " index " + index + " ID " + x.id}
            onClick={() => studio.go({ source, index }, { sheet: true })}
          >
            <span>{index}</span>
            <b>{x.text}</b>
            {x.framed && <small>template</small>}
            <code>{x.id}</code>
            <ArrowRight size={14} />
          </button>
        ))}
      </div>
    </div>
  )
}

function About() {
  if (studio.state.view === "guide")
    return (
      <div className="about">
        <h3>1. Ask anything</h3>
        <p>
          Use your own words or start with an example. Press Enter to send and Shift + Enter for a new line.
          Chat and Greedy keep the experiments repeatable.
        </p>
        <h3>2. Pick a word</h3>
        <p>
          Choose Why this answer to follow a decision. Tap a word to see which alternatives competed at each
          layer. Compare examples to test whether a channel responds to a pattern.
        </p>
        <h3>3. Check a mistake</h3>
        <p>
          Debug can check simple arithmetic and letter counts. For other topics, give it a reference. It tests
          small changes inside the model and checks what comes next. Each edit lasts one step.
        </p>
        <p className="note">
          Switch to Lab for every recorded step, manual controls and the neuron library. Select the logo to
          clear your session.
        </p>
      </div>
    )
  return (
    <div className="about">
      <h3>1. Explore a decision</h3>
      <p>
        Pick an output word or drag the timeline. The top five probabilities come from the full vocabulary. A
        small gap means the top two logits were close. Set a different rival by choosing a row.
      </p>
      <h3>2. Rewind and test</h3>
      <p>
        Open Model view. MLP neurons and attention OV channels are measured at their output projection inputs.
        Pin a unit to follow its signed activation. Peak jumps to the largest magnitude. Replay uses stored
        decisions.
      </p>
      <p>
        Mute sets the selected activation to zero at just one position. Restore reruns it at 100%. Hold
        Compare to see the original odds. Δ measures the change in the lead of the original token a over the
        same rival b.
      </p>
      <h3>3. Follow the fork</h3>
      <p>
        Find a fork tests small edits on the current answer. Only a change in the winning token ID is a flip.
        Create branch continues from that winner with every edit removed.
      </p>
      <p className="note">
        Use ← and → to step through a response. Space starts or pauses replay. Escape closes a panel. All
        steps and layer numbers start at 0.
      </p>
    </div>
  )
}

function Export() {
  const { exporting, edit, branch, analysis, run, story } = useStudio()
  const [study, toggle] = useState(false)
  const [reading, include] = useState(false)
  return (
    <div>
      <p>
        The JSON contains <strong>your original prompt</strong>, rendered input, full token IDs, recorded
        top-five scores and model settings{edit ? ", the selected experiment" : ""}
        {branch ? " and its continuation" : ""}.
      </p>
      {analysis?.status === "complete" && analysis.run_id === run?.run_id && (
        <label className="include-study">
          <input type="checkbox" checked={study} onChange={(e) => toggle(e.target.checked)} />
          <span>
            Include the latest Qwen investigation at step {analysis.step}, your question, measurements and any
            retest prompts.
          </span>
        </label>
      )}
      {story?.status === "complete" && story.run_id === run?.run_id && (
        <label className="include-study">
          <input type="checkbox" checked={reading} onChange={(e) => include(e.target.checked)} />
          <span>
            Include Why this answer at step {story.step}, the latest measured comparison and all sentences in
            the completed pattern test.
          </span>
        </label>
      )}
      <p>Check for sensitive details before sharing it.</p>
      <button className="primary" onClick={() => void studio.download(study, reading)} disabled={exporting}>
        <Download /> Download with prompt
      </button>
    </div>
  )
}

export function Dialogs() {
  const { dialog } = useStudio()
  const modal = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = modal.current
    if (dialog && el && !el.open) el.showModal()
    return () => el?.close()
  }, [dialog])
  if (!dialog) return null
  const bodies = {
    pairs: <PromptPairs />,
    lenses: <LensDialog />,
    agent: <Agent />,
    library: <LibraryView />,
    about: <About />,
    info: <ModelDetails />,
    options: <SearchSettings />,
    history: <History />,
    tokens: <Tokens />,
    export: <Export />,
  }
  const names = {
    pairs: "Compare prompts",
    lenses: "Compare lenses",
    agent: "Ask Qwen",
    library: "Neuron library",
    about: "How it works",
    info: "Model details",
    options: "Search settings",
    history: "Branch history",
    tokens: "Exact tokens",
    export: "Export experiment",
  }
  const close = () => studio.closeDialog()
  return (
    <dialog
      className={"modal " + dialog + "-dialog"}
      ref={modal}
      aria-labelledby="dialog-title"
      onCancel={close}
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <div className="modal-body">
        <div className="modal-head">
          <h2 id="dialog-title">{names[dialog]}</h2>
          <button className="icon" aria-label="Close dialog" onClick={close}>
            <X />
          </button>
        </div>
        {bodies[dialog]}
        {dialog === "about" && (
          <button className="primary" onClick={close}>
            <Check /> Got it
          </button>
        )}
      </div>
    </dialog>
  )
}
