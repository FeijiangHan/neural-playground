import { useEffect, useState } from "react"
import {
  ArrowLeft,
  BookOpen,
  ChevronRight,
  ExternalLink,
  LoaderCircle,
  Pin,
  Search,
  SquareArrowOutUpRight,
} from "lucide-react"
import { request, problem, uid } from "./api"
import { useStudio, studio } from "./studio"
import { cardName, caption, coordinatesFor, where } from "./research"
import type { Address, Family, Label, Reference } from "./research"

const fields = ["fires", "attends", "key", "query", "writes"] as const
const names = {
  fires: "Often active for",
  attends: "May pick up",
  key: "Memory writes",
  query: "Memory reads",
  writes: "May favor",
}
const roles: Record<string, string> = {
  write_R: "Output direction",
  write_S: "Input-like footprint",
  write_orth_R: "Output beyond its reads",
  write_orth_S: "Footprint beyond its reads",
  read_R: "Read as a concept",
  read_S: "Likely inputs",
  value_R: "Value · concepts",
  value_S: "Value · inputs",
  gate_R: "Gate · concepts",
  gate_S: "Gate · inputs",
  k_read_R: "Key · concepts",
  q_read_R: "Query · concepts",
  k_read_S: "Key · inputs",
  q_read_S: "Query · inputs",
  logit: "Direct projection",
  drivers: "At the token",
  drivers_sum: "At token and next 16 positions",
  k_drivers: "Key drivers",
  q_drivers: "Query drivers",
  k_drivers_sum: "Key · 17 positions",
  q_drivers_sum: "Query · 17 positions",
  keys: "At the key",
  ov_R: "Head output",
  ov_S: "Head input",
  qk_S: "Query / key",
}
const lensHelp = {
  R: "Which tokens align after the later layers? This uses an averaged map and a signed direction.",
  S: "Which input tokens align with this read or write? These are reference embeddings.",
  Logit:
    "Direct read of this signed projection column through Qwen’s final norm and output head, before any later layers.",
  Drivers:
    "Which tokens drive this unit in the reference tests? Each token was inserted into eight documents.",
}
const namesList = Object.keys(lensHelp) as (keyof typeof lensHelp)[]
const describe = (text: string) => text.replaceAll("\n", "↵").replaceAll("\t", "⇥").replace(/^ /, "␣")
function TokenList({ ids, reference }: { ids: number[]; reference: Reference }) {
  return (
    <div className="ref-tokens">
      {ids.map((id) => (
        <span key={id} title={"Token ID " + id} dir="auto">
          {describe(reference.tokens[id] ?? "") || "#" + id}
        </span>
      ))}
    </div>
  )
}
function Notes({ label }: { label: Label }) {
  return (
    <div className="label-facts">
      {fields
        .filter((field) => label[field])
        .map((field) => (
          <div key={field}>
            <span>{names[field]}</span>
            <strong>{label[field]}</strong>
            <small title="Confidence assigned by the automatic labeler">
              {label[(field + "_conf") as keyof Label] != null
                ? Math.round(Number(label[(field + "_conf") as keyof Label]) * 100) + "%"
                : "—"}
            </small>
          </div>
        ))}
      {!caption(label) && (
        <p>No description was supplied for this sign. You can still inspect the token evidence.</p>
      )}
    </div>
  )
}

export function EvidenceCard({
  a,
  open,
  track = true,
}: {
  a: Address
  open?: (a: Address) => void
  track?: boolean
}) {
  const { run, model, job, selected, cursor } = useStudio()
  const [reference, set] = useState<Reference>()
  const [error, fail] = useState("")
  const [lens, mode] = useState<keyof typeof lensHelp>("R")
  const [contrast, z] = useState(false)
  const { layer, channel, pole, family } = a
  useEffect(() => {
    const ctrl = new AbortController()
    set(undefined)
    fail("")
    void request<Reference>("reference", { session_id: uid(), layer, channel, pole, family }, ctrl.signal)
      .then((r) => {
        if (!ctrl.signal.aborted) set(r)
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(problem(e))
      })
    return () => ctrl.abort()
  }, [layer, channel, pole, family])
  if (error) return <p role="alert">{error}</p>
  if (!reference || cardName(reference.label) !== cardName(a))
    return (
      <div className="ref-loading">
        <LoaderCircle className="spin" />
        Reading local evidence…
      </div>
    )
  const { label, evidence, parent } = reference
  const { ranks, stats } = evidence
  const unit = coordinatesFor(a)
  const live =
    unit &&
    selected &&
    selected.layer === layer &&
    selected.channel === channel &&
    selected.kind === unit.kind
      ? selected
      : undefined
  const raw = Object.keys(ranks).filter((k) => !k.endsWith("_z"))
  const keys = raw.filter((k) =>
    lens === "Drivers"
      ? k.includes("drivers") || k === "keys"
      : lens === "Logit"
        ? k === "logit"
        : k.endsWith("_" + lens) || k.endsWith("_" + lens + "_neg"),
  )
  const available = namesList.filter((l) => l !== "Logit" || unit)
  const quant = typeof stats.q99 === "number" ? stats.q99 : null
  return (
    <div className="evidence-card">
      <div className="ref-top">
        <b>{cardName(label)}</b>
        {family !== "head" && open && (
          <div className="switch-pair" role="group" aria-label="Activation sign">
            {([1, -1] as const).map((v) => (
              <button
                type="button"
                key={v}
                aria-pressed={pole === v}
                onClick={() => open({ ...where(a), pole: v })}
              >
                {v === 1 ? "+ Positive" : "− Negative"}
              </button>
            ))}
          </div>
        )}
      </div>
      {live && (
        <div className="sign-explainer">
          <span>
            Current {cursor?.source} · {live.activation.toFixed(4)}
          </span>
          {live.activation * pole > 0 ? (
            <span>
              Matching sign
              {quant !== null && Math.abs(live.activation) > quant ? " · above reference p99" : ""}
            </span>
          ) : (
            <span>Different from the current sign</span>
          )}
        </div>
      )}
      {!unit && (
        <p className="readonly">
          Reference only · No intervention on{" "}
          {family === "qk" ? "QK memory channels" : "whole attention heads"}.
        </p>
      )}
      <Notes label={label} />
      <small className="ref-caution">
        Automatic descriptions and labeler confidence. A test tells you what happens here.
      </small>
      {parent && open && (
        <button className="link related" onClick={() => open(where(parent))}>
          Inside {cardName(parent)} · channel {label.within} <ChevronRight size={14} />
        </button>
      )}
      <div className="read-header">
        <div className="switch-pair" role="group" aria-label="Lens">
          {available.map((l) => (
            <button key={l} type="button" onClick={() => mode(l)} aria-pressed={lens === l}>
              {l === "R" || l === "S" ? l + "-lens" : l}
            </button>
          ))}
        </div>
        {(lens === "R" || lens === "S") && (
          <label>
            <input type="checkbox" checked={contrast} onChange={(e) => z(e.target.checked)} /> Contrast
          </label>
        )}
      </div>
      <div className="lens-box" key={lens + (contrast ? "z" : "")}>
        <p>
          {lensHelp[lens]}{" "}
          {contrast && ["R", "S"].includes(lens) ? "Contrast ranks by within-layer z-score." : ""}
        </p>
        {!keys.length && <small>This read is unavailable for this layer.</small>}
        {keys.map((k) => {
          const col = contrast && (lens === "R" || lens === "S") ? k + "_z" : k
          return (
            <section key={k}>
              <b>{roles[k] || k.replaceAll("_", " ")}</b>
              {ranks[col]?.length ? (
                <TokenList ids={ranks[col]} reference={reference} />
              ) : (
                <small>Unavailable</small>
              )}
            </section>
          )
        })}
        {lens === "Drivers" && typeof stats.peak_tokens === "string" && (
          <section>
            <b>Frequent tokens at peak positions</b>
            <p>{stats.peak_tokens}</p>
          </section>
        )}
      </div>
      <div className="reference-actions">
        {track && unit && (
          <button className="primary" disabled={!!job} onClick={() => void studio.trackReference(a)}>
            <Pin size={16} />
            {run ? "Find this sign in my answer" : "Trace in my next answer"}
          </button>
        )}
        {track && unit && run?.steps.length && cursor?.source === "output" ? (
          <button
            type="button"
            className="subtle"
            disabled={!!job}
            onClick={() => studio.go(cursor, { focus: unit, sheet: true })}
          >
            Inspect here
          </button>
        ) : null}
        <a href={reference.url} target="_blank" rel="noopener noreferrer">
          Source <ExternalLink size={13} />
        </a>
      </div>
      <small className="ref-caution">
        Standard Logits · Qwen3.5-2B · {model.atlas?.labeler} annotations · CC BY 4.0. Top eight lens tokens
        shown where available. The ranks describe a direction.
      </small>
    </div>
  )
}

export function LibraryView() {
  const { atlasAddress, model } = useStudio()
  const [here, open] = useState<Address | undefined>(atlasAddress)
  const [query, type] = useState("")
  const [family, kind] = useState<Family | "">("")
  const [scope, field] = useState("labels")
  const [layer, setLayer] = useState("")
  const [list, publish] = useState<Label[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState("")
  const [history, stack] = useState<Address[]>([])
  const show = (a: Address) => {
    if (here && (here.family !== a.family || here.channel !== a.channel || here.layer !== a.layer))
      stack([...history, here])
    open(a)
  }
  const prev = () => {
    open(history.at(-1))
    stack(history.slice(0, -1))
  }
  useEffect(() => {
    if (!query.trim()) {
      publish([])
      setPending(false)
      return
    }
    const ctrl = new AbortController()
    setPending(true)
    setError("")
    const id = setTimeout(
      () =>
        void request<{ items: Label[] }>(
          "concepts",
          {
            session_id: uid(),
            query: query.trim(),
            layer: layer ? Number(layer) : null,
            family: family || null,
            field: scope,
          },
          ctrl.signal,
        )
          .then((d) => {
            if (!ctrl.signal.aborted) publish(d.items)
          })
          .catch((e) => {
            if (!ctrl.signal.aborted) setError(problem(e))
          })
          .finally(() => {
            if (!ctrl.signal.aborted) setPending(false)
          }),
      180,
    )
    return () => {
      ctrl.abort()
      clearTimeout(id)
    }
  }, [query, scope, family, layer])
  if (here)
    return (
      <div className="library-view">
        <button className="link back-library" onClick={prev}>
          <ArrowLeft size={15} />
          {history.length ? "Back to unit" : "Search all units"}
        </button>
        <EvidenceCard key={here.family} a={here} open={show} />
      </div>
    )
  const meta = model.atlas
  if (!meta) return <p>The installed checkpoint has no matching catalog.</p>
  const count = Object.values(meta.counts).reduce((sum, n) => sum + n.nonempty, 0)
  return (
    <section className="library-view" aria-label="Find a neuron">
      <p>
        Search {count.toLocaleString("en-US")} descriptions across both signs and all heads. Pick a unit to
        trace its activity in your answer.
      </p>
      <div className="library-query">
        <Search size={19} />
        <input
          placeholder="Try a concept, word or code term…"
          aria-label="Search concepts"
          autoFocus
          maxLength={96}
          value={query}
          onChange={(e) => type(e.target.value)}
        />
        {pending && <LoaderCircle className="spin" size={18} />}
      </div>
      <div className="library-filters">
        <select aria-label="Evidence source" value={scope} onChange={(e) => field(e.target.value)}>
          <option value="labels">Labels</option>
          <option value="r">R-lens</option>
          <option value="s">S-lens</option>
          <option value="logit">Logit lens</option>
          <option value="any">Any source</option>
        </select>
        <select
          aria-label="Catalog type"
          value={family}
          onChange={(e) => kind(e.target.value as Family | "")}
        >
          <option value="">All units</option>
          <option value="mlp">MLP</option>
          <option value="ov">OV</option>
          <option value="qk">QK</option>
          <option value="head">Heads</option>
        </select>
        <select aria-label="Catalog layer" value={layer} onChange={(e) => setLayer(e.target.value)}>
          <option value="">All layers</option>
          {Array.from({ length: 24 }, (_, i) => (
            <option key={i} value={i}>
              L{i}
            </option>
          ))}
        </select>
      </div>
      <div className="search-examples">
        {["begin", "eight", "water", "Python", "开始", "地铁"].map((q) => (
          <button key={q} onClick={() => type(q)}>
            {q}
          </button>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      {!pending && query.trim() && list.length === 0 && !error && (
        <p>No matches here. Try a shorter term or another source.</p>
      )}
      {!query.trim() && (
        <div className="library-tips">
          <BookOpen />
          <strong>One coordinate can tell two stories</strong>
          <p>
            Search for “eight” and compare the positive and negative signs. Look at the reference tokens, then
            test what the unit actually does in a new sentence.
          </p>
          <a
            href={"https://huggingface.co/datasets/" + meta.source + "/tree/" + meta.dataset_revision}
            target="_blank"
            rel="noreferrer"
          >
            Standard Logits · catalog & license <SquareArrowOutUpRight size={13} />
          </a>
        </div>
      )}
      <div className="catalog-results" aria-busy={pending}>
        {!pending &&
          list.map((item) => (
            <button key={cardName(item)} onClick={() => show(where(item))}>
              <span className={"catalog-id " + item.family}>{cardName(item)}</span>
              <span>
                <strong>{caption(item) || "No description for this sign"}</strong>
                {item.fires && item.writes && <small>May favor · {item.writes}</small>}
              </span>
              <ChevronRight size={16} />
            </button>
          ))}
      </div>
    </section>
  )
}
