import { useEffect, useId, useRef, useState } from "react"
import { ArrowRight, ChevronLeft, ChevronRight, Pause, Play, Scale, Send } from "lucide-react"
import type { Channel, InputReading, Reading, Signal } from "./reading"
import type { Prompt, Run } from "./types"
import { decisionName, Progress } from "./Guide"
import { studio, useStudio } from "./studio"
import { same, signed, num, tag, unitKey } from "./format"
import { contextualPair } from "./Why"
import { tokenName } from "./LayerMovie"

export function promptName(p: Prompt, index: number) {
  const g = p.groups.find((g) => g.start <= index && index < g.end)
  return g ? tokenName(g.text) : p.pieces[index]
}

function nearest(p: Prompt, values: number[]) {
  return p.start + values.indexOf(Math.max(...values))
}

function indexWindow(p: Prompt, center: number, n: number) {
  const left = Math.max(p.start, Math.min(p.end - n, center - Math.floor(n / 2)))
  return Array.from({ length: Math.min(n, p.end - left) }, (_, j) => left + j)
}

function Ridge({
  series,
  active,
  ids,
  start,
  focus,
}: {
  series: Signal[]
  active: Signal
  ids: number[]
  start: number
  focus: number
}) {
  const uid = useId().replaceAll(":", "")
  const n = ids.length
  const x = (j: number) => ((j + 0.5) / n) * 800
  const max = Math.max(...series.flatMap((r) => r.values ?? []), 1e-12)
  const baseline = 171
  function ridge(row: Signal, item: number) {
    const base = baseline - item * 13
    const values = ids.map((id) => row.values![id - start])
    const height = (j: number) => base - (94 * values[j]) / max
    const size = 400 / n
    const curve = values
      .map((_, j) => {
        const a = x(j),
          v = height(j)
        return (
          "C" +
          (a - size * 0.54) +
          "," +
          base +
          " " +
          (a - size * 0.52) +
          "," +
          v +
          " " +
          a +
          "," +
          v +
          " S" +
          (a + size * 0.54) +
          "," +
          base +
          " " +
          (a + size) +
          "," +
          base
        )
      })
      .join(" ")
    const path = "M0," + base + curve
    const on = item === 0
    return (
      <g key={row.step} opacity={on ? 1 : Math.max(0.16, 0.53 - item * 0.055)}>
        <path d={path + "Z"} fill={"url(#" + uid + "fill)"} />
        <path
          d={path}
          fill="none"
          stroke={"url(#" + uid + "edge)"}
          strokeWidth={on ? 2.8 : 1.4}
          vectorEffect="non-scaling-stroke"
        />
        {on &&
          ids.map((id, j) => (
            <g key={id}>
              <line
                x1={x(j)}
                x2={x(j)}
                y1={height(j)}
                y2={baseline + 7}
                stroke={focus === id ? "#eef4ff" : "#c3ddff"}
                strokeDasharray="3 5"
                opacity=".7"
              />
              <circle
                cx={x(j)}
                cy={height(j)}
                r={focus === id ? 9 : 5}
                fill="white"
                stroke={focus === id ? "#b2e9ff" : "#b1cbff"}
                strokeWidth={3}
              />
            </g>
          ))}
      </g>
    )
  }
  const order = [active, ...series.filter((s) => s.step !== active.step)]
  return (
    <svg className="ridge" aria-hidden="true" viewBox="0 0 800 185" preserveAspectRatio="none">
      <defs>
        <linearGradient id={uid + "edge"} x1="0" y1="0" x2="1" y2=".12">
          <stop stopColor="#44eadc" />
          <stop offset=".42" stopColor="#82ccff" />
          <stop offset=".65" stopColor="#ad9fff" />
          <stop offset="1" stopColor="#ffa9f7" />
        </linearGradient>
        <linearGradient id={uid + "fill"} x1="0" y1="0" x2="0.18" y2="1">
          <stop stopColor="#3bcaf6" stopOpacity=".81" />
          <stop offset=".58" stopColor="#5354f1" stopOpacity=".72" />
          <stop offset="1" stopColor="#ac5df4" stopOpacity=".05" />
        </linearGradient>
      </defs>
      {[0, 1, 2, 3].map((i) => (
        <path
          d={"M0," + (baseline - i * 46) + "h800"}
          key={i}
          stroke="#adcbff"
          opacity=".16"
          strokeDasharray="3 6"
        />
      ))}
      {order.map(ridge).reverse()}
    </svg>
  )
}

export function Sensitivity({ r, run, input }: { r: Reading; run: Run; input: InputReading }) {
  const { job, observing } = useStudio()
  const { prompt: p } = run
  const series = r.signals.filter((s) => s.values?.length)
  const first = series.findIndex((s) => s.step === r.step)
  const [i, select] = useState(Math.max(0, first))
  const [playing, play] = useState(false)
  const [center, centerOn] = useState(input.index)
  const viewport = useRef<HTMLDivElement>(null)
  const [limit, setLimit] = useState(7)
  useEffect(() => {
    if (!viewport.current) return
    const observer = new ResizeObserver(([entry]) =>
      setLimit(Math.max(3, Math.min(10, Math.floor(entry.contentRect.width / 82)))),
    )
    observer.observe(viewport.current)
    return () => observer.disconnect()
  }, [series.length])
  useEffect(() => {
    if (!playing) return
    const timer = setTimeout(() => {
      const next = (i + 1) % series.length
      select(next)
      centerOn(nearest(p, series[next].values!))
      if (next === (first < 0 ? 0 : first)) play(false)
    }, 1250)
    return () => clearTimeout(timer)
  }, [playing, i, first, series.length, p])
  if (!series.length)
    return <p className="quiet">{r.signals[0]?.unavailable} Input activations are still available below.</p>
  const positions = indexWindow(p, center, limit)
  const signal = series[i] ?? series[0]
  const ids = signal.values!
  const strongest = nearest(p, ids)
  const peak = promptName(p, strongest)
  const answer = decisionName(run, signal.step)
  const rival = run.steps[signal.step].top.find((t) => t.id === signal.b)!
  const token = run.steps[signal.step].top.find((t) => t.id === signal.a)!
  const [base, next] = contextualPair(run, signal.step, token, rival)
  const focus = observing ?? input.index
  const width = p.end - p.start
  const left = positions[0]
  return (
    <div className="signal-card">
      <div className="ridge-stage">
        <div className="signal-top">
          <span>Input sensitivity</span>
          <span>Reply step {signal.step}</span>
        </div>
        <div className="signal-lead">
          “<b>{peak}</b>” shows the highest sensitivity{" "}
          <span>
            for “{base}” vs “{next}”.
          </span>
        </div>
        <div className="ridge-body" ref={viewport}>
          <Ridge series={series} active={signal} ids={positions} start={p.start} focus={focus} />
          <div className="ridge-tags">
            {positions.map((id) => (
              <button
                key={id}
                disabled={!!job || observing != null}
                aria-pressed={focus === id}
                title={"Input " + id + " · ID " + p.ids[id] + " · " + p.pieces[id]}
                onClick={() => {
                  play(false)
                  void studio.chooseInput(id)
                }}
              >
                <b>{promptName(p, id)}</b>
                <span>{num(ids[id - p.start], 1)}</span>
              </button>
            ))}
          </div>
        </div>
        {width > limit && (
          <div className="ridge-nav">
            <button
              aria-label="Earlier input tokens"
              disabled={left === p.start}
              onClick={() => {
                play(false)
                centerOn(left - Math.ceil(limit / 2))
              }}
            >
              <ChevronLeft size={16} />
            </button>
            <span>
              {left - p.start + 1}–{positions[positions.length - 1] - p.start + 1} of {width}
            </span>
            <button
              aria-label="Later input tokens"
              disabled={positions.at(-1) === p.end - 1}
              onClick={() => {
                play(false)
                centerOn(left + limit + Math.floor(limit / 2))
              }}
            >
              <ChevronRight size={16} />
            </button>
          </div>
        )}
        <div className="reply-tour">
          {series.length > 1 && (
            <button
              className="tour-play"
              onClick={() => play(!playing)}
              aria-label={playing ? "Pause input replay" : "Play input replay"}
            >
              {playing ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
            </button>
          )}
          <div aria-label="Sampled reply positions" role="group">
            {series.map((s, j) => (
              <button
                key={s.step}
                aria-pressed={i === j}
                title={"Step " + s.step}
                onClick={() => {
                  play(false)
                  select(j)
                  centerOn(nearest(p, s.values!))
                }}
              >
                {decisionName(run, s.step)}
              </button>
            ))}
          </div>
        </div>
        {signal.step !== r.step && (
          <button className="analyze-frame" disabled={!!job} onClick={() => void studio.why(signal.step)}>
            Explain “{answer}” at step {signal.step} <ArrowRight size={14} />
          </button>
        )}
      </div>
      <p className="quiet">
        Each peak shows how sensitive this choice is to a small change at one input position. Tap an input to
        look inside it.{" "}
        {series.length > 1 && <>Play follows {series.length} measured decisions in the reply.</>}
      </p>
      <details className="method-note">
        <summary>What the signal measures</summary>
        <p>
          At step {signal.step} the score is the length of the gradient of the logit gap between token IDs{" "}
          {signal.a} and {signal.b}, with respect to each input embedding. The bright curve marks this step.
          Faint curves show the other measured steps on the same scale. The curves connect discrete
          measurements for display.
        </p>
        <p>
          Only visible input positions compete for the highest peak. Template tokens have a combined norm of{" "}
          {num(signal.frame ?? 0, 2)}. Earlier reply tokens have a norm of {num(signal.history ?? 0, 2)}.
          These local sensitivities have no direction and cannot establish attention or cause. Replay error{" "}
          {num(signal.error ?? 0)}.
        </p>
        {first < 0 && (
          <p>The selected decision exceeded the gradient limit. Showing the other available positions.</p>
        )}
      </details>
    </div>
  )
}

const commonExamples = ["I love jazz", "I hate you", "I miss you", "我爱你"]
function InputProfile({ input, selected }: { input: InputReading; selected: number }) {
  const [layer, pick] = useState(selected)
  const rows = input.layers
  const v = rows[layer]
  const scale = (kind: "mlp" | "ov") => Math.max(1e-12, ...rows.map((r) => r[kind]))
  const mlp = scale("mlp"),
    ov = scale("ov")
  return (
    <details className="method-note layer-profile">
      <summary>Follow this input through all {rows.length} layers</summary>
      <p>
        The two rows show typical activation size before the projections at this input position. Each row uses
        its own scale. Drag to read a layer.
      </p>
      <div className="profile-values">
        <strong>Layer {layer}</strong>
        <span>MLP {num(v.mlp)}</span>
        <span>
          {layer % 4 === 3 ? "Full" : "Linear"} OV {num(v.ov)}
        </span>
      </div>
      <div className="profile-map">
        <div aria-hidden="true" className="profile-columns">
          {rows.map((r, i) => (
            <span key={i} className={layer === i ? "selected" : ""}>
              <i style={{ height: (50 * r.mlp) / mlp + "%" }} />
              <i style={{ height: (50 * r.ov) / ov + "%" }} />
            </span>
          ))}
        </div>
        <input
          type="range"
          min={0}
          max={rows.length - 1}
          value={layer}
          onChange={(e) => pick(Number(e.target.value))}
          aria-label="Inspect layer at input position"
          aria-valuetext={"Layer " + layer + ", MLP " + num(v.mlp) + ", OV " + num(v.ov)}
        />
      </div>
      <p>
        Size is the root mean square across channels. The top row measures MLP neurons. The bottom row
        measures attention outputs. A tall bar alone cannot tell us which word will win.
      </p>
    </details>
  )
}

function SignedTrace({
  p,
  values,
  limit,
  focus,
}: {
  p: Prompt
  values: number[]
  limit: number
  focus: number
}) {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const b = box.current
    const el = b?.querySelector<HTMLElement>(".highlight")
    if (b && el) b.scrollLeft = el.offsetLeft - b.clientWidth / 2 + el.clientWidth / 2
  }, [focus, p])
  return (
    <div className="signed-trace" tabIndex={0} ref={box}>
      {values.map((v, i) => {
        const name = promptName(p, p.start + i)
        return (
          <div
            key={i}
            className={focus === p.start + i ? "highlight" : ""}
            title={name + " · input " + (p.start + i) + " · " + signed(v, 5)}
          >
            <b>{name}</b>
            <div className="trace-stick">
              <span className={v < 0 ? "neg" : ""} style={{ height: (Math.abs(v) / limit) * 50 + "%" }} />
            </div>
            <small>{signed(v, 2)}</small>
          </div>
        )
      })}
    </div>
  )
}
export function ContextTest({ p, item, index }: { p: Prompt; item: Channel; index: number }) {
  const [msg, setMsg] = useState("")
  const { other, job, observing } = useStudio()
  const comp = same(other?.unit, item.unit) ? other : undefined
  const paired = comp?.prompt && comp.curve
  const max = Math.max(...item.values.map(Math.abs), ...(paired?.values.map(Math.abs) ?? []), 1e-12)
  const cases = commonExamples.filter((x) => x !== p.text)
  const neighbors = /\b(love|hate|heart|adore)\b|爱|喜欢/i.test(p.text)
  const inactive = !!job || observing != null
  const matching =
    paired &&
    comp?.prompt?.ids[index] === p.ids[index] &&
    comp.prompt.start <= index &&
    index < comp.prompt.end &&
    p.ids.slice(0, index + 1).every((id, i) => id === comp.prompt?.ids[i])
  return (
    <div className="context-test">
      <div className="input-curves">
        <section>
          <div className="mini-label">Your prompt</div>
          <SignedTrace p={p} values={item.values} limit={max} focus={index} />
        </section>
        {paired && comp?.prompt && (
          <section>
            <div className="mini-label">New example</div>
            <SignedTrace p={comp.prompt} values={paired.values} limit={max} focus={paired.peak} />
          </section>
        )}
      </div>
      {paired && comp?.prompt && (
        <div className="context-result">
          {matching && (
            <p>
              The token IDs through “{promptName(p, index)}” are identical. Later words are still hidden at
              that point, so a matching response there is expected.
            </p>
          )}
          <div className="mini-label">
            Separate reply · {comp.ids.length} tokens {comp.end === "limit" ? "· preview" : ""}
          </div>
          <p dir="auto">{comp.answer || "…"}</p>
        </div>
      )}
      <form
        className="guide-field"
        onSubmit={(e) => {
          e.preventDefault()
          void studio.compareInput(msg, item.unit)
        }}
      >
        <label htmlFor="compare-message">Try another sentence on the same channel</label>
        <div>
          <input
            id="compare-message"
            type="text"
            dir="auto"
            maxLength={8192}
            placeholder="Type a different example"
            value={msg}
            onChange={(e) => setMsg(e.target.value)}
          />
          <button className="stage-action" disabled={inactive || !msg.trim()}>
            <Send size={15} />
            Compare
          </button>
        </div>
      </form>
      {neighbors && (
        <div className="chip-list">
          {cases.map((v) => (
            <button
              disabled={inactive}
              key={v}
              onClick={() => {
                setMsg(v)
                void studio.compareInput(v, item.unit)
              }}
            >
              {v}
            </button>
          ))}
        </div>
      )}
      {comp?.status === "busy" && <Progress>Testing the same coordinate…</Progress>}
      {comp?.status === "stopped" && (
        <p className="quiet">Comparison stopped. Any visible reply is partial.</p>
      )}
      {comp?.error && <p role="alert">{comp.error}</p>}
    </div>
  )
}

export function Inputs({ r, run }: { r: Reading; run: Run }) {
  const { inspectInput, observing, job, channel = 0 } = useStudio()
  const input = inspectInput ?? r.input!
  const item = input.units[channel] ?? input.units[0]
  const p = run.prompt
  return (
    <>
      <Sensitivity run={run} r={r} input={input} />
      <div className="bridge">
        <div>
          <h3>Does it recognize a pattern?</h3>
          <p>
            A single example can mislead. Test a set of contrasts and see which channels hold up on new
            sentences.
          </p>
        </div>
        <button
          className="stage-action"
          disabled={!!job || observing != null}
          onClick={() => {
            studio.patch({ chapter: "pattern" })
            document.querySelector(".story-tabs")?.scrollIntoView({ block: "start" })
          }}
        >
          <Scale size={16} /> Compare examples
        </button>
      </div>
      <section className="channel-detail">
        <div className="mini-label">Inside the input · Position {input.index}</div>
        <h3>Reading “{promptName(p, input.index)}”</h3>
        {observing != null ? (
          <p role="status">Measuring “{promptName(p, observing)}”…</p>
        ) : (
          <>
            <p>
              These channels made large contributions to the hidden state here. Choose one to compare its
              activity across words.
            </p>
            <div className="chip-list" role="group" aria-label="Input channels">
              {input.units.map((u, i) => (
                <button
                  key={unitKey(u.unit)}
                  disabled={!!job}
                  aria-pressed={i === channel}
                  onClick={() => studio.patch({ channel: i, other: undefined })}
                >
                  {tag(u.unit)}
                </button>
              ))}
            </div>
            <div className="feature-caption">
              <span>Catalog hypothesis</span>
              <b>
                {item.label?.fires ||
                  item.label?.attends ||
                  item.label?.writes ||
                  "No matching description for this activation sign."}
              </b>
              {item.label && (
                <small>Neuron Lens · Qwen3.5-2B · {item.label.pole > 0 ? "positive" : "negative"} sign</small>
              )}
            </div>
            <InputProfile
              key={"layers-" + unitKey(item.unit) + "-" + input.index}
              input={input}
              selected={item.unit.layer}
            />
            <ContextTest key={unitKey(item.unit) + "-" + input.index} p={p} item={item} index={input.index} />
            <details className="method-note">
              <summary>How these four channels were chosen</summary>
              <p>
                At input ID {p.ids[input.index]} the activation is {signed(item.activation)}. Its absolute
                value times the projection column norm is {num(item.size)}. We select the top two MLP neurons
                and two attention output channels by that size before looking up descriptions. The catalog
                describes other contexts. This ranking cannot show what caused a later word.
              </p>
              <p>
                All bars use the same signed scale. A second forward pass checked the peak and the selected
                position. Largest difference {num(Math.max(...item.checks.map((c) => c.error)))}.
              </p>
            </details>
          </>
        )}
      </section>
    </>
  )
}
