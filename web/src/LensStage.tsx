import { useId, useEffect, useState, useRef } from "react"
import type { CSSProperties, ReactNode } from "react"
import {
  ChevronDown,
  CircleAlert,
  Layers3,
  LoaderCircle,
  Pause,
  Play,
  RotateCcw,
  Split,
  Waves,
  Download,
} from "lucide-react"
import { studio, useStudio } from "./studio"
import { caption, type Readout } from "./research"
import type { Edit, Unit } from "./types"
import { tokenName, pieceName, probability } from "./lensFormat"
import { tag, unitKey, signed } from "./format"
import {
  lensColors,
  lensNames,
  type TrackMap,
  type LensResult,
  type Mover,
  type DirectionRead,
  type Steer,
  type TokenHint,
} from "./workspace"

type CSS = CSSProperties & { "--lens"?: string }
const tone = (key: string): CSS => ({ "--lens": lensColors[key] })
const nf = new Intl.NumberFormat("en-US")
const name = (value: string, id: number) => tokenName(value) + (value.includes("�") ? " #" + id : "")

function TopWords({ tokens }: { tokens: TokenHint[] }) {
  return (
    <span className="lens-words">
      {tokens.map((t) => (
        <span key={t.id} title={"Token ID " + t.id + " · " + JSON.stringify(t.text)} dir="auto">
          {pieceName(t.text, t.id)}
        </span>
      ))}
    </span>
  )
}

function DirectionStrip({ read }: { read: DirectionRead }) {
  const { unit, label, value, reads } = read
  return (
    <details className="write-card" open>
      <summary>
        <span>
          <Layers3 size={14} /> {tag(unit)}
        </span>
        <span>
          Signed unit <ChevronDown size={14} />
        </span>
      </summary>
      <p>
        {value === 0 ? (
          "This unit has zero activation at the selected position."
        ) : (
          <>
            Active at <b>{signed(value)}</b>.{" "}
            {caption(label) && (
              <>
                Catalog hint <b>{caption(label)}</b>.
              </>
            )}{" "}
            Each row reads the same {value < 0 ? "negative" : "positive"} direction.
          </>
        )}
      </p>
      {Object.entries(reads).map(([method, line]) => (
        <div className="write-read" key={method} style={tone(method)}>
          <b>
            {lensNames[method]}
            {line.source === "catalog" ? "*" : ""}
          </b>
          <TopWords tokens={line.tokens} />
        </div>
      ))}
      {!!Object.keys(reads).length && (
        <p className="lens-fine">
          The write is a projection column. * Catalog rows use reference tokens and filtering. S describes
          input alignment. Drivers are token insertion tests.{" "}
          {unit.kind !== "mlp" &&
            "Attention writes precede the MLP. The block-output J and J++ maps do not apply here."}
        </p>
      )}
    </details>
  )
}

function Movers({ title, rows, max }: { title: string; rows: Mover[]; max: number }) {
  return (
    <div className="movers-list">
      <b>{title}</b>
      {rows.length === 0 && <span>No shift</span>}
      {rows.slice(0, 4).map((v) => (
        <div key={v.id} title={"ID " + v.id + " · Δ log p " + signed(v.dlog, 5)}>
          <i style={{ width: (Math.abs(v.delta) * 100) / max + "%" }} />
          <strong dir="auto">{pieceName(v.text, v.id)}</strong>
          <em>{signed(100 * v.delta, 2)}</em>
        </div>
      ))}
    </div>
  )
}
export function SteerRead({ data }: { data: Pick<Steer, "applied" | "tv" | "kl" | "gains" | "losses"> }) {
  const max = Math.max(...data.gains.concat(data.losses).map((t) => Math.abs(t.delta)), 1e-10)
  return (
    <div className="steer-read">
      <div className="steer-head">
        <b>
          <Waves size={16} /> Steer lens
        </b>
        <span>Measured · one step</span>
      </div>
      <p>{data.applied.map((a) => tag(a.unit) + " × " + +a.gain.toFixed(3)).join("  /  ")}</p>
      <div className="move-pair">
        <Movers title="Gained" rows={data.gains} max={max} />
        <Movers title="Lost" rows={data.losses} max={max} />
      </div>
      <div className="steer-stats">
        <span>Percentage points</span>
        <span title="Total variation over the vocabulary">TV {probability(data.tv)}</span>
        <span title="KL(original ∥ edited) in nats">KL {+data.kl.toPrecision(4)}</span>
      </div>
    </div>
  )
}

export function largestSplit(tracks: TrackMap) {
  let best = -1,
    spread = -1
  const methods = Object.values(tracks)
  if (methods.length < 2) return null
  for (let i = 0; i < 23; i++) {
    const ranks = methods.map((x) => x.rows[i].a_rank)
    const delta = Math.log(Math.max(...ranks) / Math.min(...ranks))
    if (delta > spread) {
      best = i
      spread = delta
    }
  }
  return spread > 0 ? best : null
}

export function LensPlayback({
  tracks,
  a,
  b,
  top,
  subtitle,
  alternate,
  baseline,
  baselineLabel = "Dashes trace the original.",
  startGraph = "rank",
}: {
  tracks: TrackMap
  a: TokenHint
  b: TokenHint
  top?: ReactNode
  subtitle?: string
  alternate?: ReactNode
  baseline?: TrackMap
  baselineLabel?: string
  startGraph?: "rank" | "gap"
}) {
  const uid = useId().replaceAll(":", "")
  const entries = Object.entries(tracks)
  const [lens, setLens] = useState(tracks.jpp ? "jpp" : tracks.r ? "r" : "logit")
  const [graph, setGraph] = useState<"rank" | "gap">(startGraph)
  const [motion, animate] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches)
  const [i, focus] = useState(() => (motion ? 0 : 23))
  const [press, setPress] = useState(false)
  const active = i < 23 && motion
  const jump = (j: number) => {
    animate(false)
    focus(j)
  }
  useEffect(() => {
    if (!active) return
    const handle = setTimeout(
      () => focus((current) => Math.min(23, current + 1)),
      i === 0 ? 430 : i > 17 ? 270 : 138,
    )
    return () => clearTimeout(handle)
  }, [i, active])
  const play = () => {
    if (active) animate(false)
    else {
      if (i === 23) focus(0)
      animate(true)
    }
  }
  const key = tracks[lens] ? lens : "logit"
  const now = tracks[key].rows[i],
    points = tracks[key].rows
  const split = largestSplit(tracks)
  const x = (j: number) => 5 + (j * 610) / 23
  const all = [...Object.values(tracks), ...Object.values(baseline ?? {})].flatMap((v) => v.rows)
  const range = Math.max(...all.map((t) => Math.abs(t.gap)), 0.01)
  const y = (p: typeof now) =>
    graph === "rank" ? 10 + (137 * Math.log10(p.a_rank)) / Math.log10(248320) : 78 - (68 * p.gap) / range
  const path = (line: typeof points) => line.map((p, j) => (j ? "L" : "M") + x(j) + " " + y(p)).join(" ")
  const layers = [5, 11, 17, 20, 23]
  const header = name(a.text, a.id)
  const final = points[23]
  return (
    <div className="readout-live" style={tone(key)}>
      {top}
      <div className="live-controls">
        <div className="movie-head">
          <div>
            <span className="section-label">
              {lensNames[key]} · L{i} · {i === 23 ? "Model output" : "Estimate"}
            </span>
            <div className="movie-word" title={"Token ID " + now.winner}>
              <b dir="auto">{name(now.leader, now.winner)}</b>
              <small title="Full vocabulary softmax of the selected projection">{probability(now.p)}</small>
            </div>
          </div>
          <button
            className="movie-play"
            onClick={play}
            aria-label={active ? "Pause layers" : i === 23 ? "Replay layers" : "Play layers"}
          >
            {active ? <Pause /> : i === 23 ? <RotateCcw /> : <Play />}
          </button>
        </div>
        <div className="mode-row">
          <div className="prism-switch" role="group" aria-label="Plot measure">
            <button aria-pressed={graph === "rank"} onClick={() => setGraph("rank")}>
              Rank
            </button>
            <button aria-pressed={graph === "gap"} onClick={() => setGraph("gap")}>
              Lead
            </button>
          </div>
          {split != null && (
            <button
              className="split-button"
              title="Largest ratio between best and worst ranks across lenses"
              onClick={() => jump(split)}
            >
              <Split size={13} /> Biggest split · L{split}
            </button>
          )}
        </div>
      </div>
      {alternate}
      <div className="race-legend">
        <span title={"ID " + a.id}>
          <i /> {header} <b>#{nf.format(now.a_rank)}</b>
        </span>
        <span title={"ID " + b.id}>
          <i /> {name(b.text, b.id)} <b>#{nf.format(now.b_rank)}</b>
        </span>
        <strong>{signed(now.gap, 2)} logits</strong>
      </div>
      <div className={"prism-field" + (graph === "gap" ? " is-gap" : "")}>
        <div className="graph-ticks">
          {graph === "rank" ? (
            <>
              <span>#1</span>
              <span>100</span>
              <span>10k</span>
            </>
          ) : (
            <>
              <span>+</span>
              <span>0</span>
              <span>−</span>
            </>
          )}
        </div>
        <div className={"lens-lines" + (press ? " scrubbing" : "")}>
          <svg viewBox="0 0 620 157" preserveAspectRatio="none" aria-hidden="true">
            <defs>
              <clipPath id={uid + "Reveal"}>
                <rect x={0} y={0} width={x(i) + 1} height={157} />
              </clipPath>
            </defs>
            {Array.from({ length: 24 }, (_, j) => (
              <line
                key={j}
                x1={x(j)}
                x2={x(j)}
                y1="2"
                y2="153"
                stroke={j === i ? "#91a6c8" : "#e5edf7"}
                strokeDasharray={j === i ? "" : "2 5"}
              />
            ))}
            {(graph === "rank"
              ? [10, 10 + (137 * 2) / Math.log10(248320), 10 + (137 * 4) / Math.log10(248320)]
              : [10, 78, 146]
            ).map((v) => (
              <line key={v} x1="0" x2="620" y1={v} y2={v} stroke="#b7c7dc" strokeDasharray="3 5" />
            ))}
            {baseline?.[key] && (
              <path
                className="faint-baseline"
                d={path(baseline[key].rows)}
                fill="none"
                stroke="#586579"
                strokeWidth="1.5"
                strokeDasharray="4 5"
                vectorEffect="non-scaling-stroke"
              />
            )}
            {[...entries]
              .sort(([a], [b]) => Number(a === key) - Number(b === key))
              .map(([method, { rows }]) => (
                <g
                  key={method}
                  fill="none"
                  stroke={lensColors[method]}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                >
                  <path d={path(rows)} strokeWidth="1.4" opacity=".15" vectorEffect="non-scaling-stroke" />
                  <path
                    d={path(rows)}
                    clipPath={"url(#" + uid + "Reveal)"}
                    strokeWidth={method === key ? 3 : 1.7}
                    opacity={method === key ? 1 : 0.66}
                    vectorEffect="non-scaling-stroke"
                  />
                </g>
              ))}
          </svg>
          {entries.map(([k, values]) => (
            <i
              key={k}
              className={"lens-dot" + (k === key ? " primary-dot" : "")}
              style={{
                left: x(i) / 6.2 + "%",
                top: y(values.rows[i]) / 1.57 + "%",
                background: lensColors[k],
              }}
            />
          ))}
          <input
            type="range"
            min="0"
            max="23"
            value={i}
            aria-label="Inspect decoder layer"
            aria-valuetext={"Layer " + i + " " + lensNames[key] + " rank " + now.a_rank}
            onPointerDown={() => {
              animate(false)
              setPress(true)
            }}
            onPointerUp={() => setPress(false)}
            onPointerCancel={() => setPress(false)}
            onLostPointerCapture={() => setPress(false)}
            onChange={(e) => jump(e.target.valueAsNumber)}
          />
          <div className="plot-labels">
            {[0, 4, 8, 12, 16, 20, 23].map((j) => (
              <span key={j} style={{ left: x(j) / 6.2 + "%" }}>
                {j}
              </span>
            ))}
          </div>
        </div>
      </div>
      <p className="plot-message">
        {graph === "rank" ? (
          <>
            Higher means a better rank for <b>“{header}”</b>. The scale is logarithmic.
          </>
        ) : (
          <>
            Above zero, <b>“{header}”</b> leads <b>“{name(b.text, b.id)}”</b>.
          </>
        )}{" "}
        {baseline && baselineLabel}
      </p>
      {entries.length > 1 && (
        <div
          role="group"
          className="rank-gates"
          aria-label={"First layer that ranks " + header + " in the top ten"}
        >
          <b>First top 10 · “{header}”</b>
          <div>
            {entries.map(([k, { rows }]) => {
              const first = rows.findIndex((p) => p.a_rank <= 10)
              return (
                <button
                  key={k}
                  type="button"
                  style={tone(k)}
                  disabled={first < 0}
                  title={
                    first < 0
                      ? "Never in the top 10"
                      : lensNames[k] + " first ranks this token in the top ten at L" + first
                  }
                  aria-pressed={k === key && i === first}
                  onClick={() => {
                    setLens(k)
                    jump(first)
                  }}
                >
                  {lensNames[k]} <strong>{first < 0 ? "—" : "L" + first}</strong>
                </button>
              )
            })}
          </div>
        </div>
      )}
      <div className="prism-table" role="group" aria-label={"Readouts at layer " + i}>
        <div className="prism-key">
          <span>Lens</span>
          <span>Leader at L{i}</span>
          <span>{header}</span>
          <span>{name(b.text, b.id)}</span>
        </div>
        {entries.map(([k, { rows }]) => {
          const p = rows[i]
          return (
            <button
              key={k}
              className="prism-row"
              style={tone(k)}
              onClick={() => {
                setLens(k)
                animate(false)
              }}
              aria-pressed={key === k}
              data-method={k}
            >
              <span>
                <i />
                {lensNames[k]}
              </span>
              <strong dir="auto" title={"ID " + p.winner}>
                {name(p.leader, p.winner)}
              </strong>
              <span className={p.a_rank === 1 ? "top-rank" : ""}>#{nf.format(p.a_rank)}</span>
              <span className={p.b_rank === 1 ? "top-rank" : ""}>#{nf.format(p.b_rank)}</span>
            </button>
          )
        })}
      </div>
      <div className="peek-top">
        <b>
          {lensNames[key]} · L{i}
        </b>
        <TopWords tokens={now.top} />
      </div>
      <div className="phase-beats" role="group" aria-label="Readout snapshots">
        {layers.map((j) => (
          <button
            key={j}
            type="button"
            aria-pressed={i === j}
            onClick={() => jump(j)}
            title={name(points[j].leader, points[j].winner)}
          >
            <span>L{j}</span>
            <b>{name(points[j].leader, points[j].winner)}</b>
          </button>
        ))}
      </div>
      <p className="lens-fine">
        {subtitle}{" "}
        {final.winner !== a.id ? "The final leader is “" + name(final.leader, final.winner) + "”." : ""}{" "}
        Earlier labels are projections. Only the final layer gives the model’s distribution.
      </p>
    </div>
  )
}
function Methods({ data }: { data: LensResult }) {
  const { exporting } = useStudio()
  const [ready, ack] = useState(false)
  return (
    <details className="lens-methods">
      <summary>How to read these lenses · export</summary>
      <p>
        Each lens reads the same residual after each decoder block, at position {data.position}. Logit applies
        the model’s final normalization and vocabulary head directly. The other lenses first apply a fitted
        map.
      </p>
      <p>
        J uses an average Jacobian. R changes the backward rules. J++ combines filtered groups of Jacobians.
        The maps estimate different quantities. Agreement near the end partly follows from the identity maps
        at their target layers.
      </p>
      <p>
        The rank curves compare fixed token IDs {data.a.id} and {data.b.id}. Early probabilities are
        uncalibrated. “Biggest split” finds the largest ratio of ranks for the first token. A large ratio can
        occur for two low-ranking guesses.
      </p>
      {Object.entries(data.sources).map(([k, v]) => (
        <p key={k}>
          <b>{v.name}</b> · {v.prompts.toLocaleString("en-US")} examples · maps to L{v.target} · {v.source} ·{" "}
          {v.revision.slice(0, 8)}
        </p>
      ))}
      {data.sources.r && data.position < 16 && (
        <p>The R-lens fit excluded the first 16 positions. This reading extrapolates to a shorter prefix.</p>
      )}
      {data.steer && (
        <p>
          Steer compares the complete original and edited next-token distributions at this one prefix. TV
          measures probability mass moved. KL is the divergence from the original to the edited distribution
          in nats. Earlier layers remain unchanged before the first edit at L{data.steer.start}.
        </p>
      )}
      <p>
        Largest clean replay error {data.replay_error.toExponential(2)}. Largest final readout error{" "}
        {Math.max(...Object.values(data.tracks).map((r) => r.end_error)).toExponential(2)} logits.
      </p>
      {ready ? (
        <div className="lens-consent">
          <span>Includes your prompt, answer, token IDs and lens results.</span>
          <button className="subtle" onClick={() => ack(false)}>
            Cancel
          </button>
          <button
            className="primary"
            disabled={exporting}
            onClick={() => void studio.download(false, false, data)}
          >
            Download with prompt
          </button>
        </div>
      ) : (
        <button className="soft-action" onClick={() => ack(true)}>
          <Download size={14} /> Export lens results
        </button>
      )}
    </details>
  )
}

export function LensStage({
  view,
  step,
  edit,
  unit,
  children,
}: {
  view?: Readout
  step: number
  edit?: Edit
  unit?: Unit
  children?: ReactNode
}) {
  const { run, model, job, rival: manual } = useStudio()
  const [target, setTarget] = useState(true)
  const [changed, showChanged] = useState(false)
  const [retry, bump] = useState(0)
  const [error, fail] = useState("")
  const [received, store] = useState<{ id: string; data: LensResult }>()
  const row = run?.steps[step]
  const normal = manual !== row?.token_id ? manual : undefined
  const rival =
    (target ? view?.target?.b.id : undefined) ??
    view?.b.id ??
    normal ??
    row?.top.find((t) => t.id !== row.token_id)?.id
  const ref = unit ?? edit?.applied[0]?.unit
  const id = [run?.run_id, step, rival, ref && unitKey(ref), edit?.edit_id].join("/")
  const data = received?.id === id ? received.data : undefined
  const enabled = !!model.lenses
  const waiting = !!job
  const refData = useRef({ step, rival, ref, edit })
  refData.current = { step, rival, ref, edit }
  useEffect(() => {
    if (!enabled || waiting || data) return
    const args = refData.current
    if (args.rival === undefined) return
    const abort = new AbortController()
    fail("")
    studio
      .readLenses(args.step, args.rival, args.ref, args.edit, abort.signal)
      .then((r) => {
        if (!abort.signal.aborted) store({ id, data: r })
      })
      .catch((e) => {
        if (!abort.signal.aborted) fail(e instanceof Error ? e.message : "Readout unavailable.")
      })
    return () => abort.abort()
  }, [id, retry, waiting, enabled, !!data])
  if (!enabled) return <>{children}</>
  if (!data)
    return (
      <div className="layer-movie lens-busy" role="status">
        {error ? (
          <>
            <CircleAlert size={18} />
            {error}
            <button className="link" onClick={() => bump(retry + 1)}>
              Retry
            </button>
          </>
        ) : (
          <>
            <LoaderCircle className="spin" size={17} />
            {waiting
              ? "Waiting for the current measurement…"
              : "Reading the same prefix through " +
                (1 + Object.keys(model.lenses ?? {}).length) +
                " lenses…"}
          </>
        )}
      </div>
    )
  const edited = changed && data.steer
  return (
    <section className="layer-movie lens-stage" aria-label="Layer by layer">
      <LensPlayback
        key={id}
        tracks={edited ? edited.tracks : data.tracks}
        a={data.a}
        b={data.b}
        baseline={edited ? data.tracks : undefined}
        top={
          <div className="lens-tools">
            <span className="lens-count">
              {Object.keys(data.tracks).length} {Object.keys(data.tracks).length === 1 ? "lens" : "lenses"} ·
              Step {data.step}
            </span>
            {data.steer && (
              <div className="prism-switch" role="group" aria-label="Layer replay source">
                <button aria-pressed={!changed} onClick={() => showChanged(false)}>
                  Original
                </button>
                <button aria-pressed={changed} onClick={() => showChanged(true)}>
                  Edited
                </button>
              </div>
            )}
          </div>
        }
        alternate={
          view?.target && (
            <div role="group" aria-label="Compare the original winner with" className="race-switch">
              <button aria-pressed={target} onClick={() => setTarget(true)}>
                Track “{tokenName(view.target.b.text)}”
              </button>
              <button aria-pressed={!target} onClick={() => setTarget(false)}>
                Original rival
              </button>
            </div>
          )
        }
        subtitle={edited ? "The edited display uses a fresh replay." : "Tap a lens to follow its estimates."}
      />
      {data.steer && <SteerRead data={data.steer} />}
      {data.direction && <DirectionStrip read={data.direction} />}
      <Methods data={data} />
    </section>
  )
}

export function LensDialog() {
  const { run, cursor, picks, focusIndex, edit, previousEdit, branch, testing, job } = useStudio()
  if (!run || cursor?.source !== "output" || !picks[focusIndex]) return <p>Select a generated token first.</p>
  return (
    <div className="lens-dialog-body">
      <LensStage step={cursor.index} unit={picks[focusIndex]} edit={edit} />
      {!branch && !run.sampling && !edit && (
        <p className="lens-hint">
          {previousEdit ? (
            "You have untested changes. Close this view and test them to compare the two distributions."
          ) : (
            <>
              Make a test to unlock the Steer lens.{" "}
              <button className="link" disabled={testing || !!job} onClick={() => void studio.test(0)}>
                {picks.length === 1 ? "Test a mute" : "Mute the group"}
              </button>
            </>
          )}
        </p>
      )}
    </div>
  )
}
