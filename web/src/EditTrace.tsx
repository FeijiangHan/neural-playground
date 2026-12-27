import { useEffect, useId, useState } from "react"
import { Pause, Play, RotateCcw } from "lucide-react"
import type { PairedDepth } from "./research"
import type { Investigation } from "./research"
import type { Edit } from "./types"
import { RestoreTest } from "./RestoreTest"
import { signed, num } from "./format"
import { tokenName } from "./LayerMovie"

// The paths always compare the same two IDs at the same decision position.
// No interpolation is used for the numeric readout or for the depth cursor.
export function EditTrace({
  data: d,
  report,
  source,
  inspect,
}: {
  data: PairedDepth
  report: Investigation
  source: Edit
  inspect: (edit: Edit) => void
}) {
  const last = d.points.length - 1
  const start = Math.max(0, d.layers[0] - 3)
  const [full, setFull] = useState(false)
  const [motion, setMotion] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches)
  const [i, select] = useState(motion ? start : last)
  const uid = useId().replaceAll(":", "")
  const first = full ? 0 : start
  const playing = motion && i < last
  useEffect(() => {
    if (!playing) return
    const timer = setTimeout(
      () => select((k) => Math.min(last, k + 1)),
      d.layers.includes(i) ? 720 : i < d.layers[0] - 1 ? 150 : 355,
    )
    return () => clearTimeout(timer)
  }, [playing, i, d, last])
  const pause = (k: number) => {
    select(k)
    setMotion(false)
  }
  const play = () => {
    if (playing) setMotion(false)
    else {
      if (i === last) select(first)
      setMotion(true)
    }
  }
  const current = d.points[i],
    end = d.points[last],
    shown = d.points.slice(first)
  const scale = Math.max(0.01, ...shown.flatMap((r) => [Math.abs(r.before), Math.abs(r.after)]))
  const x = (l: number) => 12 + (516 * (l - first)) / (last - first)
  const y = (gap: number) => 87 - (gap * 76) / scale
  const path = (side: "before" | "after") =>
    shown.map((p, j) => (j ? "L" : "M") + x(p.layer) + "," + y(p[side])).join(" ")
  const label = (k: number) => k === first || k === last || d.layers.includes(k)
  const positions =
    shown.length < 10
      ? shown
      : shown.filter(
          (r) =>
            label(r.layer) ||
            (r.layer % 4 === 0 &&
              !d.layers.some((k) => Math.abs(k - r.layer) < 2) &&
              r.layer > first + 1 &&
              r.layer < last - 1),
        )
  const a = tokenName(d.a.text),
    b = tokenName(d.b.text)
  const parts = d.parts
  const things = parts
    ? ([
        ["Applied edit", parts.write],
        ["Model response", parts.response],
        ["Final scaling", parts.scale],
      ] as const)
    : []
  const peak = Math.max(0.0001, ...things.map((x) => Math.abs(x[1])))
  const later = parts && Math.abs(parts.response) > 1e-5 && Math.abs(parts.write) > 1e-5
  return (
    <section className="edit-trace" aria-label="Trace the one-step edit">
      <div className="trace-top">
        <div>
          <b>Same prefix · two passes</b>
          <span>
            Lead of <strong>{a}</strong> over <strong>{b}</strong> in logits
          </span>
        </div>
        <button
          type="button"
          className="movie-play"
          aria-label={playing ? "Pause edit trace" : i === last ? "Replay edit trace" : "Play edit trace"}
          onClick={play}
        >
          {playing ? <Pause /> : i === last ? <RotateCcw /> : <Play />}
        </button>
      </div>
      <div className="trace-pair">
        {(["before", "after"] as const).map((side, k) => (
          <div key={side}>
            <span>
              {k ? "Edited" : "Original"} · L{i}
            </span>
            <b key={i} title={"Top readout ID " + (k ? current.edited_id : current.original_id)}>
              {tokenName(k ? current.edited : current.original)}
            </b>
            <em>{signed(current[side], 3)}</em>
          </div>
        ))}
      </div>
      <div className="trace-plot">
        <svg viewBox="0 0 540 174" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <clipPath id={uid + "past"}>
              <rect width={x(i) + 0.1} height="174" />
            </clipPath>
            <linearGradient id={uid + "glow"} x1="0" x2="1" y1="0" y2="0">
              <stop stopColor="#6d83fe" stopOpacity=".08" />
              <stop offset="1" stopColor="#00a38e" stopOpacity=".22" />
            </linearGradient>
          </defs>
          {shown.map((row) => (
            <line
              key={row.layer}
              x1={x(row.layer)}
              x2={x(row.layer)}
              y1="0"
              y2="174"
              stroke={d.layers.includes(row.layer) ? "#a287ea" : "#dbe3f2"}
              strokeWidth={d.layers.includes(row.layer) ? 2 : 1}
              strokeDasharray={d.layers.includes(row.layer) ? "5 3" : "2 4"}
            />
          ))}
          <line x1={0} x2={540} y1={87} y2={87} stroke="#7d8fad" strokeDasharray="6 3" />
          <g clipPath={"url(#" + uid + "past)"}>
            <path
              fill={"url(#" + uid + "glow)"}
              d={
                path("before") +
                " " +
                [...shown]
                  .reverse()
                  .map((p) => "L" + x(p.layer) + "," + y(p.after))
                  .join(" ") +
                " Z"
              }
            />
          </g>
          {(["before", "after"] as const).map((side, k) => (
            <g key={side}>
              <path
                d={path(side)}
                fill="none"
                stroke="#c3cde3"
                strokeWidth="1.4"
                vectorEffect="non-scaling-stroke"
              />
              <path
                d={path(side)}
                fill="none"
                stroke={k ? "#00846d" : "#295be8"}
                strokeWidth={k ? 2.7 : 3}
                strokeDasharray={k ? "7 4" : undefined}
                vectorEffect="non-scaling-stroke"
                strokeLinejoin="round"
                clipPath={"url(#" + uid + "past)"}
              />
              {shown.map((row) => (
                <circle
                  key={row.layer}
                  cx={x(row.layer)}
                  cy={y(row[side])}
                  r={row.layer === i ? (k ? 5 : 7) : k ? 2 : 3}
                  fill={row.layer > i ? "#bac6df" : k ? "#00846d" : "#295be8"}
                  stroke="white"
                  strokeWidth={row.layer === i ? 1.7 : 0}
                />
              ))}
            </g>
          ))}
        </svg>
        <input
          type="range"
          min={first}
          max={last}
          value={i}
          aria-label="Compare passes at layer"
          aria-valuetext={
            "L" +
            i +
            ". Original lead " +
            signed(current.before) +
            ", edited lead " +
            signed(current.after) +
            " logits"
          }
          onChange={(e) => pause(Number(e.target.value))}
        />
      </div>
      <div className="trace-ticks">
        {positions.map((row) => (
          <button
            type="button"
            className={d.layers.includes(row.layer) ? "injected" : ""}
            key={row.layer}
            aria-label={"Show both at layer " + row.layer}
            aria-pressed={i === row.layer}
            onClick={() => pause(row.layer)}
            style={{ left: x(row.layer) / 5.4 + "%" }}
          >
            {shown.length > 8 ? row.layer : "L" + row.layer}
          </button>
        ))}
      </div>
      <div className="trace-foot">
        <span>Edit at {d.layers.map((l) => "L" + l).join(" · ")}</span>
        {start > 0 && (
          <button
            type="button"
            className="link"
            onClick={() => {
              setFull(!full)
              pause(full ? Math.max(i, start) : i)
            }}
          >
            {full ? "Zoom to edit" : "All " + d.points.length + " layers"}
          </button>
        )}
      </div>
      <p className="trace-explainer">
        {i < d.layers[0]
          ? "Before the edit, the two states match."
          : i === last
            ? "Final lead " + signed(end.before) + " → " + signed(end.after) + " logits."
            : "At L" +
              i +
              ", the lead changed by " +
              signed(current.after - current.before) +
              " logits."}{" "}
        Intermediate winners use the final readout at each layer.
      </p>
      {parts && (
        <div className="trace-account">
          <div>
            <b>Change in the final lead</b>
            <strong>{signed(d.shift)} logits</strong>
          </div>
          {things.map(([name, v]) => (
            <div className="trace-part" key={name}>
              <span>{name}</span>
              <div>
                <i
                  style={{
                    width: (48 * Math.abs(v)) / peak + "%",
                    left: v < 0 ? 50 + (48 * v) / peak + "%" : "50%",
                    background: v < 0 ? "#007761" : "#2758cb",
                  }}
                />
              </div>
              <b>{signed(v)}</b>
            </div>
          ))}
          {later && (
            <p>
              {parts.response * parts.write > 0
                ? "Other activations pushed in the same direction."
                : "Other activations pushed back against the edit."}
            </p>
          )}
          <details>
            <summary>Check the sum</summary>
            <p>
              The first two rows use the original final RMS. The edit counts the exact value each hook added
              or removed. The response counts all other changes to projection inputs. The last row corrects
              for the new RMS.
            </p>
            <p>
              At L{i} the residual vectors differ by {num(current.distance)} in L2 norm. The last-layer score
              error is {num(d.end_error, 5)}. The three terms recover the actual change within{" "}
              {num(parts.error, 5)} logits.
            </p>
          </details>
        </div>
      )}
      <small>
        A positive lead favors {a}. A negative lead favors {b}. Other tokens still compete.
      </small>
      {parts?.restore && report.field && (
        <RestoreTest r={report} source={source} proposal={parts.restore} inspect={inspect} />
      )}
    </section>
  )
}
