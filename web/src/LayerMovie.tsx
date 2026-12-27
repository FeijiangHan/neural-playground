import { useEffect, useId, useState } from "react"
import { Pause, Play, RotateCcw } from "lucide-react"
import { signed } from "./format"
import type { Readout } from "./research"

import { tokenName, probability } from "./lensFormat"
import { LensStage } from "./LensStage"
import { useStudio } from "./studio"
import type { Edit } from "./types"
export { tokenName, probability } from "./lensFormat"

export function LayerMovie({ view, edit }: { view: Readout; edit?: Edit }) {
  const { run } = useStudio()
  const step = view.position - (run?.prompt.ids.length ?? 0) + 1
  return (
    <LensStage step={step} view={view} edit={edit?.step === step ? edit : undefined}>
      <LogitMovie view={view} />
    </LensStage>
  )
}

function LogitMovie({ view }: { view: Readout }) {
  const [track, setTrack] = useState(true)
  const { a } = view
  const { rows, b } = track && view.target ? view.target : view
  const n = rows.length
  const uid = useId().replaceAll(":", "")
  const [motion, setMotion] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches)
  const [i, idx] = useState(() => (motion ? 0 : n - 1))
  const [on, setOn] = useState(false)
  useEffect(() => {
    if (!motion || i >= n - 1) return
    const timer = setTimeout(() => idx((x) => Math.min(n - 1, x + 1)), i === 0 ? 380 : i > n - 5 ? 285 : 120)
    return () => clearTimeout(timer)
  }, [i, motion, n])
  const pause = (v: number) => {
    idx(Math.max(0, Math.min(n - 1, v)))
    setMotion(false)
  }
  const now = rows[i]
  const extent = Math.max(0.01, ...rows.map((v) => Math.abs(v.gap)))
  const X = (j: number) => 14 + (j * 560) / (n - 1)
  const Y = (v: number) => 77 - (v / extent) * 64
  const path = rows.map((p, j) => (j ? "L" : "M") + X(j) + "," + Y(p.gap)).join(" ")
  const area = path + " L574 77 L14 77 Z"
  const active = motion && i < n - 1
  const lastSwitch = Math.min(n - 1, rows.findLastIndex((row) => row.winner !== a.id) + 1)
  const beats = [
    ...new Set([
      Math.floor(n / 4) - 1,
      Math.floor(n / 2) - 1,
      Math.max(lastSwitch - 1, 0),
      lastSwitch,
      n - 1,
    ]),
  ].sort((x, y) => x - y)
  const change = () => {
    if (active) setMotion(false)
    else {
      if (i === n - 1) idx(0)
      setMotion(true)
    }
  }
  return (
    <section className="layer-movie" aria-label="Layer by layer">
      <div className="movie-head">
        <div>
          <span className="section-label">Logit lens · L{i}</span>
          <div className="movie-word" key={i} title={"Token " + now.winner}>
            <b>{tokenName(now.leader)}</b>
            <small>{probability(now.p)}</small>
          </div>
        </div>
        <button
          className="movie-play"
          onClick={change}
          aria-label={active ? "Pause layers" : i === n - 1 ? "Replay layers" : "Play layers"}
        >
          {active ? <Pause /> : i === n - 1 ? <RotateCcw /> : <Play />}
        </button>
      </div>
      {view.target && (
        <div role="group" aria-label="Compare the original winner with" className="race-switch">
          <button aria-pressed={track} onClick={() => setTrack(true)}>
            Track “{tokenName(view.target.b.text)}”
          </button>
          <button aria-pressed={!track} onClick={() => setTrack(false)}>
            Original rival
          </button>
        </div>
      )}
      <div className="race-legend">
        <span>
          <i /> {tokenName(a.text)} <b>#{now.a_rank.toLocaleString("en-US")}</b>
        </span>
        <span>
          <i /> {tokenName(b.text)} <b>#{now.b_rank.toLocaleString("en-US")}</b>
        </span>
        <strong>{signed(now.gap, 3)} logits</strong>
      </div>
      <div className={"race-body" + (on ? " scrubbing" : "")}>
        <svg viewBox="0 0 588 154" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id={uid + "wash"} x1="0" x2="0" y1="0" y2="1" gradientUnits="objectBoundingBox">
              <stop stopColor="#678fff" stopOpacity=".36" />
              <stop offset=".54" stopColor="#8b9cff" stopOpacity=".10" />
              <stop offset="1" stopColor="#9567ef" stopOpacity=".32" />
            </linearGradient>
            <linearGradient id={uid + "ink"} x1="0" y1="0" x2="0" y2="154" gradientUnits="userSpaceOnUse">
              <stop offset=".499" stopColor="#285eed" />
              <stop offset=".501" stopColor="#8850d0" />
            </linearGradient>
            <clipPath id={uid + "show"}>
              <rect x="0" y="0" width={X(i) + 0.25} height="154" />
            </clipPath>
          </defs>
          {rows.map(({ layer }) => (
            <line
              key={layer}
              x1={X(layer)}
              x2={X(layer)}
              y1="4"
              y2="150"
              stroke={i === layer ? "#99b0e9" : "#e3eaf6"}
              strokeDasharray={i === layer ? "" : "2,4"}
            />
          ))}
          <path d="M4 77H584" stroke="#8390ab" strokeDasharray="4,4" />
          <path d={path} fill="none" stroke="#c6d2e9" strokeWidth="1.6" />
          <g clipPath={"url(#" + uid + "show)"}>
            <path d={area} fill={"url(#" + uid + "wash)"} />
            <path
              d={path}
              fill="none"
              stroke={"url(#" + uid + "ink)"}
              strokeWidth="3"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
          </g>
          {rows.map((point, j) => (
            <circle
              key={j}
              r="3"
              cx={X(j)}
              cy={Y(point.gap)}
              fill={j <= i ? (point.gap >= 0 ? "#245ddd" : "#8a43c0") : "#c5cfdf"}
              stroke="white"
              strokeWidth="1"
            />
          ))}
        </svg>
        <div
          className="race-cursor"
          style={{
            left: (X(i) / 588) * 100 + "%",
            top: (Y(now.gap) / 154) * 100 + "%",
            background: now.gap >= 0 ? "#2759ee" : "#8a43c0",
          }}
        />
        <input
          type="range"
          min="0"
          max={n - 1}
          value={i}
          aria-label="Inspect decoder layer"
          aria-valuetext={"Layer " + i + " signed lead " + now.gap.toFixed(3)}
          onPointerDown={() => setOn(true)}
          onPointerUp={() => setOn(false)}
          onPointerCancel={() => setOn(false)}
          onChange={(e) => pause(Number(e.target.value))}
        />
      </div>
      <div className="layer-scale">
        {[0, 4, 8, 12, 16, 20, n - 1].map((l) => (
          <button key={l} onClick={() => pause(l)} style={{ left: (X(l) / 588) * 100 + "%" }}>
            L{l}
          </button>
        ))}
      </div>
      <div className="meter-pair">
        {[a, b].map((t, j) => (
          <div key={t.id}>
            <span>{tokenName(t.text)}</span>
            <div>
              <i style={{ width: (j ? now.b_prob : now.a_prob) * 100 + "%" }} />
            </div>
            <b>{probability(j ? now.b_prob : now.a_prob)}</b>
          </div>
        ))}
      </div>
      <div className="phase-beats" role="group" aria-label="Readout snapshots">
        {beats.map((j) => (
          <button
            key={j}
            type="button"
            title={tokenName(rows[j].leader)}
            aria-pressed={i === j}
            onClick={() => pause(j)}
          >
            <span>L{j}</span>
            <b>{tokenName(rows[j].leader)}</b>
          </button>
        ))}
      </div>
      <p className="readout-note">
        {rows[n - 1].winner !== a.id
          ? "The sampled token ranked #" + a.rank + " before sampling."
          : lastSwitch === n - 1
            ? "The final winner only takes a lasting lead at the last layer."
            : "The winner stays first from L" + lastSwitch + " onward."}{" "}
        {track && view.target && view.target.count > 1 && (
          <>
            Of {view.target.count} target IDs, this one ranked highest at L{n - 1}.{" "}
          </>
        )}
        The curve compares two logits on the original run. Only the last layer makes the prediction.
      </p>
    </section>
  )
}
