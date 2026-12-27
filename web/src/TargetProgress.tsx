import { useId, useState } from "react"
import type { Investigation } from "./research"
import { pieceName, probability } from "./lensFormat"
import { tag } from "./format"

export function TargetProgress({ r }: { r: Investigation }) {
  const [picked, choose] = useState<number>()
  const id = useId().replaceAll(":", "")
  if (!r.request?.target_limit || r.goal?.source !== "replacement" || !r.view || !r.tests.length) return null
  const first = r.view.b
  const table = r.tests.map((t) => t.edit.after.find((v) => v.id === first.id))
  if (first.id !== r.goal.ids[0] || table.some((v) => !v)) return null
  const rows = [first, ...table.map((v) => v!)]
  const busy = r.status === "busy"
  const best = r.tests.findIndex((t) => t.edit.edit_id === r.recommended) + 1
  const final = best || (busy ? rows.length - 1 : 0)
  const slot = busy || picked == null ? final : Math.min(picked, rows.length - 1)
  const t = r.tests[slot - 1]
  const now = rows[slot]
  const bottom = Math.max(1, Math.ceil(Math.log10(Math.max(...rows.map((x) => x.rank)))))
  const X = (i: number) => (i * 400) / (rows.length - 1)
  const Y = (rank: number) => 8 + (52 * Math.log10(rank)) / bottom
  const trail = rows.map((x, i) => (i ? "L" : "M") + X(i) + "," + Y(x.rank)).join(" ")
  const leader = rows[final]
  const top = rows.reduce((a, b) => (a.rank < b.rank ? a : b))
  const moved = t?.measure?.tv
  const gained = Math.min(moved ?? 0, Math.max(0, now.probability - first.probability))
  const others = Math.max(0, (moved ?? 0) - gained)
  const applied = t?.edit.applied
  const gain = applied && Math.max(...applied.map((a) => a.gain))
  const rank = (v: number) => "#" + v.toLocaleString("en-US")
  return (
    <section className="target-progress" aria-label="Measured target ranks">
      <header>
        <span>
          Rank of{" "}
          <b dir="auto">
            {pieceName(first.text, first.id)}
            {r.goal.pieces[0].partial ? "…" : ""}
          </b>{" "}
          · step {r.step}
        </span>
        <strong>{busy ? "Best " + rank(top.rank) : rank(first.rank) + " → " + rank(leader.rank)}</strong>
      </header>
      <div className="rank-chart">
        <svg viewBox="0 0 400 68" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
              <stop stopColor="#6950eb" stopOpacity=".25" />
              <stop offset="1" stopColor="#3262ec" stopOpacity=".015" />
            </linearGradient>
          </defs>
          {[8, 34, 60].map((y) => (
            <path key={y} d={"M0 " + y + "h400"} stroke="#cbd7ec" strokeDasharray="3 4" />
          ))}
          <path d={trail + "L400,68H0Z"} fill={"url(#" + id + ")"} />
          <path
            d={trail}
            fill="none"
            className="rank-line"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
          <path d={"M" + X(slot) + " 0v68"} stroke="#5349c7" vectorEffect="non-scaling-stroke" />
        </svg>
        {rows.map((x, i) => x.rank === 1 && <i key={i} style={{ left: X(i) / 4 + "%", top: Y(x.rank) }} />)}
        <i className="active-rank" style={{ left: X(slot) / 4 + "%", top: Y(now.rank) }} />
        {!busy && (
          <input
            type="range"
            min={0}
            max={rows.length - 1}
            value={slot}
            aria-label="Inspect target rank by trial"
            aria-valuetext={
              (slot ? "Trial " + slot : "Original") +
              " · rank " +
              now.rank +
              " · " +
              probability(now.probability)
            }
            onChange={(e) => choose(e.target.valueAsNumber)}
          />
        )}
      </div>
      <footer>
        <span>
          {slot ? "Trial " + slot + " / " + r.tests.length : "Original"} · {rank(now.rank)} ·{" "}
          {probability(now.probability)}
        </span>
        {!busy &&
          (slot === final ? (
            <b>{best ? "Selected" : "No improvement"}</b>
          ) : (
            <button className="link" onClick={() => choose(undefined)}>
              Return to result
            </button>
          ))}
      </footer>
      {busy ? (
        <small>{t?.reason} · Each point reruns the same prefix.</small>
      ) : (
        <>
          <small>
            Drag to inspect trials. Higher means better rank on a log scale. Green marks first place.
          </small>
          {!r.preview?.improved && (
            <small>Text did not match. Try a shorter target or select a different position.</small>
          )}
          {t && (
            <small className="rank-units">
              {t.edit.applied.map((a) => tag(a.unit) + " ×" + +a.gain.toFixed(5)).join(" · ")}
            </small>
          )}
          {moved != null && (
            <div className="rank-impact">
              <div>
                <strong>Probability moved · {probability(moved)}</strong>
              </div>
              <div className="impact-bar" aria-hidden="true">
                <i style={{ width: gained * 100 + "%" }} />
                <i style={{ width: others * 100 + "%" }} />
              </div>
              <div className="impact-key">
                <span>To target {probability(gained)}</span>
                <span>To other tokens {probability(others)}</span>
              </div>
            </div>
          )}
          {gain != null && gain > 3 && (
            <small className="strong-gain">
              Peak gain ×{+gain.toFixed(5)}. A word change alone does not establish a change in meaning.
            </small>
          )}
        </>
      )}
    </section>
  )
}
