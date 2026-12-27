import { chosen } from "./types"
import { useEffect, useRef, useState, type PointerEvent } from "react"
import {
  ChevronLeft,
  ChevronRight,
  FastForward,
  GitFork,
  LoaderCircle,
  Pause,
  Pin,
  Play,
  SlidersHorizontal,
  StepBack,
  StepForward,
  X,
} from "lucide-react"
import { num, signed, tag, tokenText } from "./format"
import { studio, useStudio, useStep } from "./studio"
import { preferred } from "./Results"
import { Stop } from "./Composer"
import type { Trace } from "./types"

function Curve({ trace, n, cursor, reveal }: { trace: Trace; n: number; cursor?: number; reveal: number }) {
  const max = Math.max(...trace.values.map(Math.abs), 1e-10)
  const x = (i: number) => ((i + 0.5) * 1000) / n
  const y = (value: number) => 24 - (22 * value) / max
  const points = trace.values
    .slice(0, reveal)
    .map((v, i) => x(i) + "," + y(v))
    .join(" ")
  return (
    <div className={"trace " + trace.unit.kind}>
      <svg viewBox="0 0 1000 48" preserveAspectRatio="none" aria-hidden="true">
        <line x1="0" y1="24" x2="1000" y2="24" stroke="currentColor" strokeDasharray="3 4" opacity=".6" />
        <polyline
          points={points}
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      {cursor !== undefined && (
        <span
          className="sample"
          style={{ left: x(cursor) / 10 + "%", top: y(trace.values[cursor]) + "px" }}
        />
      )}
      <span className="zero">0</span>
    </div>
  )
}

function Plot() {
  const { run, job, trace, search, replay, cursor, playing, edit } = useStudio()
  const ref = useRef<HTMLDivElement>(null)
  const scrub = useRef<number | undefined>(undefined)
  const pan = useRef<{ pointer: number; x: number; left: number } | undefined>(undefined)
  const [tip, setTip] = useState<number>()
  const step = useStep()
  const i = step?.index
  const n = !run
    ? 0
    : job === "runs"
      ? Math.min(run.limit, Math.max(48, Math.ceil(run.steps.length / 32) * 32))
      : run.steps.length
  useEffect(() => {
    const box = ref.current
    if (!box || !n || i === undefined) return
    const reveal = () => {
      const width = box.scrollWidth / n
      const a = i * width
      const b = a + width
      if (a < box.scrollLeft + 6) box.scrollLeft = Math.max(0, a - width * 2)
      else if (b > box.scrollLeft + box.clientWidth - 6) box.scrollLeft = b - box.clientWidth + width * 2
    }
    reveal()
    const observer = new ResizeObserver(reveal)
    observer.observe(box)
    return () => observer.disconnect()
  }, [n, i])
  if (!run || !n) return <div className="waiting-rail">Waiting for a recorded step</div>
  const reveal = replay && i !== undefined ? i + 1 : run.steps.length
  const max = Math.max(0.0001, ...run.steps.map((t) => t.margin))
  const indexFrom = (e: PointerEvent<HTMLElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.min(run.steps.length - 1, Math.max(0, Math.floor(((e.clientX - r.x) * n) / r.width)))
  }
  const active = tip !== undefined && run.steps[tip] && tip < reveal ? run.steps[tip] : undefined
  const locked = job === "runs" || job === "branches"
  const select = (k: number) => {
    if (k >= 0 && !locked && (cursor?.index !== k || cursor.source !== "output" || playing || edit)) {
      studio.go({ source: "output", index: k }, { sheet: false, replay, keepFilters: true })
    }
  }
  const isVisible = !!search && (search.finish !== "error" || !!search.tests.length)
  const markers = isVisible
    ? search!.plan.map((j) => {
        const list = search!.tests.filter((t) => t.edit.step === j)
        const best = preferred(list.filter((t) => t.edit.visible))
        const pending = job === "search" && list.length < 2 * search!.options.per_type
        return { j, best, pending }
      })
    : []
  if (edit?.visible && !markers.some((m) => m.j === edit.step && m.best))
    markers.push({ j: edit.step, best: edit, pending: false })
  return (
    <div className="plot-outer">
      <div className="roll" ref={ref}>
        <div
          className="grid-plot"
          style={{ minWidth: n + "em" }}
          onPointerDownCapture={(e) => {
            const ticks = e.currentTarget.querySelector(".ticks")?.getBoundingClientRect()
            if (e.pointerType !== "touch" || !ticks || !ref.current || e.clientY < ticks.top - 1) return
            // Chrome can retarget a finger on a tick to the slider above it.
            // Split the two gestures by screen coordinate, independent of hit testing.
            e.preventDefault()
            e.stopPropagation()
            e.currentTarget.setPointerCapture(e.pointerId)
            pan.current = { pointer: e.pointerId, x: e.clientX, left: ref.current.scrollLeft }
          }}
          onPointerMoveCapture={(e) => {
            const drag = pan.current
            if (drag?.pointer === e.pointerId && ref.current) {
              e.stopPropagation()
              ref.current.scrollLeft = drag.left + drag.x - e.clientX
            }
          }}
          onPointerUpCapture={(e) => {
            if (pan.current?.pointer === e.pointerId) pan.current = undefined
          }}
          onPointerCancelCapture={() => {
            pan.current = undefined
          }}
        >
          <div className="marks">
            {markers.map(({ j, best, pending }) => {
              if (j >= reveal || (!best && !pending)) return null
              return (
                <button
                  key={j}
                  className={best ? "verified" : "pending"}
                  title={best ? "Open verified flip at step " + j : "Checking step " + j}
                  aria-label={best ? "Verified flip at step " + j : "Pending step " + j}
                  disabled={locked}
                  style={{ left: ((j + 0.5) * 100) / n + "%" }}
                  onClick={() => (best ? studio.openTest(best) : select(j))}
                >
                  {best ? <GitFork size={13} /> : <i />}
                </button>
              )
            })}
          </div>
          <div
            className={"scrubber" + (locked ? " locked" : "")}
            role="slider"
            aria-label="Output step"
            aria-valuemin={0}
            aria-valuemax={Math.max(0, run.steps.length - 1)}
            aria-valuenow={i ?? 0}
            aria-valuetext={step ? "Step " + i + ", " + tokenText(chosen(step)) : "No output selected"}
            aria-disabled={locked}
            tabIndex={locked ? -1 : 0}
            onKeyDown={(e) => {
              const target = {
                Home: 0,
                End: run.steps.length - 1,
                ArrowLeft: (i ?? 1) - 1,
                ArrowRight: (i ?? -1) + 1,
              }[e.key]
              if (target !== undefined) {
                e.preventDefault()
                e.stopPropagation()
                select(target)
              }
            }}
            onPointerDown={(e) => {
              if (locked || e.button !== 0) return
              e.preventDefault()
              e.currentTarget.setPointerCapture(e.pointerId)
              scrub.current = e.pointerId
              setTip(undefined)
              select(indexFrom(e))
            }}
            onPointerMove={(e) => {
              if (scrub.current === e.pointerId) select(indexFrom(e))
              else if (e.pointerType === "mouse") setTip(indexFrom(e))
            }}
            onPointerLeave={() => setTip(undefined)}
            onPointerCancel={() => {
              scrub.current = undefined
            }}
            onPointerUp={() => {
              scrub.current = undefined
              setTip(undefined)
            }}
          >
            {trace && <Curve n={n} trace={trace} cursor={i} reveal={reveal} />}
            <div className="bars">
              {Array.from({ length: n }, (_, k) => {
                const t = run.steps[k]
                const known = t && k < reveal
                const loop = run.diagnostics?.loops.find((l) => k >= l.start && k < l.end)
                const boundary = run.diagnostics?.thinking?.close_step
                return (
                  <div
                    key={k}
                    data-t={k}
                    className={
                      "bar-slot" +
                      (k === i ? " current" : "") +
                      (k === tip ? " hover" : "") +
                      (known && loop ? (k < loop.start + loop.period ? " echo-start" : " echo") : "") +
                      (known && boundary === k ? " think-close" : "")
                    }
                  >
                    {known && <i style={{ height: (100 * t.margin) / max + "%" }} />}
                  </div>
                )
              })}
            </div>
            {i !== undefined && <span className="playhead" style={{ left: (i * 100) / n + "%" }} />}
          </div>
          <div className="ticks">
            {Array.from({ length: n }, (_, k) => (
              <span key={k}>{(k === 0 || k === n - 1 || (k % 5 === 0 && n - k > 2)) && k}</span>
            ))}
          </div>
          {active && (
            <div
              className="tip"
              style={{ left: "clamp(67px," + ((active.index + 0.5) * 100) / n + "%,100% - 67px)" }}
            >
              {active.index} · {tokenText(chosen(active))} · {num(active.margin)}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export function Timeline() {
  const { run, job, playing, replay, speed, search, trace, pinning, testing } = useStudio()
  const step = useStep()
  const scroll = (d: number) => document.querySelector(".roll")?.scrollBy({ left: d * 210 })
  if (!run) return null
  const locked = !run.steps.length || !!job
  return (
    <footer className="timeline">
      <div className="shell timeline-inner">
        <div className="transport">
          <div className="playback">
            <button
              className="icon"
              title="Previous step"
              aria-label="Previous step"
              disabled={locked || step?.index === 0}
              onClick={() => studio.move(-1)}
            >
              <StepBack />
            </button>
            <button
              className="play"
              disabled={locked}
              onClick={studio.replay}
              aria-label={playing ? "Pause" : "Replay"}
            >
              {playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
              <span>{playing ? "Pause" : "Replay"}</span>
            </button>
            <button
              className="icon"
              title="Next step"
              aria-label="Next step"
              disabled={locked || step?.index === run.steps.length - 1}
              onClick={() => studio.move(1)}
            >
              <StepForward />
            </button>
            <select
              aria-label="Replay speed"
              value={speed}
              disabled={locked}
              onChange={(e) => studio.changeSpeed(Number(e.target.value))}
            >
              {[1, 3, 6, 12, 24].map((v) => (
                <option key={v} value={v}>
                  {v} t/s
                </option>
              ))}
            </select>
            {replay && (
              <button
                className="tiny leave"
                onClick={() => step && studio.step(step.index)}
                aria-label="Exit replay"
              >
                <X /> Exit replay
              </button>
            )}
          </div>
          <div className="plot-title">
            <div>
              <b>Top-two gap</b> <span>· logits</span> {step && <strong>{num(step.margin, 3)}</strong>}
            </div>
            <span className="hint">
              {job === "runs"
                ? run.steps.length + (run.auto ? "" : " / " + run.limit) + " recorded"
                : search
                  ? "◇ Candidate    ·    ◆ Verified flip"
                  : "Shorter bars mean closer calls"}
            </span>
          </div>
          <div className="fork-tools">
            {job === "runs" || job === "branches" ? (
              <Stop label="Stop generation" />
            ) : run.sampling ? (
              <button className="primary find" disabled={locked} onClick={studio.greedy}>
                Run greedy
              </button>
            ) : job === "search" ? (
              <Stop label="Cancel search" />
            ) : (
              <>
                <button
                  className="primary find"
                  disabled={locked || testing || playing || run.steps.length < 2}
                  onClick={() => studio.find()}
                >
                  <GitFork />
                  Find a fork
                </button>
                <button
                  className="icon settings"
                  aria-label="Search settings"
                  title="Search settings"
                  disabled={locked || testing || playing}
                  onClick={() => studio.patch({ dialog: "options" })}
                >
                  <SlidersHorizontal size={17} />
                </button>
              </>
            )}
          </div>
        </div>
        {(pinning || trace) && (
          <div className="pin-line">
            {pinning ? (
              <>
                <LoaderCircle className="spin" />
                <span>Measuring {tag(pinning)}…</span>
              </>
            ) : (
              trace && (
                <>
                  <Pin />
                  <b>{tag(trace.unit)}</b>
                  {step && <span className="mono">{signed(trace.values[step.index], 4)}</span>}
                  <span className="hint">Signed activation · Peak shows magnitude</span>
                  <button className="tiny peak" disabled={locked} onClick={studio.peak}>
                    <FastForward />
                    Peak
                  </button>
                  <button
                    className="icon"
                    onClick={() => void studio.pin(trace.unit)}
                    aria-label="Remove pin"
                  >
                    <X />
                  </button>
                </>
              )
            )}
          </div>
        )}
        <div className="rail">
          <button className="icon rail-pan" aria-label="Scroll timeline left" onClick={() => scroll(-1)}>
            <ChevronLeft />
          </button>
          <Plot />
          <button className="icon rail-pan" aria-label="Scroll timeline right" onClick={() => scroll(1)}>
            <ChevronRight />
          </button>
        </div>
        <div className="mobile-axis">
          <span>Top-two gap · logits</span>
          {step && (
            <b>
              t {step.index} · {num(step.margin)}
            </b>
          )}
          {search && <span>◆ Flip</span>}
        </div>
      </div>
    </footer>
  )
}
