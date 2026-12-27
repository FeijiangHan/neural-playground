import { GainLimit } from "./GainLimit"
import { pieceName, probability } from "./lensFormat"
import { chosen } from "./types"
import { useEffect, useRef, useState } from "react"
import {
  ArrowDownRight,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronUp,
  CircleDot,
  CornerDownRight,
  GitBranch,
  GripHorizontal,
  Layers3,
  ListTree,
  LoaderCircle,
  Pin,
  PinOff,
  RotateCcw,
  SplitSquareHorizontal,
  VolumeX,
  X,
} from "lucide-react"
import { Evidence } from "./Evidence"
import {
  num,
  pct,
  percentageDigits,
  resultName,
  same,
  short,
  signed,
  simpleRange,
  tag,
  titles,
  tokenText,
  typeName,
  unitKey,
  words,
} from "./format"
import { studio, useStudio, useStep } from "./studio"
import type { Edit, Step } from "./types"

function Choices({ step }: { step: Step }) {
  const { rival, edit: verified, previousEdit, comparing, job, playing, testing, branch } = useStudio()
  const edit = verified ?? previousEdit
  const changed = edit && !comparing
  const [more, expand] = useState(false)
  const odds = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (odds.current) odds.current.scrollTop = 0
  }, [more, edit?.edit_id, comparing])
  const compact = studio.state.picks.length > 1 && !branch
  const rows = changed ? edit.after : (edit?.before ?? step.top)
  const a = step.top[0]
  const pair = studio.state.pairRecord
  const fromPair = pair?.changed && pair.step === step.index ? pair.sides[0].b : undefined
  const fromEdit = edit?.before.find((v) => v.id === edit.b && v.rank > 5)
  const target = fromEdit ?? fromPair
  const outside = target && target.rank > 5 ? target : undefined
  const b =
    step.top.find((x) => x.id === rival) ??
    (outside?.id === rival ? outside : undefined) ??
    edit?.before.find((x) => x.id === rival) ??
    step.top[1]
  const measured = outside && rows.find((x) => x.id === outside.id)
  const tracked = measured ?? outside
  const gap = a.logit - b.logit
  return (
    <div className="choices">
      <div className="labels">
        <span>
          {studio.state.run?.sampling
            ? "Before sampling"
            : (changed ? "Edited" : "Original") + " probability"}
        </span>
        {compact && (
          <button className="rank-toggle link" aria-expanded={more} onClick={() => expand(!more)}>
            {more ? "Top 2" : "More ranks"}
          </button>
        )}
        {edit ? (
          <span className={"tested" + (comparing ? " blue" : "")}>
            <Check size={13} />
            {comparing ? "Held original" : previousEdit ? "Last test" : "Tested"}
          </span>
        ) : (
          <span>
            {studio.state.run?.sampling
              ? "Sampled rank " + chosen(step).rank
              : compact && !more
                ? "Top 2"
                : "Top 5"}
          </span>
        )}
      </div>
      <div
        className="odds"
        ref={odds}
        style={{ height: "calc(" + Math.min(compact && !more ? 2 : 5, rows.length) + " * var(--bar))" }}
        key={step.index}
      >
        {rows.map((t, index) => {
          const role = t.id === a.id ? "a" : t.id === b.id ? "b" : ""
          const delta = edit ? t.probability - edit.before.find((item) => item.id === t.id)!.probability : 0
          const choice = step.top.slice(1).some((x) => x.id === t.id)
          return (
            <button
              key={t.id}
              style={{ transform: "translateY(" + index * 100 + "%)" }}
              className={"odd" + (changed ? " after" : "") + (index === 0 ? " best" : "")}
              aria-description={(choice ? "Set rival " : "Token ") + tokenText(t) + " ID " + t.id}
              aria-pressed={choice ? role === "b" : undefined}
              disabled={!choice || !!job || playing || testing || !!branch}
              title={
                tokenText(t) +
                " · ID " +
                t.id +
                " · " +
                (100 * t.probability).toFixed(5) +
                "%" +
                (choice ? " · Select as rival" : "")
              }
              onClick={() => studio.rival(t.id)}
            >
              <span className="rank">{t.rank}</span>
              <span className="meter">
                <span className="ink" style={{ width: 100 * t.probability + "%" }} />
                <strong>{tokenText(t)}</strong>
                {role && <b className={"letter " + role}>{role}</b>}
              </span>
              <span className="percentage">{pct(t.probability, percentageDigits(t, rows))}</span>
              {changed && (
                <span className={"prob-delta" + (delta < 0 ? " down" : "")}>{signed(100 * delta, 1)}</span>
              )}
            </button>
          )
        })}
      </div>
      <div className="margin-text">
        <span title={"logit(" + a.id + ") − logit(" + b.id + ")"}>
          <b>a − b</b> {num(gap, 4)} {changed && <>→ {num(edit.margin_after, 4)} </>}logits
        </span>
        <small>
          {changed ? "Δ in percentage points" : !edit && !playing && !job ? "Tap a rival to set b" : ""}
        </small>
      </div>
      {outside && tracked && (
        <button
          className="pair-rival"
          title={"Track token ID " + tracked.id + " as rival b"}
          aria-pressed={rival === tracked.id}
          disabled={!!job || playing || testing || !!branch}
          onClick={() => studio.rival(tracked.id)}
        >
          <span>
            {outside.id === fromPair?.id ? "From B" : "Target"} ·{" "}
            <b dir="auto">{pieceName(tracked.text, tracked.id)}</b>
          </span>
          <strong>
            #{outside.rank}
            {changed && (measured ? " → #" + tracked.rank : " original")}
          </strong>
          <span>{probability(tracked.probability)}</span>
        </button>
      )}
    </div>
  )
}

function TestOutcome({ edit, stale }: { edit: Edit; stale: boolean }) {
  const { branch, job, comparing } = useStudio()
  const direction = edit.delta_margin < 0 ? -1 : edit.delta_margin > 0 ? 1 : 0
  const compare = (on: boolean) => studio.patch({ comparing: on })
  useEffect(() => {
    const reset = () => compare(false)
    window.addEventListener("blur", reset)
    return () => window.removeEventListener("blur", reset)
  }, [])
  return (
    <div className="outcome" data-stale={stale}>
      <div className={"result " + (edit.flip ? "flipped" : "")}>
        <div>
          <strong>{resultName(edit)}</strong>
          {edit.flip && (
            <span className="swap">
              <s>{short(edit.before[0])}</s> → <b>{short(edit.after[0])}</b>
            </span>
          )}
        </div>
        <small>
          {direction === -1 ? <ArrowDownRight /> : direction === 1 ? <ArrowUpRight /> : <CircleDot />}
          Lead {direction === 0 ? "unchanged" : direction === 1 ? "grew" : "shrank"} · Δ{" "}
          {signed(edit.delta_margin, 4)} logits
        </small>
      </div>
      <div className="outcome-tools">
        <button
          className="subtle compare"
          aria-label="Hold Compare"
          disabled={stale}
          aria-pressed={comparing}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId)
            compare(true)
          }}
          onPointerUp={() => compare(false)}
          onPointerCancel={() => compare(false)}
          onLostPointerCapture={() => compare(false)}
          onContextMenu={(e) => e.preventDefault()}
          onBlur={() => compare(false)}
          onKeyDown={(e) => {
            if ([" ", "Enter"].includes(e.key)) {
              e.preventDefault()
              compare(true)
            }
          }}
          onKeyUp={() => compare(false)}
        >
          <SplitSquareHorizontal /> {comparing ? "Original" : "Hold Compare"}
        </button>
        {branch ? (
          <button className="primary" onClick={() => studio.resumeEdit()} disabled={!!job}>
            <SlidersHorizontal /> Edit again
          </button>
        ) : (
          <button className="primary branch-btn" disabled={!!job || stale} onClick={studio.branch}>
            <GitBranch /> Create branch
          </button>
        )}
      </div>
    </div>
  )
}

import { activationLabel } from "./research"
import { BookOpen, Sparkles as ExplainIcon, Link2, SlidersHorizontal } from "lucide-react"
import type { Unit } from "./types"

function UnitPanel() {
  const {
    cursor,
    run,
    job,
    selected,
    reading,
    picks,
    edit,
    trace,
    pinning,
    branch,
    showLayers,
    testing,
    focusIndex,
    pickedRows,
    pickedEvidence,
    previousEdit,
    maxGain,
    doses,
    model,
  } = useStudio()
  const unit = picks[focusIndex]
  const pinned = same(trace?.unit, unit)
  const input = cursor?.source === "input"
  const editable = !run?.sampling && !input && !branch
  const group = picks.length > 1
  const result = edit ?? previousEdit
  const applied = result?.applied[focusIndex]
  const [linked, link] = useState(false)
  const [expanded, expand] = useState(false)
  const [typing, typeIn] = useState<number>()
  const [preview, setPreview] = useState<number | null>(null)
  const last = useRef<number | null>(null)
  const dragging = useRef(false)
  // Switching rows can load a fresh rank, but the selected channel identities are
  // already known. Do not drop the first pointer or keyboard event in that gap.
  const ready = picks.length > 0 && picks.every((u) => pickedRows[unitKey(u)] || pickedEvidence[unitKey(u)])
  const disabled = !!job || (reading && !ready) || !editable
  const fields = picks.map((_, i) => doses?.[i] ?? "100")
  const valid = (s: string) => s.trim() !== "" && Number.isFinite(Number(s)) && +s >= 0 && +s <= maxGain
  // Preserve full measured precision for untouched channels in a joint retest.
  const dose = (s: string, i: number) => {
    const prior = result?.applied[i]?.gain
    return prior !== undefined && s === String(+(100 * prior).toFixed(5)) ? prior : Number(s) / 100
  }
  const bad = fields.some((s) => !valid(s))
  const otherBad = !linked && fields.some((s, i) => i !== focusIndex && !valid(s))
  const amount = preview ?? (valid(fields[focusIndex] ?? "") ? Number(fields[focusIndex]) : 0)
  const mixed = group && linked && preview === null && fields.some((s) => Number(s) !== amount)
  const pending = !!doses && !bad && !disabled && !testing && !edit && preview === null
  const submitFields = () => {
    const state = studio.state
    if (pending && state.doses === doses && state.cursor === cursor && !state.edit && !state.testing)
      void studio.test(fields.map(dose), true)
  }
  useEffect(() => {
    if (!pending || studio.state.error) return
    const timer = window.setTimeout(submitFields, 480)
    return () => window.clearTimeout(timer)
  }, [pending, doses, cursor, maxGain])
  const cancel = () => {
    last.current = null
    dragging.current = false
    setPreview(null)
  }
  const tryGain = (v: number) => {
    if (disabled || otherBad) return
    const values = fields.map((x, i) => (i === focusIndex || linked ? v / 100 : dose(x, i)))
    void studio.test(values)
  }
  const commit = () => {
    const value = last.current
    cancel()
    if (value !== null) tryGain(value)
  }
  const browse = () => {
    studio.patch({ showLayers: true, resultsOpen: false, sheet: false })
    requestAnimationFrame(() => document.querySelector(".layers")?.scrollIntoView({ block: "nearest" }))
  }
  const openLenses = (u: Unit) => {
    const entry = pickedRows[unitKey(u)] ?? pickedEvidence[unitKey(u)]
    const label = entry?.label
    studio.library(
      label ?? {
        family: u.kind === "mlp" ? "mlp" : "ov",
        channel: u.channel,
        layer: u.layer,
        pole:
          (pickedRows[unitKey(u)]?.activation ?? pickedEvidence[unitKey(u)]?.baseline_value ?? 0) < 0
            ? -1
            : 1,
      },
    )
  }
  return (
    <div className={"unit-edit" + (editable ? " edit-live" : "")}>
      <div className="unit-heading">
        <h3>{run?.sampling ? "Neuron activity" : input ? "Input activity" : "One-step edit"}</h3>
        {group && (
          <button
            type="button"
            className="count mix-expand"
            aria-label={picks.length + "/4 · " + (expanded ? "Collapse labels" : "Expand labels")}
            title={expanded ? "Collapse labels" : "Read all labels"}
            aria-expanded={expanded}
            aria-controls="dose-form"
            onClick={() => expand(!expanded)}
          >
            {picks.length}/4 {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        )}
        {group && !branch && (
          <button
            type="button"
            className="link mix-solo"
            aria-label="Solo · Keep only this unit"
            title="Keep only the focused unit"
            disabled={!!job}
            onClick={studio.keepOnly}
          >
            Solo
          </button>
        )}
        {!branch && (
          <button className="link" disabled={!!job} onClick={browse}>
            <Layers3 />
            {showLayers ? "View units" : "Browse units"}
          </button>
        )}
      </div>
      {unit ? (
        <>
          <form
            className={
              "mix-list" + (expanded ? " show-captions" : "") + (group ? " dose-grid group-units" : "")
            }
            id="dose-form"
            onSubmit={(e) => {
              e.preventDefault()
              submitFields()
            }}
          >
            {picks.map((u, i) => {
              const row = pickedRows[unitKey(u)]
              const measured = result?.applied[i] ?? pickedEvidence[unitKey(u)]
              const active = focusIndex === i
              const label = row?.label ?? measured?.label
              const x = row?.activation ?? measured?.baseline_value
              const description =
                activationLabel(label) ||
                (x === 0
                  ? "Zero activation"
                  : x === undefined && reading
                    ? "Reading…"
                    : model.atlas
                      ? "No activation label for this sign"
                      : typeName[u.kind])
              const pre = preview !== null && (active || linked)
              return (
                <div key={unitKey(u)} className={"mix-row " + u.kind + (active ? " active" : "")}>
                  <button
                    className="mix-pick"
                    type="button"
                    aria-pressed={active}
                    aria-description={"Focus " + tag(u)}
                    title={activationLabel(label) ? "Often active for · " + description : description}
                    onClick={() => studio.focusPick(i)}
                  >
                    <span className="unit-title">
                      <span className={"kind " + u.kind}>{titles[u.kind]}</span>
                      <strong>
                        L{u.layer} · {u.channel}
                      </strong>
                      {same(u, trace?.unit) && <Pin size={11} />}
                    </span>
                    <span className="mix-caption" dir="auto">
                      {activationLabel(label) && <span className="label-prefix">Often active for </span>}
                      {label && <b>{label.pole > 0 ? "+" : "−"}</b>}
                      {description}
                    </span>
                  </button>
                  {editable && (
                    <label className="dose-entry">
                      <input
                        type="number"
                        required
                        min={0}
                        max={maxGain}
                        step="any"
                        inputMode="decimal"
                        disabled={disabled}
                        aria-invalid={!valid(fields[i])}
                        aria-label={"Gain percent for " + tag(u)}
                        value={
                          pre
                            ? preview
                            : typing === i || !valid(fields[i]) || !result || Number(fields[i]) < 0.01
                              ? fields[i]
                              : +Number(fields[i]).toFixed(2)
                        }
                        title={fields[i] + "%"}
                        onFocus={() => studio.focusPick(i)}
                        onBlur={() => typeIn(undefined)}
                        onChange={(e) => {
                          typeIn(i)
                          studio.setDose(i, e.target.value)
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault()
                            submitFields()
                          }
                        }}
                      />
                      <span>%</span>
                    </label>
                  )}
                  {branch && measured && (
                    <span className="frozen-dose">{+(measured.gain * 100).toFixed(3)}%</span>
                  )}
                  {group && editable && (
                    <button
                      type="button"
                      className="mix-remove icon"
                      aria-label={"Remove " + tag(u)}
                      title={"Remove " + tag(u)}
                      disabled={!!job}
                      onClick={() => studio.removeUnit(i)}
                    >
                      <X size={15} />
                    </button>
                  )}
                </div>
              )
            })}
          </form>
          <div className={"mix-detail " + unit.kind}>
            <span
              className="active-value"
              title={selected ? "Magnitude rank " + selected.rank + " of " + selected.width : tag(unit)}
            >
              <b>
                {selected
                  ? signed(selected.activation, 3)
                  : applied
                    ? signed(applied.baseline_value, 3)
                    : "…"}
              </b>
              {applied && (
                <span title={edit ? "Applied value" : "Last test"}>→ {signed(applied.value, 3)}</span>
              )}
            </span>
            {!input && model.lenses && (
              <button
                className="lens-open compare-optics"
                type="button"
                onClick={() => studio.patch({ dialog: "lenses" })}
                disabled={!!job || testing}
                aria-label="Compare lenses"
              >
                <Layers3 size={14} />
                Lenses
              </button>
            )}
            {model.atlas && (
              <button
                type="button"
                className="lens-open"
                title="Open neuron lenses"
                aria-label="Open neuron catalog"
                onClick={() => openLenses(unit)}
              >
                <BookOpen size={14} />
                Catalog
              </button>
            )}
            <button
              type="button"
              className={"pin" + (pinned ? " pinned" : "")}
              aria-pressed={pinned}
              aria-label={pinned ? "Unpin unit" : "Pin unit"}
              disabled={!run?.steps.length || !!job || testing}
              title={"Track " + tag(unit) + " across output steps"}
              onClick={() => void studio.pin(unit)}
            >
              {same(unit, pinning) ? <LoaderCircle className="spin" /> : pinned ? <PinOff /> : <Pin />}
              {pinned ? "Unpin" : "Pin"}
            </button>
          </div>
          {run?.sampling ? (
            <p className="note">Inspect and pin freely. Run greedy for causal edits.</p>
          ) : input ? (
            <p className="note">Read only. Pin this unit, then select an output word to test it.</p>
          ) : (
            <div className="gain-control">
              {editable && (
                <>
                  <div className="gain">
                    {group && (
                      <button
                        type="button"
                        className="link-gains"
                        title="Set all gains with one slider"
                        aria-label="Link gains"
                        aria-pressed={linked}
                        onClick={() => link(!linked)}
                      >
                        <Link2 size={14} />
                      </button>
                    )}
                    <label htmlFor="gain">
                      {preview !== null
                        ? "Preview"
                        : group
                          ? linked
                            ? "All"
                            : "Unit " + (focusIndex + 1)
                          : "Gain"}
                    </label>
                    <input
                      id="gain"
                      aria-label="Activation gain"
                      aria-valuetext={mixed ? "Mixed gains" : amount + " percent"}
                      type="range"
                      min={0}
                      max={maxGain}
                      step={1}
                      value={amount}
                      disabled={disabled || otherBad}
                      onPointerDown={(e) => {
                        e.currentTarget.setPointerCapture(e.pointerId)
                        dragging.current = true
                      }}
                      onChange={(e) => {
                        last.current = Number(e.target.value)
                        setPreview(last.current)
                      }}
                      onPointerUp={commit}
                      onKeyUp={(e) => {
                        if (e.key !== "Escape") commit()
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Escape") cancel()
                      }}
                      onBlur={commit}
                      onPointerCancel={cancel}
                      onLostPointerCapture={() => {
                        if (dragging.current) commit()
                      }}
                    />
                    <output htmlFor="gain">
                      {mixed ? "Mixed" : bad && preview === null ? "Check" : +amount.toFixed(2) + "%"}
                    </output>
                  </div>
                  <GainLimit disabled={disabled} />
                  {bad && (
                    <small className="invalid-dose" role="alert">
                      Enter a gain from 0 to {maxGain}% for each unit.
                    </small>
                  )}
                  <div className="test-tools">
                    <button
                      className="mute"
                      disabled={disabled || testing}
                      onClick={() => void studio.test(0)}
                    >
                      <VolumeX />
                      {group ? "Mute group" : "Mute"}
                    </button>
                    <button
                      className="restore"
                      disabled={disabled || testing}
                      onClick={() => void studio.test(1)}
                    >
                      <RotateCcw />
                      Restore
                    </button>
                  </div>
                </>
              )}
              <div className="test-anchor">
                <div className="mix-state" role="status">
                  {preview !== null ? (
                    "Release to apply"
                  ) : testing ? (
                    <>
                      <LoaderCircle className="spin" size={13} />
                      Testing…
                    </>
                  ) : bad ? (
                    "Check gains"
                  ) : pending ? (
                    "Auto · pending"
                  ) : edit ? (
                    <>
                      <Check size={13} />
                      Tested
                    </>
                  ) : (
                    <>
                      <SlidersHorizontal size={12} />
                      Auto · one step
                    </>
                  )}
                  {result && (
                    <span>
                      {previousEdit || preview !== null ? "Last test" : "Gains"} ·{" "}
                      {result.applied.map((a) => +(100 * a.gain).toFixed(2) + "%").join(" / ")}
                    </span>
                  )}
                  {!result && <span>Drag or type a gain · 100% keeps it unchanged</span>}
                </div>
                {result && <TestOutcome edit={result} stale={!edit || preview !== null} />}
              </div>
            </div>
          )}
        </>
      ) : (
        <div className="wait">
          {reading || job ? (
            <>
              <LoaderCircle className="spin" />
              {job ? "Waiting for the current job…" : "Reading activations…"}
            </>
          ) : (
            "Select a unit in Model view."
          )}
        </div>
      )}
    </div>
  )
}

export function Inspector() {
  const { cursor, run, playing, job, replay, sheet, edit, previousEdit, branch, picks } = useStudio()
  const step = useStep()
  const scroll = useRef<HTMLElement>(null)
  const live = job === "runs"
  useEffect(() => {
    if (!playing && !live) scroll.current?.scrollTo({ top: 0 })
  }, [cursor?.index, cursor?.source, playing, live, branch?.branch_id])
  if (!run) return null
  const group =
    cursor &&
    words(step ? run.groups : run.prompt.groups).find((g) => g.start <= cursor.index && cursor.index < g.end)
  const multi = group && group.end - group.start > 1
  const title = step
    ? multi && group.text.trim() && chosen(step).text.trim()
      ? group.text.trim()
      : short(chosen(step))
    : group?.text.trim() || run.prompt.pieces[cursor?.index ?? 0]
  return (
    <aside className={"inspector" + (sheet ? " open" : "")} aria-label="Decision details" ref={scroll}>
      <button
        className="drawer-switch"
        aria-expanded={sheet}
        title={sheet ? "Collapse details" : "Show details"}
        onClick={() => studio.patch({ sheet: !sheet })}
      >
        <span className="drawer-action">{sheet ? "Collapse details" : "Show details"}</span>
        <GripHorizontal className="grip" size={18} />
        <span>
          {!cursor ? "Waiting for model" : step ? "Just before " : "Reading input "}
          {cursor && <b>{title}</b>}
        </span>
        {previousEdit ? (
          <strong>Last test</strong>
        ) : edit ? (
          <strong>{edit.flip ? "Flip" : "Tested"}</strong>
        ) : (
          step && <b>{pct(chosen(step).probability)}</b>
        )}
        {sheet ? <ChevronDown /> : <ChevronUp />}
      </button>
      {!cursor ? (
        <div className="wait">
          <LoaderCircle className="spin" /> Waiting for the first token
        </div>
      ) : (
        <div className="details">
          <div className="decision-head">
            <div className="decision-line">
              <span className="section-label">
                {live ? "Live" : replay ? "Replay" : step ? "Decision" : "Read only"}
              </span>
              <button
                className="token-selector"
                title="Select exact token"
                aria-haspopup="dialog"
                disabled={live || playing || job === "branches"}
                onClick={() => studio.patch({ dialog: "tokens" })}
              >
                <ListTree size={15} />
                {step ? "Step " : "Input "}
                {cursor.index}
                <ChevronDown size={13} />
              </button>
            </div>
            <h2>
              {step ? "Just before " : "Reading input "}
              <span>{title}</span>
              {step &&
                !live &&
                !playing &&
                !job &&
                !run.sampling &&
                !studio.state.branch &&
                studio.state.model.agent && (
                  <button
                    className="why-mini"
                    aria-label="Ask why"
                    onClick={() => void studio.investigate("", "explain")}
                  >
                    <ExplainIcon size={14} /> Why?
                  </button>
                )}
            </h2>
            {multi && (
              <div className="span-hint">
                “{group.text.trim()}” spans {step ? "steps" : "IDs"} {simpleRange(group.start, group.end - 1)}
              </div>
            )}
          </div>
          {step && <Choices step={step} />}
          {!live && !playing && (
            <UnitPanel key={[cursor.source, cursor.index, picks.map(unitKey).join(",")].join("/")} />
          )}
          {!live && !playing && <Evidence />}
          {(live || playing) && (
            <div className="wait">
              <CornerDownRight />
              {live ? "Stop or finish to inspect a position." : "Replay uses the recorded scores."}
            </div>
          )}
        </div>
      )}
    </aside>
  )
}
