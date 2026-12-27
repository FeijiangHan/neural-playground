import type { Label, Readout } from "./research"
import type { Edit, Finish, Message, Prompt, Run, Unit } from "./types"
import { same } from "./format"

type Status = "busy" | "stopped" | "complete" | "error"
export type Signal = {
  step: number
  a: number
  b: number
  values?: number[]
  frame?: number
  history?: number
  error?: number
  unavailable?: string
}
type Curve = { values: number[]; peak: number; checks: { index: number; value: number; error: number }[] }
export type Channel = Curve & { unit: Unit; activation: number; size: number; label?: Label | null }
export type InputReading = { index: number; layers: { mlp: number; ov: number }[]; units: Channel[] }
export type Comparison = {
  status: Status
  unit: Unit
  text: string
  answer: string
  ids: number[]
  prompt?: Prompt
  curve?: Curve
  end?: Finish
  error?: string
}
export type Role = { message?: string; reply?: string; inspected: number }
type Reason = "opening" | "selected" | "echo"
type Selection = "echo" | "selected" | "gradient" | "last"
export type Reading = {
  run_id: string
  status: Status
  request: { step?: number; index?: number }
  steps: number[]
  step?: number
  reason?: Reason
  signals: Signal[]
  input?: InputReading
  selection?: Selection
  view?: Readout
  trials: { reason: string; edit: Edit }[]
  role?: Role | null
  recommended?: string | null
  control?: Edit | null
  identity_error?: number
  error?: string
}
export type ReadingPacket =
  | { event: "reading_start"; step: number; steps: number[]; reason: Reason }
  | { event: "reading_signal"; signal: Signal }
  | { event: "reading_input"; reading: InputReading; selection: Selection }
  | { event: "reading_layers"; view: Readout }
  | { event: "reading_trial"; count: number; reason: string; edit: Edit }
  | { event: "comparison_input"; unit: Unit; prompt: Prompt; curve: Curve }
  | { event: "comparison_token"; index: number; token_id: number; text: string }

function validateCurve(curve: Curve, prompt: Prompt) {
  if (
    curve.values.length !== prompt.end - prompt.start ||
    curve.peak < prompt.start ||
    curve.peak >= prompt.end ||
    !curve.values.every(Number.isFinite) ||
    !curve.checks.some((c) => c.index === curve.peak)
  )
    throw new Error("The activity trace does not match the input.")
}
export function validateInput(data: InputReading, prompt: Prompt, index?: number) {
  if (
    data.index < prompt.start ||
    data.index >= prompt.end ||
    (index != null && data.index !== index) ||
    !data.units.length ||
    data.layers.length !== 24
  )
    throw new Error("The model inspected a different position.")
  for (const item of data.units) {
    validateCurve(item, prompt)
    if (!item.checks.some((c) => c.index === data.index)) throw new Error("Missing prefix check.")
  }
}
export function updateReading(r: Reading, p: Message, run: Run): Reading {
  if (p.run_id !== run.run_id || r.run_id !== run.run_id)
    throw new Error("The reading belongs to another answer.")
  if (p.event === "reading_start") {
    if (
      !p.steps.includes(p.step) ||
      p.steps.some((i) => !run.steps[i]) ||
      (r.request.step != null && p.step !== r.request.step)
    )
      throw new Error("The reading missed your word.")
    return { ...r, step: p.step, steps: p.steps, reason: p.reason }
  }
  if (p.event === "reading_signal") {
    const s = p.signal
    if (
      s.step !== r.steps[r.signals.length] ||
      s.a !== run.steps[s.step]?.token_id ||
      (s.values && s.values.length !== run.prompt.end - run.prompt.start)
    )
      throw new Error("The input map is for a different word.")
    return { ...r, signals: [...r.signals, s] }
  }
  if (p.event === "reading_input") {
    validateInput(p.reading, run.prompt, r.request.index)
    return { ...r, input: p.reading, selection: p.selection }
  }
  if (p.event === "reading_layers") {
    const s = r.signals.find((v) => v.step === r.step)
    if (
      !s ||
      p.view.a.id !== s.a ||
      p.view.b.id !== s.b ||
      p.view.rows.length !== 24 ||
      p.view.position !== run.steps[s.step].position
    )
      throw new Error("The layers do not match the selected word.")
    return { ...r, view: p.view }
  }
  if (p.event === "reading_trial") {
    const e = p.edit
    if (
      e.run_id !== run.run_id ||
      e.step !== r.step ||
      e.a !== r.view?.a.id ||
      e.b !== r.view.b.id ||
      e.applied.some((a) => a.hits !== 1 || a.position !== e.position) ||
      p.count !== r.trials.length + 1
    )
      throw new Error("An intervention failed its position check.")
    return { ...r, trials: [...r.trials, { edit: e, reason: p.reason }] }
  }
  if (p.event === "done") {
    if (p.finish !== "complete") return { ...r, status: "stopped" }
    if (
      !r.input ||
      !r.view ||
      r.signals.length !== r.steps.length ||
      (!run.sampling &&
        (!r.trials.some((t) => t.edit.edit_id === p.recommended) ||
          p.identity_error == null ||
          p.identity_error > 1e-4))
    )
      throw new Error("The reading ended before the checks finished.")
    return {
      ...r,
      role: p.role,
      recommended: p.recommended,
      control: p.control,
      identity_error: p.identity_error,
      status: "complete",
    }
  }
  return r
}
export function updateComparison(c: Comparison, p: Message): Comparison {
  if (p.event === "comparison_input") {
    if (!same(p.unit, c.unit) || p.prompt.text !== c.text)
      throw new Error("The comparison used a different channel or prompt.")
    validateCurve(p.curve, p.prompt)
    return { ...c, prompt: p.prompt, curve: p.curve }
  }
  if (p.event === "comparison_token") {
    if (p.index !== c.ids.length) throw new Error("A comparison token is missing.")
    return { ...c, answer: p.text, ids: [...c.ids, p.token_id] }
  }
  if (p.event === "done") {
    if (p.finish !== "complete") return { ...c, status: "stopped" }
    if (!c.prompt || !c.curve || p.response == null || !p.end) throw new Error("The comparison ended early.")
    return { ...c, status: "complete", end: p.end, answer: p.response }
  }
  return c
}
