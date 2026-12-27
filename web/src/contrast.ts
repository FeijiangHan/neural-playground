import type { Unit, Edit, Message, Run } from "./types"
import type { Label } from "./research"
import { same } from "./format"
import presets from "./contrasts.json"

export type Triple = { target: string; near: string; other: string }
export type Controls = { near: string; other: string }
export type Experiment = {
  rows: Triple[]
  concept: string
  position: "last" | "reply"
  holdout: number
  controls?: Controls
}
export type ContrastRequest = Experiment & { step: number; reference?: Unit }
export type Draft = {
  concept: string
  controls: Controls
  phase?: number
  rows: Triple[]
  status: "busy" | "stopped" | "complete" | "error"
  error?: string
}
type Pairs = { wins: number; gap: number; pairs: { values: number[]; gap: number }[] }
type Cue = { id: number; text: string; present: boolean; discovery: number }
type Pick = {
  unit: Unit
  direction: 1 | -1
  label?: Label | null
  reference: boolean
  score: number | null
  discovery: Pairs
}
type Result = {
  holdout: Pairs
  input: number
  output: number
  probe?: { values: number[]; gap: number } | null
}
type Trial = { edit: Edit; control?: Edit | null; identity_error: number }
export type Contrast = {
  status: Draft["status"]
  error?: string
  request: ContrastRequest
  run_id: string
  width?: number
  observed: { positions: number[]; tokens: string[] }[]
  cue?: Cue | null
  cue_outcomes?: boolean[] | null
  candidates?: Pick[]
  results?: Result[]
  input_position?: number
  output_position?: number
  trials: Trial[]
}
export type ContrastPacket =
  | { event: "draft_rows"; phase: number; rows: Triple[] }
  | {
      event: "contrast_start"
      step: number
      position: Experiment["position"]
      discovery: number
      holdout: number
      width: number
    }
  | { event: "contrast_row"; index: number; positions: number[]; tokens: string[] }
  | { event: "contrast_locked"; candidates: Pick[]; cue: Cue | null }
  | {
      event: "contrast_check"
      cue_outcomes: boolean[] | null
      input_position: number
      output_position: number
      results: Result[]
    }
  | ({ event: "contrast_trial"; index: number } & Trial)

export function initialSet(i: number): Experiment {
  const p = presets[i]
  return {
    concept: p.name,
    position: "reply",
    holdout: 4,
    rows: p.rows.map(([target, near, other]) => ({ target, near, other })),
  }
}
export function presetIndex(run: Run) {
  const text = run.prompt.text
  if (run.diagnostics?.count) return 2
  if (/translat|翻译/i.test(text)) return 1
  if (
    /\b(love|hate|heart|adore|love[sd]|affection|romantic|in love|cherish)\b|爱|喜欢|戀|恋|讨厌/i.test(text)
  )
    return 0
}
export function suggestedSet(run: Run, i?: number): Experiment {
  const p = run.prompt.text.trim().toLowerCase()
  i ??= presetIndex(run) ?? 0
  const data = initialSet(i)
  // These are unmeasured, editable controls. Their results never enter channel ranking.
  if (i === 0) {
    if (/^(?:i )?(?:really )?(?:love|adore) you\s*[.!?]*$/.test(p))
      data.controls = { near: "I hate you", other: "I love jazz" }
    else if (/^我(?:很)?爱你[。！？]*$/.test(p)) data.controls = { near: "我讨厌你", other: "我爱爵士乐" }
  }
  return data
}
export function updateContrast(c: Contrast, p: Message, run: Run): Contrast {
  const { step, rows, holdout, position } = c.request
  const n = rows.length - holdout
  if (c.run_id !== p.run_id || c.run_id !== run.run_id)
    throw new Error("The contrast belongs to a different answer.")
  if (p.event === "contrast_start") {
    if (p.step !== step || p.position !== position || p.holdout !== holdout || p.discovery !== n)
      throw new Error("The contrast settings changed.")
    return { ...c, width: p.width }
  }
  if (p.event === "contrast_row") {
    if (
      p.index !== c.observed.length ||
      p.positions.length !== 3 ||
      p.tokens.length !== 3 ||
      (p.index >= n && !c.candidates)
    )
      throw new Error("The search and test rows are out of order.")
    return { ...c, observed: [...c.observed, { positions: p.positions, tokens: p.tokens }] }
  }
  if (p.event === "contrast_locked") {
    if (c.observed.length !== n || c.candidates || p.candidates.some((v) => v.discovery.pairs.length !== n))
      throw new Error("The search ended early.")
    return { ...c, candidates: p.candidates, cue: p.cue }
  }
  if (p.event === "contrast_check") {
    if (
      c.observed.length !== rows.length ||
      p.results.length !== c.candidates?.length ||
      p.results.some((v) => v.holdout.pairs.length !== holdout) ||
      p.output_position !== run.steps[step]?.position ||
      p.input_position !== (position === "last" ? run.prompt.end : run.prompt.ids.length) - 1
    )
      throw new Error("The held-out rows did not match the search.")
    if (c.cue ? p.cue_outcomes?.length !== holdout : p.cue_outcomes !== null)
      throw new Error("The single-token test is incomplete.")
    return {
      ...c,
      cue_outcomes: p.cue_outcomes,
      results: p.results,
      input_position: p.input_position,
      output_position: p.output_position,
    }
  }
  if (p.event === "contrast_trial") {
    const { index, edit, control, identity_error } = p
    if (
      index !== c.trials.length ||
      !c.results ||
      edit.step !== step ||
      edit.run_id !== run.run_id ||
      edit.a !== run.steps[step].token_id ||
      edit.applied.length !== 1 ||
      !same(c.candidates?.[index]?.unit, edit.applied[0].unit) ||
      edit.applied[0].gain !== 0 ||
      edit.applied[0].hits !== 1 ||
      identity_error > 1e-4
    )
      throw new Error("The muted unit did not match the selected position.")
    return { ...c, trials: [...c.trials, { edit, control, identity_error }] }
  }
  if (p.event === "done") {
    if (p.finish !== "complete") return { ...c, status: "stopped" }
    if (!c.results || (!run.sampling && c.trials.length !== c.results.length))
      throw new Error("The comparison ended early.")
    return { ...c, status: "complete" }
  }
  return c
}
