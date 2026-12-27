import type { Candidate, Edit, Unit } from "./types"

export type Family = "mlp" | "ov" | "qk" | "head"
export type Address = { layer: number; family: Family; channel: number; pole: 1 | -1 }
export type Label = Address & {
  head?: number
  kv_head?: number
  within?: number
  fires?: string
  writes?: string
  key?: string
  query?: string
  attends?: string
  fires_conf?: number
  writes_conf?: number
  key_conf?: number
  query_conf?: number
  attends_conf?: number
}
export type Catalog = {
  source: string
  dataset_revision: string
  lens_revision: string
  license: string
  labeler: string
  counts: Record<Family, { rows: number; nonempty: number }>
}
export type Reference = {
  label: Label
  parent?: Label
  url: string
  tokens: Record<number, string>
  evidence: { ranks: Record<string, number[]>; stats: Record<string, number | string>; norm?: number }
}
export type LayerPoint = {
  layer: number
  gap: number
  a_rank: number
  b_rank: number
  a_prob: number
  b_prob: number
  leader: string
  winner: number
  p: number
}
export type Phase = {
  start: number
  end: number
  gap: number
  leader: string
  a_rank: number
  b_rank: number
}
export type DirectTerm = { unit: Unit; share: number }
export type DirectGroup = { total: number; high: DirectTerm; low: DirectTerm }
export type Direct = {
  embedding: number
  ov: number
  mlp: number
  gap: number
  error: number
  rows: { layer: number; ov: DirectGroup; mlp: DirectGroup }[]
}
export type Readout = {
  target?: { b: Candidate; rows: LayerPoint[]; count: number }
  rows: LayerPoint[]
  a: Candidate
  b: Candidate
  position: number
  end_error: number
  replay_error: number
  attribution?: Direct | null
}
export type Direction = "seek" | "avoid"
export type Special = "loop" | "shorter" | "longer" | "villain" | "kind"
export type Mode = "count" | "calculation" | "replace" | "ask" | "explain" | Direction | Special
export type Goal = {
  direction: Direction
  terms: string[]
  ids: number[]
  pieces: { text: string; id: number; partial: boolean; terms: string[] }[]
  source:
    | "assistant"
    | "quoted"
    | "count"
    | "calculation"
    | "replacement"
    | "manual"
    | "boundary"
    | "decision"
    | "repeat"
    | "character"
    | "neighbor"
    | "action"
}
export type Timing = {
  length: number
  closed: boolean
  close_step: number | null
  answer: string
  answer_start: number | null
  answer_tokens: number
  eos: boolean
}
export type Loop = {
  start: number
  end: number
  period: number
  copies: number
  step: number
  positions: number[]
  pattern: string
  ids: number[]
  token_id: number
}
export type Behavior = {
  action?: { word: string; id: number; options: Candidate[]; located: "selected" | "completion" | "analyst" }
  kind: Special
  loop?: Loop
  opposite?: string[]
  test?: "boundary" | "fork"
  original?: Timing
}
export type Diagnostics = {
  arithmetic?: {
    rule: "arithmetic" | "larger"
    expression: string
    expected: string
    reported?: string
    status: "match" | "mismatch" | "unknown"
    position?: number
    step?: number
    target?: string
  } | null
  count?: {
    step?: number
    position?: number
    letter: string
    word: string
    observed: string
    positions: number[]
    expected: number
    reported: number
    target?: string
  } | null
  loops: Loop[]
  thinking?: Timing | null
}
export type Review = {
  style: "kind" | "villain"
  before: string
  after: string
  verdict: string
  choices: string[]
  reason: string
}
export type Occurrence = {
  edit: Edit
  step: number
  first_before: number
  first_after: number
  repeat_before: number
  repeat_after: number
  first_log_odds_delta: number
  repeat_log_odds_delta: number
}
export type Control = { edit: Edit; measure: Measurement | null }
export type TargetScore = { mass: number; winner_hit: boolean; probabilities: number[] }
export type Measurement = { tv?: number; before: TargetScore; after: TargetScore }
export type Peak = [channel: number, effect: number, activation: number]
export type Field = { study_id: string; basis: "gap" | "log_odds" | "write"; block: number; rows: Peak[][] }
export type Region = { study_id: string; step: number; cells: Peak[]; label?: Label | null }
export type TransferResult = {
  local?: {
    step: number
    qwen_first: Unit | null
    trials: {
      edit_id: string
      reason: string
      winner: number
      changes: { unit: Unit; gain: number }[]
      after: number | null
      margin_after: number
      replay_error: number
    }[]
    edit: Edit | null
    measure: Measurement | null
    preview: Preview | null
  }
  study_id: string
  source_edit: string
  prompt: string
  mode: string
  limit: number
  finish: string
  output_ids: number[]
  prompt_ids: number[]
  same_prompt: boolean
  text: string
  rule: string
  result: null | {
    edit: Edit
    goal: Goal | null
    measure: Measurement | null
    preview: Preview | null
    same_signs: boolean[]
  }
}
export type TransferProgress = {
  phase: "generate" | "locate" | "test" | "check" | "baseline" | "branch" | "search" | "compare"
  count: number
  limit: number
}
export type FollowResult = {
  study_id: string
  source_edit: string
  limit: number
  budget: number
  old_ids: number[]
  new_ids: number[]
  original: Timing
  edited: Timing
}
export type Suggested = {
  unit: Unit
  gain: number
  reason: string
  estimate: number
  label?: Label
  tokens: string[]
}
export type Trial = { edit: Edit; estimate: number | null; measure: Measurement | null; reason: string }
export type Nearby = {
  word: string
  step: number
  similarity: number
  goal: Goal
  selected: string
  preview: Preview
  tests: Trial[]
}
export type Preview = {
  before: string
  after: string
  steps: number
  ids: number[]
  old_hits?: string[]
  new_hits?: string[]
  improved: boolean
  generated: boolean
  start?: number
  comparable?: boolean
  before_count?: number
  after_count?: number
  before_repeated?: number
  after_repeated?: number
  after_pattern?: string | null
  occurrence?: Occurrence
  before_trigrams?: number
  after_trigrams?: number
  before_positions?: number[]
  after_positions?: number[]
  old_timing?: Timing
  new_timing?: Timing
  delta?: number | null
  same_answer?: boolean
  review?: Review
  alternatives?: {
    edit_id: string
    winner: number
    after: string
    improved: boolean
    after_repeated?: number
    after_count?: number
    new_timing?: Timing
  }[]
}
export type DToken = { id: number; text: string; delta: number; dlog: number }
export type RestoreCandidate = {
  unit: Unit
  gain: number
  clean: number
  changed: number
  contribution: number
  eligible: number
}
export type PairedDepth = {
  a: Candidate
  b: Candidate
  layers: number[]
  points: {
    layer: number
    before: number
    after: number
    original_id: number
    edited_id: number
    original: string
    edited: string
    distance: number
  }[]
  shift: number
  end_error: number
  parts?: {
    restore?: RestoreCandidate | null
    write: number
    response: number
    scale: number
    error: number
    writes: number[]
    responses: number[]
  } | null
}
export type Effect = {
  paired?: PairedDepth
  gains: DToken[]
  losses: DToken[]
  tv: number
  kl: number
  replay_error: number
  edit_id: string
}
export type SweepPoint = {
  step: number
  position: number
  a: number
  rival: number
  winner: number
  text: string
  new_text: string
  before: number
  after: number
  error: number
  margin_after: number
  values: number[]
  hits: number[]
}
export type Sweep = {
  study_id: string
  source_edit: string
  start: number
  end: number
  basis: "copy" | "close" | "goal" | "token"
  points: SweepPoint[]
}
export type Audit = {
  edit_id: string
  direct?: {
    target: Candidate
    selected: number[]
    embedding: number
    mlp: number
    ov: number
    gap: number
    error: number
  } | null
  rows: {
    included: number[]
    edit?: Edit
    winner: number
    text: string
    lead: number
    p_original: number
    p_result: number
    p_target?: number
    target_gap?: number
    replay_error: number
    max_change: number
  }[]
}
export type Recheck = {
  study_id: string
  source_edit: string
  prompt: string
  prompt_ids: number[]
  limit: number
  before: string
  original: number[]
  finish: string
  status: "kept" | "broke" | "unclear" | "skipped"
  reason?: string
  rule?: string
  expected?: string
  reported?: string
  identity_error?: number
  edit?: Edit
  edited?: number[]
  end?: string
  after?: string
}
export type Investigation = {
  rechecks?: Recheck[]
  recheckProgress?: { phase: "original" | "edited"; count: number }
  recheckMessage?: string
  audit?: Audit
  auditProgress?: [number, number]
  sweep?: Sweep
  sweepProgress?: Sweep
  sweepMessage?: string
  request?: {
    audit?: boolean
    max_gain?: number
    target_limit?: number
    step: number
    question: string
    mode: Mode
    scope: "step" | "answer"
    targets: string[]
    rival?: number
    focus?: Unit
    language: string
  }
  manualTests?: Trial[]
  neighbors?: Nearby[]
  field?: Field
  transfers?: TransferResult[]
  transferProgress?: TransferProgress
  transferMessage?: string
  follow?: FollowResult
  followProgress?: TransferProgress
  followMessage?: string
  run_id: string
  step: number
  start: number
  question: string
  mode: Mode
  scope: "step" | "answer"
  status: "busy" | "stopped" | "complete" | "error"
  stage: string
  language?: string
  repeated?: boolean
  scanned?: (TargetScore & { index: number })[]
  behavior?: Behavior | null
  control?: Control | null
  attempts?: number
  previous?: { step: number; tests: Trial[] }[]
  goal?: Goal
  view?: Readout
  phases?: Phase[]
  options?: Suggested[]
  chosen?: number | null
  method?: string
  tests: Trial[]
  recommended?: string | null
  preview?: Preview | null
  effect?: Effect | null
  note?: string
  analyst?: string
  error?: string
  basis?: string
  model_selected?: boolean
}
export type AgentPacket =
  | { event: "recheck_progress"; phase: "original" | "edited"; count: number }
  | ({ event: "rechecked" } & Recheck)
  | { event: "auditing"; step: number; count: number; total: number }
  | ({ event: "sweep_start" } & Omit<Sweep, "points">)
  | { event: "sweep_point"; study_id: string; source_edit: string; point: SweepPoint }
  | { event: "neighbors"; step: number; neighbors: Nearby[] }
  | { event: "field"; step: number; field: Field }
  | ({ event: "progress" } & TransferProgress)
  | ({ event: "transfer_result" } & TransferResult)
  | ({ event: "follow_result" } & FollowResult)
  | { event: "routing"; mode: Mode; language: string }
  | { event: "objective"; goal: Goal }
  | {
      event: "located"
      step: number
      repeated: boolean
      scanned: Investigation["scanned"]
      behavior?: Behavior | null
    }
  | { event: "layers"; step: number; view: Readout; phases: Phase[] }
  | {
      event: "proposals"
      step: number
      options: Suggested[]
      chosen: number | null
      method: string
      order: number[]
    }
  | {
      event: "verified"
      audit?: Audit
      step: number
      recommended: string | null
      preview: Preview | null
      effect: Effect | null
      control?: Control | null
      attempts?: number
    }

export function coordinatesFor(a: Address): Unit | undefined {
  if (a.family === "qk" || a.family === "head") return
  return {
    layer: a.layer,
    kind: a.family === "mlp" ? "mlp" : a.layer % 4 === 3 ? "full" : "linear",
    channel: a.channel,
  }
}
export function where(a: Address): Address {
  return { layer: a.layer, family: a.family, channel: a.channel, pole: a.pole }
}
export function activationLabel(a?: Label | null) {
  return a?.fires?.trim() || ""
}
export function caption(a?: Label | null) {
  if (!a) return ""
  return activationLabel(a) || a.key || a.query || a.attends || (a.writes ? "May favor · " + a.writes : "")
}
export function cardName(a: Address) {
  const type = { mlp: "MLP", ov: a.layer % 4 === 3 ? "OV Full" : "OV Linear", qk: "QK", head: "Head" }[
    a.family
  ]
  return (
    "L" + a.layer + " · " + type + " " + a.channel + (a.family === "head" ? "" : a.pole > 0 ? " +" : " −")
  )
}
