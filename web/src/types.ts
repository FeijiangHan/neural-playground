import type { Label, Catalog, AgentPacket, Measurement, Diagnostics, Timing } from "./research"
import type { ReadingPacket, Role } from "./reading"
import type { ContrastPacket } from "./contrast"
export type Kind = "full" | "linear" | "mlp"
export type Mode = "chat" | "raw" | "think"
export type Unit = { layer: number; kind: Kind; channel: number }
export type Model = {
  lenses?: Record<string, import("./workspace").Source>
  pairs?: boolean
  pair_check?: boolean
  reading?: boolean
  sampling?: boolean
  thinking?: boolean
  think_end_id?: number | null
  agent?: boolean
  target_search?: boolean
  atlas?: Catalog | null
  checkpoint?: string
  status: "starting" | "loading" | "ready" | "error" | "offline"
  revision?: string
  location?: "remote" | "local"
  hardware?: string
  device?: string
  dtype?: string
  torch?: string
  transformers?: string
  backend?: string
  vocab_size?: number
  max_input?: number
  max_gain?: number
  max_new?: number
  sites?: (Omit<Unit, "channel"> & { width: number; path: string })[]
  error?: string
}
export type Group = { start: number; end: number; text: string; incomplete?: boolean }
export type Prompt = {
  text: string
  mode: Mode
  rendered: string
  ids: number[]
  groups: Group[]
  pieces: string[]
  start: number
  end: number
}
export type Candidate = {
  id: number
  text: string
  piece: string
  special: boolean
  rank: number
  logit: number
  probability: number
}
export type Step = {
  close_probability?: number | null
  index: number
  position: number
  token_id: number
  top: Candidate[]
  margin: number
  probability_sum: number
}
export type Finish = "stopped" | "limit" | "eos" | "running" | "error"
export type Sampling = { temperature: number; top_p: number; top_k: number; seed: number }
export const chosen = (step: Step) => step.top.find((t) => t.id === step.token_id)!
export type Run = {
  sampling?: Sampling
  auto: boolean
  diagnostics?: Diagnostics
  run_id: string
  prompt: Prompt
  limit: number
  steps: Step[]
  groups: Group[]
  finish: Finish
}
export type Row = Unit & {
  label?: Label | null
  activation: number
  rank: number
  width: number
  write: number
  norm: number
  path: string
}
export type Track = Omit<Unit, "channel"> & { rms: number; max_abs: number; width: number }
export type Cursor = { source: "input" | "output"; index: number }
export type Filter = {
  layer: number | null
  kind: Kind | "attention" | null
  channel: number | null
  offset: number
}
export type Inspection = Cursor & {
  position: number
  replay_error: number | null
  tracks: Track[]
  items: Row[]
  total: number
  offset: number
  focus: Row | null
}
export type Applied = {
  label?: Label | null
  unit: Unit
  path: string
  shape: number[]
  gain: number
  position: number
  baseline_value: number
  hook_input: number
  value: number
  hits: number
}
export type Edit = {
  edit_id: string
  run_id: string
  step: number
  position: number
  a: number
  b: number
  winner: number
  before: Candidate[]
  after: Candidate[]
  margin_before: number
  margin_after: number
  delta_margin: number
  flip: boolean
  visible: boolean
  replay_error: number
  max_logit_change: number
  probability_sum: number
  applied: Applied[]
}
export type Branch = {
  focusIndex?: number
  timing?: Timing | null
  branch_id: string
  edit: Edit
  groups: Group[]
  finish: Finish
  common: number
  ids: number[]
}
export type Trace = {
  unit: Unit
  valid: boolean
  values: number[]
  peak: number
  start_position: number
  checks: { step: number; error: number; single: number }[]
  tolerance: number
  method: string
}
export type Options = {
  positions: number
  per_type: number
  budget: number
  ranking: "sensitivity" | "write"
  groups: boolean
}
export type Test = { edit: Edit; estimate: number | null }
export type Search = {
  plan: number[]
  options: Options
  tests: Test[]
  checking?: number
  finish: "running" | "stopped" | "complete" | "error"
  recommended?: string | null
}
export type Streaming =
  | "pairs/check"
  | "pairs"
  | "runs"
  | "branches"
  | "search"
  | "investigate"
  | "transfer"
  | "follow"
  | "sweep"
  | "reading"
  | "compare-input"
  | "draft"
  | "contrast"
  | "recheck"
export type Message = {
  request_id: string
  job_id: string
  run_id: string
  branch_id: string
  edit_id: string
} & (
  | import("./pair").PairProgress
  | AgentPacket
  | ReadingPacket
  | ContrastPacket
  | { event: "run"; prompt: Prompt; limit: number }
  | { event: "token"; step: Step; index: number; token_id: number; groups: Group[]; common: number }
  | {
      event: "done"
      pair?: import("./pair").PairResult
      pair_check?: import("./pair").PairCheck
      role?: Role | null
      control?: Edit | null
      identity_error?: number
      end?: Finish
      response?: string
      finish: Finish | "complete"
      diagnostics?: Diagnostics
      timing?: Timing | null
      groups: Group[]
      ids: number[]
      common: number
      recommended?: string | null
      step?: number
      note?: string
      analyst?: string
      basis?: string
      model_selected?: boolean
    }
  | { event: "plan"; positions: number[] }
  | { event: "checking"; step: number }
  | {
      event: "tested"
      step: number
      edit: Edit
      estimate: number | null
      measure?: Measurement | null
      reason?: string
    }
  | { event: "branch"; step: number; limit: number }
  | { event: "error"; detail: string }
)
