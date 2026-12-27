import type { Candidate, Edit } from "./types"
import { checkTracks, type TrackMap, type Source, type Steer } from "./workspace"

export type PairRequest = {
  first: string
  second: string
  mode: "chat" | "raw"
  ceiling: number
}

export type PairProgress = {
  event: "pair_progress"
  phase: "generate" | "measure" | "rank" | "test" | "continue"
  count: number
  total: number
  probability?: number
  arm?: 0 | 1
  text?: string
}

type Output = { text: string; ids: number[]; finish: "eos" | "limit" }
type NewCase = { prompt: string; original: Output & { prompt_ids: number[] } }
export type PairCheck = NewCase &
  (
    | { compatible: false }
    | { compatible: true; edit: Edit; before: Candidate; after: Candidate; branch: Output }
  )
export type Side = Output & {
  prompt_ids: number[]
  position: number
  tracks: TrackMap
  a: Candidate
  b: Candidate
  replay_error: number
}
export type Trial = { edit: Edit; target: Candidate; donor: number[]; estimate: number }
type Transfer = {
  eligible: number
  selected: number | null
  trials: Trial[]
  control?: Pick<Trial, "edit" | "target">
  identity_error?: number
  shift?: Pick<Steer, "tv" | "kl" | "gains" | "losses">
  branch?: Output
}
export type PairResult = {
  schema: "neural-pair/1"
  revision: string
  dtype: string
  request: PairRequest
  window: number
  step: number
  changed: boolean
  prefix: string
  sources: Record<string, Source>
  sides: [Side, Side]
  transfer?: Transfer
  checks?: PairCheck[]
}

export function checkFrozen(pair: PairResult, trial: Trial, prompt: string, result: PairCheck) {
  const step = pair.step
  const a = pair.sides[0]
  const prefix = a.ids.slice(0, step)
  const valid = result.original.ids.length > step && sameIds(result.original.ids.slice(0, step), prefix)
  const fail = () => {
    throw new Error("The frozen check does not match this comparison. Try again.")
  }
  if (result.prompt !== prompt || result.compatible !== valid) fail()
  if (!result.compatible) return
  const { edit, branch, before, after } = result
  if (
    edit.step !== step ||
    edit.position !== result.original.prompt_ids.length - 1 + step ||
    before.id !== a.b.id ||
    after.id !== a.b.id ||
    result.original.ids[step] !== edit.a ||
    branch.ids[step] !== edit.winner ||
    !sameIds(branch.ids.slice(0, step), prefix) ||
    edit.applied.length !== trial.edit.applied.length ||
    edit.applied.some(({ unit, gain, hits }, i) => {
      const old = trial.edit.applied[i]
      return (
        hits !== 1 ||
        gain !== old.gain ||
        unit.kind !== old.unit.kind ||
        unit.layer !== old.unit.layer ||
        unit.channel !== old.unit.channel
      )
    })
  )
    fail()
}

export const sameIds = (a: number[], b: number[]) => a.length === b.length && a.every((id, i) => id === b[i])

export function validatePair(p: PairResult, req: PairRequest, revision?: string) {
  const [a, b] = p.sides,
    t = p.step
  const failure = () => {
    throw new Error("These measurements do not match the two prompts. Try again.")
  }
  if (
    p.schema !== "neural-pair/1" ||
    (revision && revision !== p.revision) ||
    (Object.keys(req) as (keyof PairRequest)[]).some((k) => p.request[k] !== req[k]) ||
    a.a.id !== b.a.id ||
    a.b.id !== b.b.id ||
    a.a.id === a.b.id ||
    a.ids[t] !== a.a.id ||
    b.ids[t] !== (p.changed ? b.b.id : b.a.id) ||
    !sameIds(a.ids.slice(0, t), b.ids.slice(0, t)) ||
    (!p.changed && (!sameIds(a.ids, b.ids) || !!p.transfer)) ||
    (p.changed && !p.transfer)
  )
    failure()
  for (const s of p.sides) {
    if (
      s.position !== s.prompt_ids.length - 1 + t ||
      s.replay_error > 1e-4 ||
      !["eos", "limit"].includes(s.finish)
    )
      failure()
    checkTracks(s.tracks, s.ids[t], Object.keys(p.sources))
  }
  const tr = p.transfer
  if (!tr) return
  for (const trial of tr.trials) {
    const { edit, target, donor } = trial
    if (
      target.id !== a.b.id ||
      edit.b !== a.b.id ||
      !edit.after.some(
        (x) => x.id === a.b.id && x.rank === target.rank && x.probability === target.probability,
      ) ||
      edit.step !== t ||
      edit.a !== a.a.id ||
      edit.position !== a.position ||
      edit.applied.length !== donor.length ||
      edit.applied.some(
        (x, i) =>
          x.hits !== 1 ||
          x.gain < 0 ||
          x.gain > req.ceiling ||
          Math.abs(x.value - donor[i]) > 1e-4 * (1 + Math.abs(donor[i])),
      )
    )
      failure()
  }
  if (tr.selected === null) {
    if (tr.trials.length) failure()
  } else if (
    !tr.trials[tr.selected] ||
    !tr.branch ||
    !tr.shift ||
    !(tr.identity_error !== undefined && tr.identity_error <= 1e-4) ||
    tr.branch.ids[t] !== tr.trials[tr.selected].edit.winner ||
    !sameIds(tr.branch.ids.slice(0, t), a.ids.slice(0, t)) ||
    (tr.control && tr.control.target.id !== a.b.id)
  )
    failure()
}
