import type { Candidate, Unit } from "./types"
import type { LayerPoint, Label } from "./research"

export type Source = {
  name: string
  target: number
  prompts: number
  source: string
  revision: string
  sha256: string
}
export type TokenHint = { id: number; text: string }
export type Point = LayerPoint & { top: TokenHint[] }
export type TrackMap = Record<string, { rows: Point[]; end_error: number }>
export type DirectionRead = {
  unit: Unit
  value: number
  label?: Label | null
  reads: Record<string, { tokens: TokenHint[]; source: "catalog" | "projection" }>
}
export type Mover = TokenHint & { delta: number; dlog: number }
export type Steer = {
  edit_id: string
  start: number
  applied: { unit: Unit; gain: number }[]
  tracks: TrackMap
  gains: Mover[]
  losses: Mover[]
  tv: number
  kl: number
}
export type LensResult = {
  run_id: string
  step: number
  position: number
  a: Candidate
  b: Candidate
  sources: Record<string, Source>
  tracks: TrackMap
  steer?: Steer
  direction?: DirectionRead
  replay_error: number
}
export const lensNames: Record<string, string> = {
  logit: "Logit",
  j: "J-lens",
  r: "R-lens",
  jpp: "J++",
  s: "S-lens",
  drivers: "Drivers",
}
export const lensColors: Record<string, string> = {
  logit: "#3159d2",
  j: "#973fc4",
  r: "#047969",
  jpp: "#ae4a12",
  s: "#316188",
  drivers: "#54627f",
}
export function checkTracks(tracks: TrackMap, winner: number, methods: string[]) {
  if (!tracks.logit || methods.some((m) => !tracks[m]) || Object.keys(tracks).length !== 1 + methods.length)
    throw new Error("The lens set changed. Reload this session.")
  for (const { rows, end_error } of Object.values(tracks)) {
    if (
      rows.length !== 24 ||
      rows[23].winner !== winner ||
      !(end_error <= 1e-4) ||
      rows.some(
        (p, i) =>
          p.layer !== i ||
          p.a_rank < 1 ||
          p.b_rank < 1 ||
          !Number.isFinite(p.gap) ||
          p.top[0]?.id !== p.winner,
      )
    )
      throw new Error("A readout could not be aligned to the original layers.")
  }
}
