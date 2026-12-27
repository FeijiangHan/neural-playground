import type { Candidate, Unit, Group, Row, Step, Edit } from "./types"

export const titles = { mlp: "MLP", full: "OV · Full", linear: "OV · Linear" }
export const typeName = { mlp: "MLP neuron", full: "Attention OV · Full", linear: "Attention OV · Linear" }
export const tag = (unit: Unit) => "L" + unit.layer + " · " + titles[unit.kind] + " · " + unit.channel
export const unitKey = (u: Unit) => [u.layer, u.kind, u.channel].join("-")
export const same = (a?: Unit | null, b?: Unit | null) => !!a && !!b && unitKey(a) === unitKey(b)
export const coordinates = ({ layer, kind, channel }: Unit | Row): Unit => ({ layer, kind, channel })
export const num = (n: number, digits = 3) => {
  if (n !== 0 && (Math.abs(n) < 10 ** -digits || Math.abs(n) >= 10000)) return n.toExponential(2)
  return n.toFixed(digits)
}
export const signed = (n: number, digits = 3) => (n > 0 ? "+" : "") + num(n, digits)
export const pct = (n: number, decimals = 1) =>
  n === 0
    ? "0%"
    : (n < 0.0001 ? (n * 100).toExponential(1) : (n * 100).toFixed(Math.max(decimals, n < 0.01 ? 2 : 1))) +
      "%"
export function percentageDigits(t: Candidate, rows: Candidate[]) {
  // Two winners showing “30.6%” is unhelpful at a close call. Show enough
  // decimals to distinguish nearby probabilities without inventing precision.
  let decimals = 1
  while (
    decimals < 4 &&
    rows.some(
      (x) => x.probability !== t.probability && pct(x.probability, decimals) === pct(t.probability, decimals),
    )
  )
    decimals++
  return decimals
}
export function tokenText(t: Candidate) {
  if (t.text.includes("\ufffd")) return t.piece
  if (t.special) return t.text
  return (
    t.text
      .replace(/^ +/, (s) => "␣".repeat(s.length))
      .replaceAll("\n", "↵")
      .replaceAll("\t", "⇥")
      .replaceAll("\r", "␍")
      .replace(/ +$/, (s) => "␣".repeat(s.length)) || t.piece
  )
}
export const short = (t: Candidate) =>
  t.text.trim() && !t.text.includes("\ufffd") ? t.text.trim() : tokenText(t)
export const resultName = (e: Edit) =>
  e.flip
    ? e.visible
      ? "Flip"
      : "ID flip"
    : e.max_logit_change === 0
      ? "No measurable change"
      : "Same token, different odds"
export function simpleRange(a: number, b: number) {
  return a === b ? String(a) : a + "–" + b
}
export const approximate = (steps: Step[], i: number) =>
  steps[i] ? short(steps[i].top.find((t) => t.id === steps[i].token_id)!) : "…"

// Each token belongs to exactly one clickable group. Merge whole token spans when
// their boundary falls inside a word. Never split a token with several characters.
export function words(input: Group[]): Group[] {
  if (!input.length || typeof Intl.Segmenter === "undefined") return input
  const text = input.map((g) => g.text).join("")
  const breaks = new Set<number>([0])
  const language = /[\u3400-\u9fff]/u.test(text) ? "zh" : "en"
  for (const s of new Intl.Segmenter(language, { granularity: "word" }).segment(text)) {
    if (s.isWordLike || !s.segment.trim()) {
      breaks.add(s.index)
      breaks.add(s.index + s.segment.length)
    } else for (let i = 0; i <= s.segment.length; i++) breaks.add(s.index + i)
  }
  const output: Group[] = []
  let offset = 0
  for (const g of input) {
    const prev = output.at(-1)
    if (prev && prev.end === g.start && !breaks.has(offset)) {
      prev.end = g.end
      prev.text += g.text
    } else output.push({ ...g })
    offset += g.text.length
  }
  return output
}
