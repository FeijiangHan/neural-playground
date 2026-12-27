export function tokenName(text: string) {
  if (text.includes("�")) return "byte fragment"
  if (text === "<|im_end|>" || text === "<|endoftext|>") return "End of reply"
  if (text === "</think>") return "End thinking"
  if (/^\n+$/.test(text)) return text.length === 1 ? "Newline" : text.length + " newlines"
  if (/^ +$/.test(text)) return text.length === 1 ? "Space" : text.length + " spaces"
  if (text && !text.replace(/[\p{C}\p{Z}\s]/gu, ""))
    return Array.from(text.trim() || text)
      .map((ch) => "U+" + ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0"))
      .join(" ")
  return text.trim() || text.replaceAll("\n", "↵").replaceAll(" ", "␣").replaceAll("\t", "⇥") || "∅"
}

/** Retain leading spaces and the ID of a partial byte in lists of alternatives. */
export function pieceName(text: string, id: number) {
  return (
    (text.trim() && text.startsWith(" ") ? "␣" : "") + tokenName(text) + (text.includes("�") ? " #" + id : "")
  )
}
export function probability(p: number) {
  if (p === 0) return "0%"
  return (
    (p * 100 < 0.00001
      ? (p * 100).toExponential(1)
      : (p * 100).toLocaleString("en-US", { maximumSignificantDigits: 3 })) + "%"
  )
}
