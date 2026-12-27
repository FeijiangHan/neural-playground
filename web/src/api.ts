import type { Message, Model, Streaming } from "./types"

export function uid() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) => n.toString(16).padStart(2, "0")).join(
    "",
  )
}

export function problem(e: unknown) {
  if (e instanceof TypeError && /fetch|network|connection/i.test(e.message))
    return "Lost the model connection. Check the server and try again."
  return e instanceof Error ? e.message : "An unexpected error occurred. Please retry."
}

async function call(path: string, payload?: object, signal?: AbortSignal) {
  const method = payload ? "POST" : "GET"
  const response = await fetch("/api/" + path, {
    method,
    signal,
    cache: "no-store",
    headers: payload ? { "Content-Type": "application/json" } : {},
    body: payload ? JSON.stringify(payload) : undefined,
  })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    throw new Error(data?.detail ?? "Server returned " + response.status + ". Try again.")
  }
  return response
}
export async function modelStatus(retry = false): Promise<Model> {
  const result = await call(
    retry ? "model/retry" : "model",
    retry ? {} : undefined,
    AbortSignal.timeout(8000),
  )
  return result.json()
}

type Binding = { session_id: string; run_id?: string }
export async function request<T>(
  path: string,
  payload: Binding & Record<string, unknown>,
  signal?: AbortSignal,
): Promise<T> {
  const request_id = uid()
  const response = await call(path, { ...payload, request_id }, signal)
  const data = await response.json()
  if (request_id !== data.request_id || (payload.run_id && payload.run_id !== data.run_id))
    throw new Error("The reply belongs to another request. Retry.")
  return data
}

export async function stream(
  path: Streaming,
  payload: Binding & { job_id: string } & Record<string, unknown>,
  consume: (event: Message) => void,
  signal: AbortSignal,
) {
  const request_id = uid()
  const response = await call(path, { ...payload, request_id }, signal)
  if (!response.body) throw new Error("This browser did not provide a response stream.")
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ""
  let run = payload.run_id
  let done = false
  try {
    while (!done) {
      const chunk = await reader.read()
      if (chunk.done) break
      buffer += chunk.value
      let offset = 0
      for (let i = buffer.indexOf("\n"); i >= 0; i = buffer.indexOf("\n", offset)) {
        const line = buffer.slice(offset, i)
        offset = i + 1
        if (!line.trim()) continue
        const packet: Message = JSON.parse(line)
        if (request_id !== packet.request_id || packet.job_id !== payload.job_id)
          throw new Error("A stale job sent an update. Please retry.")
        if (packet.event === "error") throw new Error(packet.detail)
        if (packet.event === "run") run = packet.run_id
        if (!run || run !== packet.run_id) throw new Error("This event is for a different answer.")
        consume(packet)
        if (packet.event === "done") done = true
      }
      buffer = buffer.slice(offset)
    }
    if (!done) throw new Error("The stream ended early. Check the model connection and retry.")
  } finally {
    await reader.cancel().catch(() => {})
  }
}
