import { useSyncExternalStore } from "react"
import { modelStatus, problem, request, stream, uid } from "./api"
import { sameIds, type PairResult, type Trial } from "./pair"
import { coordinates, same, unitKey } from "./format"
import type {
  Applied,
  Branch,
  Cursor,
  Edit,
  Filter,
  Finish,
  Inspection,
  Message,
  Mode,
  Model,
  Options,
  Row,
  Run,
  Search,
  Streaming,
  Trace,
  Unit,
} from "./types"

import type {
  Address,
  Investigation,
  Mode as AgentMode,
  Measurement,
  SweepPoint,
  TransferResult,
} from "./research"
import { coordinatesFor } from "./research"
import { checkTracks, type LensResult } from "./workspace"
import { updateContrast, type Contrast, type ContrastRequest, type Draft, type Experiment } from "./contrast"
import {
  updateReading,
  updateComparison,
  validateInput,
  type Reading,
  type Comparison,
  type InputReading,
} from "./reading"
export const pageSize = 8
const defaults = (): Filter => ({ layer: null, kind: null, channel: null, offset: 0 })
const initialOptions = (): Options => ({
  positions: 3,
  per_type: 2,
  budget: 15,
  ranking: "sensitivity",
  groups: true,
})
export type DialogName =
  | "pairs"
  | "lenses"
  | "about"
  | "info"
  | "export"
  | "options"
  | "history"
  | "tokens"
  | "library"
  | "agent"
  | null
type State = {
  pairRecord?: PairResult
  view: "guide" | "lab"
  panel?: "why" | "debug"
  story?: Reading
  inspectInput?: InputReading
  observing?: number
  other?: Comparison
  selectedWord?: number
  chapter?: "input" | "layers" | "test" | "pattern"
  contrast?: Contrast
  experiment?: Experiment
  draft?: Draft
  channel?: number
  atlasAddress?: Address
  analysis?: Investigation
  agentMode?: AgentMode
  agentAuto?: boolean
  pinnedRequest?: Address
  model: Model
  text: string
  mode: Mode
  sampling?: import("./types").Sampling
  length: number
  error: string
  dialog: DialogName
  run?: Run
  cursor?: Cursor
  rival?: number
  filter: Filter
  reading: boolean
  inspection?: Inspection
  picks: Unit[]
  focusIndex: number
  pickedRows: Record<string, Row>
  pickedEvidence: Record<string, Applied>
  selected?: Row
  edit?: Edit
  previousEdit?: Edit
  doses?: string[]
  maxGain: number
  targetGain: number
  gain: number
  testing: boolean
  comparing: boolean
  branches: Branch[]
  branch?: Branch
  search?: Search
  options: Options
  resultsOpen: boolean
  job?: Streaming
  stopping: boolean
  trace?: Trace
  pinning?: Unit
  replay: boolean
  playing: boolean
  speed: number
  showLayers: boolean
  sheet: boolean
  editor: boolean
  exporting: boolean
  rewound: boolean
}

function blank(): State {
  return {
    view: new URLSearchParams(location.search).get("view") === "lab" ? "lab" : "guide",
    model: { status: "starting" },
    text: "",
    mode: "chat",
    length: 0,
    error: "",
    dialog: null,
    filter: defaults(),
    reading: false,
    picks: [],
    pickedRows: {},
    pickedEvidence: {},
    focusIndex: 0,
    gain: 1,
    maxGain: 150,
    targetGain: 2000,
    testing: false,
    comparing: false,
    branches: [],
    options: initialOptions(),
    resultsOpen: true,
    stopping: false,
    replay: false,
    playing: false,
    speed: 6,
    showLayers: false,
    sheet: false,
    editor: false,
    exporting: false,
    rewound: false,
  }
}

class Studio {
  homeKey = 0
  state = blank()
  private session = uid()
  private listeners = new Set<() => void>()
  private task?: { id: string; abort: AbortController }
  private navigation = 0
  private edits = 0
  private page = 0
  private pinRequest = 0
  private pending?: AbortController
  private lookup?: ReturnType<typeof setTimeout>
  private timer?: ReturnType<typeof setInterval>
  private health?: ReturnType<typeof setTimeout>

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }
  snapshot = () => this.state
  patch = (change: Partial<State>) => {
    this.state = { ...this.state, ...change }
    this.listeners.forEach((fn) => fn())
  }
  private fail = (err: unknown) => {
    this.patch({ error: problem(err) })
    if (err instanceof TypeError) void this.check()
  }

  check = async (retry = false) => {
    clearTimeout(this.health)
    try {
      const model = await modelStatus(retry)
      this.patch({ model, ...(model.status === "ready" && !model.reading ? { view: "lab" as const } : {}) })
    } catch (e) {
      this.patch({ model: { status: "offline", error: problem(e) } })
    }
    if (["starting", "loading", "offline"].includes(this.state.model.status))
      this.health = setTimeout(this.check, this.state.model.status === "offline" ? 4000 : 1200)
  }

  private binding() {
    return { session_id: this.session, run_id: this.state.run?.run_id }
  }
  readLenses = async (step: number, rival: number, unit?: Unit, edit?: Edit, signal?: AbortSignal) => {
    const { run, model } = this.state
    if (!run?.steps[step]) throw new Error("Choose a recorded decision.")
    const data = await request<LensResult>(
      "lenses",
      {
        ...this.binding(),
        step,
        rival,
        unit: unit ? coordinates(unit) : undefined,
        edit_id: edit?.edit_id,
      },
      signal,
    )
    const recorded = run.steps[step]
    if (
      this.state.run?.run_id !== run.run_id ||
      step !== data.step ||
      data.position !== recorded.position ||
      data.a.id !== recorded.token_id ||
      data.b.id !== rival ||
      data.steer?.edit_id !== edit?.edit_id ||
      (unit && !same(data.direction?.unit, unit))
    )
      throw new Error("These lenses belong to a different decision.")
    const methods = Object.keys(model.lenses ?? {})
    checkTracks(data.tracks, recorded.top[0].id, methods)
    if (edit && data.steer) checkTracks(data.steer.tracks, edit.winner, methods)
    return data
  }
  private invalidate() {
    this.navigation++
    this.edits++
    this.page++
    clearTimeout(this.lookup)
    clearInterval(this.timer)
    this.pending?.abort()
  }
  // A new prompt gets a fresh session. Late clears and packets can only affect the old session.
  reset = (keepDraft = false) => {
    const { model, text, length, mode, sampling, options, speed, view } = this.state
    this.invalidate()
    this.homeKey++
    this.pinRequest++
    this.task?.abort.abort()
    this.task = undefined
    const expired = this.session
    this.session = uid()
    if (this.state.job || this.state.run) void request("clear", { session_id: expired }).catch(() => {})
    this.state = {
      ...blank(),
      model,
      options,
      speed,
      view,
      ...(keepDraft ? { text, length, mode, sampling } : {}),
    }
    this.patch({})
  }

  private async launch(job: Streaming, body: object, receive: (packet: Message) => void) {
    if (this.task) return
    clearInterval(this.timer)
    const task = (this.task = { id: uid(), abort: new AbortController() })
    this.patch({
      job,
      stopping: false,
      error: "",
      dialog:
        this.state.view === "lab" && ["investigate", "transfer", "follow", "sweep"].includes(job)
          ? "agent"
          : null,
      playing: false,
      sheet: false,
    })
    try {
      await stream(
        job,
        { ...this.binding(), job_id: task.id, ...body },
        (packet) => {
          if (this.task === task) receive(packet)
        },
        task.abort.signal,
      )
    } catch (err) {
      if (this.task !== task) return
      if (job === "recheck" && this.state.analysis) {
        this.patch({
          analysis: { ...this.state.analysis, recheckMessage: problem(err), recheckProgress: undefined },
        })
      } else if (job === "contrast" && this.state.contrast) {
        this.patch({ contrast: { ...this.state.contrast, status: "error", error: problem(err) } })
      } else if (job === "draft" && this.state.draft) {
        this.patch({ draft: { ...this.state.draft, status: "error", error: problem(err) } })
      } else if (job === "reading" && this.state.story) {
        this.patch({ story: { ...this.state.story, status: "error", error: problem(err) } })
      } else if (job === "compare-input" && this.state.other) {
        this.patch({ other: { ...this.state.other, status: "error", error: problem(err) } })
      } else if (job === "investigate" && this.state.analysis) {
        this.patch({ analysis: { ...this.state.analysis, status: "error", error: problem(err) } })
      } else if (job === "sweep" && this.state.analysis) {
        this.patch({
          analysis: { ...this.state.analysis, sweepMessage: problem(err), sweepProgress: undefined },
        })
      } else if (job === "transfer" && this.state.analysis) {
        this.patch({
          analysis: { ...this.state.analysis, transferMessage: problem(err), transferProgress: undefined },
        })
      } else if (job === "follow" && this.state.analysis) {
        this.patch({
          analysis: { ...this.state.analysis, followMessage: problem(err), followProgress: undefined },
        })
      } else this.fail(err)
      const { run, search, branch } = this.state
      if (run && job === "runs") this.patch({ run: { ...run, finish: "error" } })
      if (search && job === "search") this.patch({ search: { ...search, finish: "error" } })
      if (branch && job === "branches") this.patch({ branch: { ...branch, finish: "error" } })
    } finally {
      if (this.task === task) {
        this.task = undefined
        this.patch({ job: undefined, stopping: false })
        this.read(0)
      }
    }
  }
  stop = async () => {
    const task = this.task
    if (!task) return
    this.patch({ stopping: true })
    try {
      const reply = await request<{ cancelled: boolean }>("cancel", {
        session_id: this.session,
        job_id: task.id,
      })
      if (!reply.cancelled && this.task === task) this.patch({ stopping: false })
    } catch (err) {
      if (this.task === task) {
        this.patch({ stopping: false })
        this.fail(err)
      }
    }
  }
  generateAndCheck = async () => {
    const job = this.generate()
    if (!job) return
    const session = this.session
    await job
    const { run, model } = this.state
    if (
      session === this.session &&
      model.agent &&
      run?.finish === "eos" &&
      !run.sampling &&
      run.diagnostics?.count?.step != null
    ) {
      if (this.state.view === "guide") await this.debug()
      else await this.investigate("", "count", "answer")
    }
  }
  generate = () => {
    const { text, mode, length, model, sampling } = this.state
    if (!text.trim() || model.status !== "ready") return
    if (!Number.isInteger(length) || length < 0 || length > (model.max_new ?? 160)) {
      this.patch({
        error: "Clear the limit for Auto or enter a positive token count within the model context.",
      })
      return
    }
    this.reset(true)
    return this.launch(
      "runs",
      { prompt: text, mode, max_new_tokens: length || (model.sampling ? null : model.max_new), sampling },
      (p) => {
        if (p.event === "run") {
          this.patch({
            run: {
              run_id: p.run_id,
              prompt: p.prompt,
              limit: p.limit,
              auto: !length && !!model.sampling,
              sampling,
              steps: [],
              groups: [],
              finish: "running",
            },
          })
        }
        const { run } = this.state
        if (!run) return
        if (p.event === "token") {
          if (
            p.step.index !== run.steps.length ||
            p.step.position !== run.prompt.ids.length - 1 + p.step.index
          )
            throw new Error("A generation step is missing. Please retry.")
          this.patch({
            run: { ...run, steps: [...run.steps, p.step], groups: p.groups },
            cursor: { source: "output", index: p.step.index },
            rival: p.step.top[1].id,
          })
        } else if (p.event === "done") {
          this.patch({
            run: { ...run, finish: p.finish as Finish, groups: p.groups, diagnostics: p.diagnostics },
          })
          if (run.steps.length) this.go({ source: "output", index: 0 }, { first: true })
          else this.go({ source: "input", index: run.prompt.start }, { first: true })
        }
      },
    )
  }
  guided = async (mode: AgentMode = "explain", question = "", scope: "step" | "answer" = "answer") => {
    const request = this.state.pinnedRequest
    const job = this.generate()
    if (!job) return
    const session = this.session
    await job
    const { run } = this.state
    if (session !== this.session || !run?.steps.length || run.finish === "stopped" || run.finish === "error")
      return
    if (request) {
      await this.trackReference(request)
      return
    }
    await this.investigate(question, mode, scope)
  }
  library = (a?: Address) => this.patch({ dialog: "library", atlasAddress: a })
  trackReference = async (a: Address) => {
    const unit = coordinatesFor(a)
    if (!unit) return
    const { run, job } = this.state
    if (job) return
    if (!run?.steps.length) {
      this.patch({ pinnedRequest: a, dialog: null })
      return
    }
    this.patch({ dialog: null, showLayers: false, resultsOpen: false, branch: undefined })
    if (!same(this.state.trace?.unit, unit)) await this.pin(unit)
    const { trace } = this.state
    if (run !== this.state.run || !trace || !same(trace.unit, unit)) return
    const best = trace.values.reduce(
      (index, x, i) => (x * a.pole > trace.values[index] * a.pole ? i : index),
      0,
    )
    if (trace.values[best] * a.pole <= 0) {
      this.go({ source: "output", index: trace.peak }, { focus: unit, sheet: true })
      this.patch({ error: "That sign never appeared. Showing the strongest activation on the other side." })
    } else this.go({ source: "output", index: best }, { focus: unit, sheet: true })
  }
  openAgent = (mode: AgentMode = "ask") => {
    if (this.state.job || this.state.playing) return
    this.patch({ dialog: "agent", agentMode: mode, agentAuto: mode !== "seek" && !this.state.rewound })
  }
  closeDialog = () => {
    if (
      this.state.dialog === "agent" &&
      this.state.job &&
      ["investigate", "transfer", "follow", "sweep"].includes(this.state.job)
    )
      void this.stop()
    this.patch({ dialog: null })
  }
  switchView = (view: "guide" | "lab") => {
    const { job, playing, model } = this.state
    if (job || playing || (view === "guide" && !model.reading)) return
    this.invalidate()
    this.pinRequest++
    this.patch({
      view,
      sheet: false,
      editor: false,
      dialog: null,
      reading: false,
      testing: false,
      replay: false,
      observing: undefined,
      pinning: undefined,
      pinnedRequest: undefined,
    })
    if (view === "lab") this.read(0)
    window.scrollTo(0, 0)
  }
  backToAnswer = () => {
    if (this.state.job) return
    if (this.state.observing != null) this.invalidate()
    this.patch({ panel: undefined, selectedWord: undefined, observing: undefined })
  }
  focusWord = (index: number) => {
    if (this.state.job || !this.state.run?.steps[index]) return
    this.go({ source: "output", index }, { sheet: false })
    this.patch({ selectedWord: index, observing: undefined })
  }
  why = async (step?: number, chapter?: State["chapter"], refresh = false) => {
    const { run, job, story, view, model } = this.state
    if (job || !model.reading || !run?.steps.length) return
    if (view === "lab") this.switchView("guide")
    this.patch({ panel: "why", editor: false, dialog: null, chapter: chapter ?? "input" })
    if (story?.status === "complete" && (step == null || step === story.step) && !refresh) {
      if (story.step != null && story.step !== this.state.cursor?.index) this.focusWord(story.step)
      return
    }
    this.invalidate()
    const initial: Reading = {
      run_id: run.run_id,
      status: "busy",
      request: { step },
      steps: [],
      signals: [],
      trials: [],
    }
    this.patch({
      story: initial,
      other: undefined,
      inspectInput: undefined,
      observing: undefined,
      channel: 0,
      branch: undefined,
      contrast: undefined,
    })
    await this.launch("reading", initial.request, (p) => {
      const current = this.state.story
      if (!current || run !== this.state.run) return
      const next = updateReading(current, p, run)
      if (p.event === "reading_start") {
        this.go({ source: "output", index: p.step }, { sheet: false })
        this.patch({ selectedWord: p.step })
      }
      this.patch({ story: next })
    })
  }
  chooseInput = async (index: number) => {
    const { run, job, story } = this.state
    if (!run || job || story?.status !== "complete") return
    this.invalidate()
    const page = this.page
    this.patch({ observing: index, other: undefined, error: "", channel: 0 })
    const signal = (this.pending = new AbortController()).signal
    try {
      const data =
        story.input?.index === index
          ? story.input
          : await request<InputReading>("read-input", { ...this.binding(), index }, signal)
      if (page !== this.page || story !== this.state.story) return
      validateInput(data, run.prompt, index)
      this.patch({ inspectInput: data, observing: undefined })
    } catch (err) {
      if (page !== this.page) return
      this.patch({ observing: undefined })
      this.fail(err)
    }
  }
  compareInput = async (text: string, unit: Unit) => {
    const { story, job, observing } = this.state
    if (job || observing != null || story?.status !== "complete" || !text.trim()) return
    this.patch({ other: { status: "busy", text, unit, answer: "", ids: [] } })
    await this.launch("compare-input", { prompt: text, unit: coordinates(unit) }, (p) => {
      const current = this.state.other
      if (current && story === this.state.story) this.patch({ other: updateComparison(current, p) })
    })
  }
  compareSet = async (request: ContrastRequest) => {
    const { job, story, run } = this.state
    if (job || !run || story?.status !== "complete" || story.step !== request.step) return
    const { step: _step, reference: _reference, ...experiment } = request
    this.patch({
      experiment,
      contrast: { run_id: run.run_id, request, status: "busy", trials: [], observed: [] },
    })
    await this.launch("contrast", request, (p) => {
      const current = this.state.contrast
      if (current && story === this.state.story) this.patch({ contrast: updateContrast(current, p, run) })
    })
  }
  suggestSet = async (concept: string, controls: Draft["controls"]) => {
    const { job, run } = this.state
    if (job || !run || !concept.trim()) return
    this.patch({ draft: { concept, controls, status: "busy", rows: [] } })
    await this.launch("draft", { concept, controls }, (p) => {
      const draft = this.state.draft
      if (!draft || run !== this.state.run) return
      if (p.event === "draft_rows") this.patch({ draft: { ...draft, phase: p.phase, rows: p.rows } })
      if (p.event === "done")
        this.patch({ draft: { ...draft, status: p.finish === "complete" ? "complete" : "stopped" } })
    })
  }
  debug = async (
    mode?: "count" | "calculation" | "loop" | "shorter" | "replace",
    term?: string,
    step?: number,
  ) => {
    const { run, model, job, analysis, view } = this.state
    if (!run?.steps.length || job || !model.reading) return
    if (view === "lab") this.switchView("guide")
    this.patch({ panel: "debug", editor: false, dialog: null })
    if (!model.agent || run.sampling) return
    if (!mode && analysis?.request?.audit && analysis.status === "complete") return
    const d = run.diagnostics
    mode ??= d?.count?.step != null ? "count" : d?.arithmetic?.step != null ? "calculation" : undefined
    if (!mode) return
    const index =
      step ??
      (mode === "count" ? d?.count?.step : mode === "calculation" ? d?.arithmetic?.step : undefined) ??
      0
    this.focusWord(index)
    await this.investigate("", mode, mode === "replace" ? "step" : "answer", term ? [term] : [])
  }
  replayEdit = (edit: Edit) => {
    if (this.state.job || edit.run_id !== this.state.run?.run_id) return
    this.openTest(edit, false)
    return this.branch()
  }
  recheck = async (prompt: string) => {
    const { analysis, run, job } = this.state
    if (!analysis?.field || !analysis.recommended || analysis.run_id !== run?.run_id || job) return
    const study_id = analysis.field.study_id,
      edit_id = analysis.recommended
    const source = analysis.tests.find((t) => t.edit.edit_id === edit_id)?.edit
    if (!source) return
    this.patch({
      analysis: { ...analysis, recheckProgress: { phase: "original", count: 0 }, recheckMessage: undefined },
    })
    await this.launch("recheck", { prompt, study_id, edit_id }, (p) => {
      const r = this.state.analysis
      if (!r?.field || r.field.study_id !== study_id || r.run_id !== p.run_id) return
      if (p.event === "recheck_progress")
        this.patch({ analysis: { ...r, recheckProgress: { phase: p.phase, count: p.count } } })
      if (p.event === "rechecked") {
        const { event, request_id, job_id, run_id, ...result } = p
        if (result.study_id !== study_id || result.source_edit !== edit_id || result.prompt !== prompt)
          throw new Error("This control belongs to another test.")
        const { edit, edited, original } = result
        if (
          result.status !== "skipped" &&
          (!edit ||
            !edited ||
            edit.a !== original[edit.step] ||
            edit.winner !== edited[edit.step] ||
            !original.slice(0, edit.step).every((v, i) => v === edited[i]) ||
            source.applied.length !== edit.applied.length ||
            !source.applied.every(
              (a, i) =>
                same(a.unit, edit.applied[i].unit) &&
                a.gain === edit.applied[i].gain &&
                edit.applied[i].hits === 1,
            ))
        )
          throw new Error("This replay did not preserve the selected gains or prefix.")
        this.patch({
          analysis: {
            ...r,
            rechecks: [result, ...(r.rechecks ?? [])].slice(0, 6),
            recheckProgress: undefined,
          },
        })
      }
      if (p.event === "done" && p.finish === "stopped")
        this.patch({
          analysis: {
            ...r,
            recheckProgress: undefined,
            recheckMessage: "Check stopped. No partial result was saved.",
          },
        })
    })
  }
  investigate = async (
    question: string,
    mode: AgentMode = "ask",
    scope: "step" | "answer" = "step",
    targets: string[] = [],
    language = "auto",
  ) => {
    const { run, cursor, job, rival, picks } = this.state
    if (!run?.steps.length || job || cursor?.source !== "output") return
    const guide = this.state.view === "guide"
    const index = cursor.index
    const selected = picks.length === 1 ? picks[0] : undefined
    const payload = {
      step: index,
      question,
      mode,
      scope,
      targets,
      ...(guide
        ? { audit: true }
        : {
            rival: run.steps[index].top.slice(1).some((t) => t.id === rival) ? rival : undefined,
            focus: selected,
          }),
      language,
      ...(this.state.model.target_search && ["seek", "replace", "ask"].includes(mode)
        ? { target_limit: this.state.targetGain / 100 }
        : {}),
      ...(this.state.maxGain > 150 && !(this.state.model.target_search && ["seek", "replace"].includes(mode))
        ? { max_gain: this.state.maxGain / 100 }
        : {}),
    }
    const started: Investigation = {
      run_id: run.run_id,
      step: index,
      start: index,
      question,
      mode,
      scope,
      status: "busy",
      stage: "routing",
      tests: [],
      request: payload,
    }
    this.patch({
      dialog: guide ? null : "agent",
      analysis: started,
      agentMode: mode,
      agentAuto: scope === "answer",
    })
    await this.launch("investigate", payload, (packet) => {
      const r = this.state.analysis
      if (!r || r.run_id !== packet.run_id || r.run_id !== this.state.run?.run_id) return
      const next = { ...r, stage: packet.event }
      if (packet.event === "routing") {
        next.mode = packet.mode
        next.language = packet.language
      }
      if (packet.event === "objective") next.goal = packet.goal
      if (packet.event === "located") {
        next.step = packet.step
        next.scanned = packet.scanned
        next.repeated = packet.repeated
        if (r.tests.length)
          next.previous = [
            ...(r.previous ?? []).filter((p) => p.step !== packet.step),
            { step: r.step, tests: r.tests },
          ]
        next.field = undefined
        next.chosen = undefined
        next.method = undefined
        next.behavior = packet.behavior
        next.goal = undefined
        next.tests = []
        next.options = undefined
        next.view = undefined
        next.phases = undefined
        if (packet.step !== this.state.cursor?.index && (guide || this.state.dialog === "agent"))
          this.go({ source: "output", index: packet.step }, { keepAgent: !guide })
      }
      if ("step" in packet && typeof packet.step === "number" && packet.step !== next.step)
        throw new Error("The report step changed. Please retry.")
      if (packet.event === "layers") {
        next.view = packet.view
        next.phases = packet.phases
      }
      if (packet.event === "field") next.field = packet.field
      if (packet.event === "neighbors") next.neighbors = packet.neighbors
      if (packet.event === "proposals") {
        next.options = packet.options
        next.chosen = packet.chosen
        next.method = packet.method
      }
      if (packet.event === "tested") {
        if (
          packet.edit.run_id !== run.run_id ||
          packet.edit.step !== next.step ||
          packet.edit.a !== run.steps[next.step].token_id
        )
          throw new Error("The trial did not match the selected answer.")
        next.tests = [
          ...r.tests,
          {
            edit: packet.edit,
            estimate: packet.estimate,
            measure: packet.measure ?? null,
            reason: packet.reason ?? "",
          },
        ]
      }
      if (packet.event === "auditing") next.auditProgress = [packet.count, packet.total]
      if (packet.event === "verified") {
        next.auditProgress = undefined
        if (packet.audit) {
          const e = next.tests.find((t) => t.edit.edit_id === packet.recommended)?.edit
          const { rows, edit_id } = packet.audit
          if (
            !e ||
            e.edit_id !== edit_id ||
            rows.length !== 2 ** e.applied.length ||
            rows[0]?.winner !== e.a ||
            rows.at(-1)?.winner !== e.winner
          )
            throw new Error("The combinations do not reproduce the original and edited steps.")
          const keys = new Set(rows.map((row) => row.included.join(".")))
          if (
            keys.size !== rows.length ||
            rows.some((row) => {
              if (
                row.included.some(
                  (j, i) =>
                    !Number.isInteger(j) ||
                    j < 0 ||
                    j >= e.applied.length ||
                    (i > 0 && j <= row.included[i - 1]),
                )
              )
                return true
              const subset = row.edit
              if (!subset) return row.included.length < e.applied.length && row.winner !== e.a
              return (
                subset.run_id !== run.run_id ||
                subset.step !== e.step ||
                subset.winner !== row.winner ||
                subset.b !== e.b ||
                subset.applied.length !== row.included.length ||
                subset.applied.some((a, i) => {
                  const original = e.applied[row.included[i]]
                  return (
                    a.hits !== 1 ||
                    a.position !== e.position ||
                    !same(a.unit, original.unit) ||
                    a.gain !== original.gain
                  )
                })
              )
            })
          )
            throw new Error("A switch did not match its recorded test.")
          next.audit = packet.audit
        }
        next.recommended = packet.recommended
        next.preview = packet.preview
        next.effect = packet.effect
        next.control = packet.control
        next.attempts = packet.attempts
      }
      if (packet.event === "done") {
        next.status = packet.finish === "complete" ? "complete" : "stopped"
        next.note = packet.note
        next.analyst = packet.analyst
        next.basis = packet.basis
        next.model_selected = packet.model_selected
      }
      this.patch({ analysis: next })
    })
  }
  recordStudyTest = (id: string, item: { edit: Edit; measure: Measurement | null }, reason: string) => {
    const a = this.state.analysis
    if (a?.field?.study_id !== id || item.edit.step !== a.step || item.edit.run_id !== a.run_id) return
    const trial = { edit: item.edit, measure: item.measure, estimate: null, reason }
    this.patch({ analysis: { ...a, manualTests: [trial, ...(a.manualTests ?? [])].slice(0, 32) } })
  }
  studyRequest = <T>(path: "region" | "edits", study_id: string, payload: object, signal?: AbortSignal) => {
    if (
      !this.state.analysis ||
      this.state.analysis.field?.study_id !== study_id ||
      this.state.analysis.run_id !== this.state.run?.run_id
    )
      throw new Error("The active investigation has changed.")
    return request<T>(path, { ...this.binding(), study_id, ...payload }, signal)
  }
  sweep = async () => {
    const { analysis, run, job } = this.state
    if (
      job ||
      !run ||
      analysis?.run_id !== run.run_id ||
      !analysis?.field ||
      !analysis.recommended ||
      analysis.sweep
    )
      return
    const study_id = analysis.field.study_id,
      edit_id = analysis.recommended
    this.patch({ analysis: { ...analysis, sweepMessage: undefined, sweepProgress: undefined } })
    await this.launch("sweep", { study_id, edit_id }, (packet) => {
      const r = this.state.analysis
      if (!r || r.field?.study_id !== study_id || packet.run_id !== r.run_id) return
      if (packet.event === "sweep_start" || packet.event === "sweep_point") {
        if (packet.study_id !== study_id || packet.source_edit !== edit_id)
          throw new Error("This test belongs to another investigation.")
        if (packet.event === "sweep_start") {
          const { start, end, basis } = packet
          if (start < 0 || start > r.step || end <= r.step || end > run.steps.length)
            throw new Error("Invalid prefix range.")
          this.patch({
            analysis: {
              ...r,
              sweepProgress: { study_id, source_edit: edit_id, start, end, basis, points: [] },
            },
          })
        } else {
          const s = r.sweepProgress,
            p = packet.point
          if (
            !s ||
            p.step !== s.start + s.points.length ||
            p.step >= s.end ||
            run.steps[p.step].token_id !== p.a ||
            p.hits.some((n) => n !== 1)
          )
            throw new Error("This row did not match the recorded prefix.")
          this.patch({ analysis: { ...r, sweepProgress: { ...s, points: [...s.points, p] } } })
        }
      } else if (packet.event === "done") {
        const s = r.sweepProgress
        if (packet.finish === "stopped") {
          this.patch({
            analysis: {
              ...r,
              sweepProgress: undefined,
              sweepMessage: "Stopped. No partial result was saved.",
            },
          })
          return
        }
        if (!s || s.end - s.start !== s.points.length) throw new Error("The sweep ended early.")
        this.patch({ analysis: { ...r, sweep: s, sweepProgress: undefined } })
      }
    })
  }
  retestPoint = async (e: Edit, point: SweepPoint) => {
    const { run, analysis } = this.state
    if (
      !run ||
      !analysis?.sweep ||
      analysis.sweep.source_edit !== e.edit_id ||
      analysis.run_id !== run.run_id ||
      this.state.job
    )
      return
    const changes = e.applied.map((a) => ({ ...a.unit, gain: a.gain }))
    const { edit } = await request<{ edit: Edit }>("edits", {
      ...this.binding(),
      step: point.step,
      rival: point.rival,
      changes,
    })
    if (
      run !== this.state.run ||
      this.state.analysis?.sweep !== analysis.sweep ||
      this.state.dialog !== "agent"
    )
      return
    if (
      edit.run_id !== run.run_id ||
      edit.step !== point.step ||
      edit.a !== point.a ||
      edit.winner !== point.winner ||
      Math.abs(edit.margin_after - point.margin_after) > 1e-4
    )
      throw new Error("This step failed to reproduce.")
    return edit
  }
  follow = async () => {
    const { analysis, run, job } = this.state
    if (
      job ||
      !run ||
      analysis?.run_id !== run.run_id ||
      !analysis?.field ||
      !analysis.recommended ||
      !analysis.preview?.old_timing
    )
      return
    const study_id = analysis.field.study_id,
      edit_id = analysis.recommended
    this.patch({
      analysis: {
        ...analysis,
        followMessage: undefined,
        followProgress: { phase: "check", count: analysis.step, limit: run.limit },
      },
    })
    await this.launch("follow", { study_id, edit_id }, (packet) => {
      const r = this.state.analysis
      if (!r || r.field?.study_id !== study_id || packet.run_id !== r.run_id) return
      if (packet.event === "progress")
        this.patch({
          analysis: {
            ...r,
            followProgress: { phase: packet.phase, count: packet.count, limit: packet.limit },
          },
        })
      if (packet.event === "follow_result") {
        const ids = r.preview?.ids ?? []
        if (
          packet.study_id !== study_id ||
          packet.source_edit !== edit_id ||
          run.steps.some((s, i) => s.token_id !== packet.old_ids[i]) ||
          run.steps.slice(0, r.step).some((s, i) => s.token_id !== packet.new_ids[i]) ||
          ids.some((id, i) => id !== packet.new_ids[i + r.step])
        )
          throw new Error("The longer observation disagrees with the recorded prefixes.")
        this.patch({ analysis: { ...r, follow: packet } })
      }
      if (packet.event === "done")
        this.patch({
          analysis: {
            ...r,
            followProgress: undefined,
            followMessage:
              packet.finish === "stopped" ? "Stopped. Both original windows are unchanged." : undefined,
          },
        })
    })
  }
  transfer = async (prompt: string, previous?: TransferResult) => {
    const { analysis, run, job } = this.state
    if (
      job ||
      !run ||
      analysis?.run_id !== run.run_id ||
      !analysis?.field ||
      !analysis.recommended ||
      !prompt.trim()
    )
      return
    const study_id = analysis.field.study_id,
      edit_id = analysis.recommended
    this.patch({
      analysis: {
        ...analysis,
        transferMessage: undefined,
        transferProgress: { phase: "generate", count: 0, limit: run.limit },
      },
    })
    await this.launch("transfer", { study_id, edit_id, prompt, adapt: !!previous }, (packet) => {
      const r = this.state.analysis
      if (!r || r.field?.study_id !== study_id || packet.run_id !== r.run_id) return
      if (packet.event === "progress")
        this.patch({
          analysis: {
            ...r,
            transferProgress: { phase: packet.phase, count: packet.count, limit: packet.limit },
          },
        })
      if (packet.event === "transfer_result") {
        if (packet.study_id !== study_id || packet.source_edit !== edit_id || packet.prompt !== prompt)
          throw new Error("This result came from a different experiment.")
        if (previous) {
          const fixed = previous.result?.edit,
            next = packet.result?.edit,
            local = packet.local
          const differs = (a: number[], b: number[]) => a.length !== b.length || a.some((v, i) => v !== b[i])
          if (
            !r.transfers?.includes(previous) ||
            !fixed ||
            !next ||
            !local ||
            differs(previous.prompt_ids, packet.prompt_ids) ||
            differs(previous.output_ids, packet.output_ids) ||
            next.step !== fixed.step ||
            next.winner !== fixed.winner ||
            next.a !== fixed.a ||
            next.b !== fixed.b ||
            Math.abs(next.margin_after - fixed.margin_after) > 1e-4 ||
            local.step !== next.step ||
            (local.edit &&
              (local.edit.step !== fixed.step ||
                local.edit.a !== fixed.a ||
                local.edit.b !== fixed.b ||
                local.edit.run_id !== next.run_id))
          )
            throw new Error("The fresh run did not reproduce the fixed test. Keeping the earlier result.")
          this.patch({
            analysis: { ...r, transfers: r.transfers.map((item) => (item === previous ? packet : item)) },
          })
        } else this.patch({ analysis: { ...r, transfers: [packet, ...(r.transfers ?? [])].slice(0, 6) } })
      }
      if (packet.event === "done")
        this.patch({
          analysis: {
            ...r,
            transferProgress: undefined,
            transferMessage:
              packet.finish === "stopped" ? "Stopped. The original answer is unchanged." : undefined,
          },
        })
    })
  }
  greedy = () => {
    const { run } = this.state
    if (!run || this.task) return
    this.patch({
      text: run.prompt.text,
      mode: run.prompt.mode,
      length: run.auto ? 0 : run.limit,
      sampling: undefined,
    })
    return this.generate()
  }
  retry = () => {
    const run = this.state.run
    if (run)
      this.patch({
        text: run.prompt.text,
        mode: run.prompt.mode,
        length: run.auto ? 0 : run.limit,
        sampling: run.sampling,
      })
    return this.generate()
  }

  private read(wait = 65) {
    const { cursor, run, job, playing, filter, picks, focusIndex } = this.state
    if (!run || !cursor || job || playing || this.state.view === "guide") return
    const page = ++this.page
    clearTimeout(this.lookup)
    this.pending?.abort()
    const abort = (this.pending = new AbortController())
    this.patch({ reading: true })
    this.lookup = setTimeout(async () => {
      try {
        const inspection = await request<Inspection>(
          "inspect",
          {
            ...this.binding(),
            ...cursor,
            ...filter,
            limit: pageSize,
            focus: picks.length ? coordinates(picks[focusIndex]) : null,
          },
          abort.signal,
        )
        if (page !== this.page || cursor !== this.state.cursor) return
        if (inspection.index !== cursor.index || inspection.source !== cursor.source)
          throw new Error("The activation belongs to another step.")
        const selected = inspection.focus ?? inspection.items[0]
        const pickedRows = { ...this.state.pickedRows }
        if (selected) pickedRows[unitKey(selected)] = selected
        for (const u of inspection.items) if (picks.some((p) => same(p, u))) pickedRows[unitKey(u)] = u
        this.patch({
          inspection,
          selected,
          pickedRows,
          focusIndex: inspection.focus ? focusIndex : 0,
          reading: false,
          picks: inspection.focus ? picks : selected ? [coordinates(selected)] : [],
        })
      } catch (e) {
        if (page !== this.page) return
        this.patch({ reading: false })
        this.fail(e)
      }
    }, wait)
  }
  go = (
    cursor: Cursor,
    opts: {
      first?: boolean
      focus?: Unit
      replay?: boolean
      sheet?: boolean
      keepFilters?: boolean
      keepAgent?: boolean
    } = {},
  ) => {
    const { run, trace, job, filter } = this.state
    if (!run || ((job === "runs" || job === "branches") && !opts.first)) return
    const step = cursor.source === "output" ? run.steps[cursor.index] : undefined
    if (cursor.source === "output" ? !step : run.prompt.ids[cursor.index] === undefined) return
    this.invalidate()
    const focus = opts.focus ?? (step ? trace?.unit : undefined)
    this.patch({
      cursor,
      editor: false,
      inspection: undefined,
      reading: false,
      selected: undefined,
      doses: undefined,
      pickedRows: {},
      pickedEvidence: {},
      focusIndex: 0,
      previousEdit: undefined,
      picks: focus ? [coordinates(focus)] : [],
      gain: 1,
      rival: step?.top[1].id,
      edit: undefined,
      branch: undefined,
      comparing: false,
      testing: false,
      playing: false,
      filter: opts.keepFilters ? { ...filter, offset: 0 } : defaults(),
      replay: !!opts.replay,
      rewound: !opts.first,
      sheet: opts.sheet ?? this.state.sheet,
      dialog: opts.keepAgent ? "agent" : null,
      ...(cursor.source === "input" ? { showLayers: true, resultsOpen: false } : {}),
    })
    this.read()
  }
  step = (index: number, sheet?: boolean) =>
    this.go({ source: "output", index }, { sheet, keepFilters: true })
  move = (offset: number) => {
    const { cursor, run, replay } = this.state
    if (!run?.steps.length) return
    const index = cursor?.source === "output" ? cursor.index + offset : 0
    this.go(
      { source: "output", index: Math.min(run.steps.length - 1, Math.max(0, index)) },
      { replay, keepFilters: true },
    )
  }
  applyFilter = (changes: Partial<Filter>) => {
    const filter = { ...this.state.filter, offset: 0, ...changes }
    const sites = this.state.model.sites?.filter(
      (s) =>
        (filter.layer === null || s.layer === filter.layer) &&
        (!filter.kind || s.kind === filter.kind || (filter.kind === "attention" && s.kind !== "mlp")),
    )
    if (sites?.length && filter.channel !== null) {
      const limit = Math.max(...sites.map((s) => s.width))
      if (filter.channel < 0 || filter.channel >= limit) {
        this.patch({ error: "Use a channel ID from 0 to " + (limit - 1) + " for this selection." })
        return
      }
    }
    this.patch({ filter, error: "" })
    this.read(0)
  }
  private abandonTest() {
    this.edits++
    this.patch({
      edit: undefined,
      previousEdit: undefined,
      branch: undefined,
      testing: false,
      comparing: false,
      gain: 1,
    })
  }
  focusPick = (index: number) => {
    const { picks, pickedRows, focusIndex, reading } = this.state
    if (!picks[index] || index === focusIndex) return
    const selected = pickedRows[unitKey(picks[index])]
    this.patch({ focusIndex: index, selected })
    if (!selected || reading) this.read(0)
  }
  choose = (row: Row, add = false) => {
    const group = this.state.picks
    const inside = group.findIndex((u) => same(u, row))
    if (inside !== -1) return this.focusPick(inside)
    if (group.length > 1) add = true
    if (add && group.length >= 4) return
    this.abandonTest()
    const pickedRows = { ...this.state.pickedRows, [unitKey(row)]: row }
    if (!add || group.length === 0) {
      this.patch({
        picks: [coordinates(row)],
        pickedRows: { [unitKey(row)]: row },
        focusIndex: 0,
        selected: row,
        doses: undefined,
      })
    } else {
      this.patch({
        picks: [...group, coordinates(row)],
        pickedRows,
        selected: row,
        focusIndex: group.length,
        doses: this.state.doses?.concat("100"),
      })
    }
    if (this.state.reading) this.read(0)
  }
  keepOnly = () => {
    const { picks, pickedRows, focusIndex, doses, reading, branch, job } = this.state
    const unit = picks[focusIndex]
    if (picks.length <= 1 || !unit || branch || job) return
    this.abandonTest()
    const selected = pickedRows[unitKey(unit)]
    this.patch({ picks: [unit], doses: doses ? [doses[focusIndex]] : undefined, focusIndex: 0, selected })
    if (!selected || reading) this.read(0)
  }
  removeUnit = (i: number) => {
    const { picks, pickedRows, focusIndex, doses, reading, branch, job } = this.state
    if (picks.length <= 1 || !picks[i] || branch || job) return
    const remaining = picks.filter((_, j) => j !== i)
    const focus = Math.min(focusIndex - Number(i < focusIndex), remaining.length - 1)
    const selected = pickedRows[unitKey(remaining[focus])]
    this.abandonTest()
    this.patch({
      doses: doses?.filter((_, j) => j !== i),
      picks: remaining,
      focusIndex: focus,
      selected,
    })
    if (!selected || reading) this.read(0)
  }
  rival = (id: number) => {
    if (id === this.state.rival) return
    const rerun = !!this.state.edit
    const gain = this.state.edit?.applied.map((a) => a.gain) ?? this.state.gain
    this.abandonTest()
    this.patch({ rival: id })
    if (rerun) void this.test(gain)
  }
  setDose = (index: number, value: string) => {
    const doses = this.state.picks.map((_, i) => (i === index ? value : (this.state.doses?.[i] ?? "100")))
    this.edits++
    this.patch({
      doses,
      error: "",
      previousEdit: this.state.edit ?? this.state.previousEdit,
      edit: undefined,
      testing: false,
      comparing: false,
    })
  }
  test = async (dose: number | number[], keepTyped = false) => {
    const { cursor, run, picks, rival, job, playing } = this.state
    if (
      !run ||
      run.sampling ||
      cursor?.source !== "output" ||
      !picks.length ||
      job ||
      playing ||
      this.state.branch
    )
      return
    const gains = Array.isArray(dose) ? dose : picks.map(() => dose)
    if (
      gains.length !== picks.length ||
      gains.some((x) => !Number.isFinite(x) || x < 0 || x > (this.state.model.max_gain ?? 1.5))
    )
      return
    const sequence = ++this.edits
    this.patch({
      doses: keepTyped ? this.state.doses : gains.map((g) => String(+(100 * g).toFixed(5))),
      gain: gains[0],
      testing: true,
      comparing: false,
      branch: undefined,
      error: "",
      replay: false,
      previousEdit: this.state.edit ?? this.state.previousEdit,
      edit: undefined,
    })
    try {
      const data = await request<{ edit: Edit }>("edits", {
        ...this.binding(),
        step: cursor.index,
        rival,
        changes: picks.map((u, i) => ({ ...coordinates(u), gain: gains[i] })),
      })
      if (sequence !== this.edits || cursor !== this.state.cursor) return
      if (
        data.edit.step !== cursor.index ||
        data.edit.b !== rival ||
        data.edit.a !== run.steps[cursor.index].token_id ||
        data.edit.run_id !== run.run_id ||
        data.edit.applied.length !== picks.length ||
        data.edit.applied.some((x, i) => !same(x.unit, picks[i]) || Math.abs(x.gain - gains[i]) > 1e-8)
      )
        throw new Error("The test does not match this decision. Retry.")
      this.patch({ edit: data.edit, previousEdit: undefined, testing: false })
    } catch (e) {
      if (sequence !== this.edits) return
      this.patch({ testing: false, gain: 1 })
      this.fail(e)
    }
  }
  openTrial = async (p: PairResult, trial: Trial) => {
    if (this.state.job) return
    this.patch({
      text: p.request.first,
      view: "lab",
      mode: p.request.mode,
      length: p.window,
      sampling: undefined,
      dialog: null,
    })
    const task = this.generate()
    if (!task) return
    const session = this.session
    await task
    const { run } = this.state
    if (session !== this.session || !run || run.finish === "stopped" || run.finish === "error") return
    const source = p.sides[0],
      previous = trial.edit
    if (
      !sameIds(run.prompt.ids, source.prompt_ids) ||
      !sameIds(
        run.steps.map((s) => s.token_id),
        source.ids,
      ) ||
      run.finish !== source.finish
    ) {
      this.patch({ error: "The new answer differs from prompt A. The edit was skipped." })
      return
    }
    const units = previous.applied
    this.go({ source: "output", index: p.step }, { focus: units[0].unit, sheet: true })
    this.patch({
      pairRecord: p,
      rival: previous.b,
      picks: units.map((x) => x.unit),
      pickedEvidence: Object.fromEntries(units.map((x) => [unitKey(x.unit), x])),
      maxGain: Math.max(this.state.maxGain, Math.ceil(100 * p.request.ceiling)),
      showLayers: false,
      resultsOpen: true,
    })
    this.read(0)
    const mark = this.navigation
    const test = this.test(units.map((x) => x.gain))
    const pending = this.edits
    await test
    if (session !== this.session || mark !== this.navigation || pending !== this.edits) return
    const measured = this.state.edit
    if (!measured) return
    if (
      measured.winner !== previous.winner ||
      Math.abs(measured.margin_after - previous.margin_after) > 1e-4
    ) {
      this.patch({ error: "This retest differs from the pair experiment. Lab shows the new measurement." })
      return
    }
    this.openTest(measured)
  }
  openTest = (edit: Edit, show = true, branch?: Branch) => {
    if (edit.run_id !== this.state.run?.run_id || ["runs", "branches"].includes(this.state.job ?? "")) return
    this.go({ source: "output", index: edit.step }, { focus: edit.applied[0].unit, sheet: show })
    this.patch({
      edit,
      branch,
      focusIndex: branch?.focusIndex ?? 0,
      rival: edit.b,
      picks: edit.applied.map((a) => a.unit),
      pickedEvidence: Object.fromEntries(edit.applied.map((a) => [unitKey(a.unit), a])),
      gain: edit.applied[0].gain,
      maxGain: Math.max(this.state.maxGain, ...edit.applied.map((a) => Math.ceil(100 * a.gain - 1e-8))),
      doses: edit.applied.map((a) => String(+(100 * a.gain).toFixed(5))),
      showLayers: false,
      resultsOpen: !branch,
      dialog: null,
    })
    this.read(0)
  }
  resumeEdit = (show = true) => {
    const { branch, job, edit, cursor, run } = this.state
    if (!branch || job || run?.run_id !== branch.edit.run_id) return
    if (edit?.edit_id !== branch.edit.edit_id || cursor?.source !== "output" || cursor.index !== edit.step) {
      this.openTest(branch.edit, show)
    }
    // Leave the immutable branch in history. Keep the live editor, including unrounded gains.
    this.patch({
      branch: undefined,
      comparing: false,
      resultsOpen: false,
      showLayers: false,
      sheet: show,
      dialog: null,
      rewound: true,
      replay: false,
    })
  }
  original = () => {
    if (this.state.branch && this.state.view === "lab") return this.resumeEdit(false)
    const { cursor, run } = this.state
    if (!run) return
    this.go(cursor ?? { source: "output", index: 0 }, { sheet: false })
    this.patch({ resultsOpen: false, showLayers: false, rewound: false })
  }
  branch = () => {
    const { edit, run, job } = this.state
    if (!edit || !run || job) return
    this.patch({ showLayers: false, resultsOpen: false, branch: undefined, replay: false })
    return this.launch("branches", { edit_id: edit.edit_id }, (p) => {
      if (p.edit_id !== edit.edit_id) throw new Error("The branch is linked to another test.")
      if (p.event === "branch") {
        this.patch({
          branch: {
            branch_id: p.branch_id,
            focusIndex: this.state.focusIndex,
            edit,
            finish: "running",
            groups: run.groups.filter((g) => g.end <= edit.step),
            ids: run.steps.slice(0, edit.step).map((s) => s.token_id),
            common: edit.step,
          },
        })
      }
      const current = this.state.branch
      if (!current || current.branch_id !== p.branch_id) return
      if (p.event === "token") {
        if (p.index !== current.ids.length || (p.index === edit.step && p.token_id !== edit.winner))
          throw new Error("Branch token IDs failed verification.")
        this.patch({
          branch: { ...current, groups: p.groups, common: p.common, ids: [...current.ids, p.token_id] },
        })
      } else if (p.event === "done") {
        const branch = {
          ...current,
          finish: p.finish as Finish,
          groups: p.groups,
          common: p.common,
          ids: p.ids,
          timing: p.timing,
        }
        if (p.ids.length <= edit.step) this.patch({ branch: undefined })
        else this.patch({ branch, branches: [...this.state.branches.slice(-23), branch] })
      }
    })
  }

  pin = async (unit: Unit) => {
    const { run, job } = this.state
    if (!run?.steps.length || job) return
    const attempt = ++this.pinRequest
    if (same(this.state.trace?.unit, unit) || same(this.state.pinning, unit)) {
      this.patch({ trace: undefined, pinning: undefined })
      return
    }
    this.patch({ trace: undefined, pinning: coordinates(unit), error: "" })
    try {
      const trace = await request<Trace>("trace", { ...this.binding(), unit: coordinates(unit) })
      if (attempt !== this.pinRequest) return
      if (
        !trace.valid ||
        trace.start_position !== run.prompt.ids.length - 1 ||
        trace.values.length !== run.steps.length ||
        !same(trace.unit, unit)
      )
        throw new Error("The trace does not match this answer.")
      this.patch({ trace, pinning: undefined })
    } catch (e) {
      if (attempt !== this.pinRequest) return
      this.patch({ pinning: undefined })
      this.fail(e)
    }
  }
  peak = () => {
    const trace = this.state.trace
    if (trace) this.go({ source: "output", index: trace.peak }, { focus: trace.unit, sheet: true })
  }
  replay = () => {
    const { run, job, cursor, replay, playing, speed } = this.state
    if (!run?.steps.length || job) return
    if (playing) {
      clearInterval(this.timer)
      this.patch({ playing: false })
      this.read()
      return
    }
    const index =
      replay && cursor?.source === "output" && cursor.index + 1 < run.steps.length ? cursor.index : 0
    this.go({ source: "output", index }, { replay: true, sheet: false })
    clearTimeout(this.lookup)
    this.patch({ playing: true, reading: false, showLayers: false, resultsOpen: false })
    this.timer = setInterval(() => {
      const next = this.state.cursor!.index + 1
      if (next >= run.steps.length) {
        clearInterval(this.timer)
        this.patch({ playing: false })
        this.read(0)
      } else this.patch({ cursor: { source: "output", index: next }, rival: run.steps[next].top[1].id })
    }, 1000 / speed)
  }
  changeSpeed = (speed: number) => {
    const wasPlaying = this.state.playing
    if (wasPlaying) this.replay()
    this.patch({ speed })
    if (wasPlaying) this.replay()
  }
  find = (options = this.state.options) => {
    const { run, job } = this.state
    if (!run?.steps.length || job) return
    this.invalidate()
    const mark = this.navigation
    this.abandonTest()
    this.patch({
      search: { options, plan: [], tests: [], finish: "running" },
      options,
      playing: false,
      replay: false,
      showLayers: false,
      reading: false,
      resultsOpen: true,
      editor: false,
    })
    return this.launch("search", options, (p) => {
      const search = this.state.search!
      if (p.event === "plan") this.patch({ search: { ...search, plan: p.positions } })
      if (p.event === "checking") this.patch({ search: { ...search, checking: p.step } })
      if (p.event === "tested") {
        this.patch({
          search: { ...search, tests: [...search.tests, { edit: p.edit, estimate: p.estimate }] },
        })
      }
      if (p.event === "done") {
        this.patch({
          search: {
            ...search,
            finish: p.finish === "stopped" ? "stopped" : "complete",
            recommended: p.recommended,
            checking: undefined,
          },
        })
        const best = search.tests.find((t) => t.edit.edit_id === p.recommended)?.edit
        if (best && this.navigation === mark && p.finish === "complete") this.openTest(best, false)
      }
    })
  }
  download = async (includeStudy = false, includeReading = false, lenses?: LensResult) => {
    const { run, edit, branch, analysis, story, inspectInput, other, contrast } = this.state
    if (!run) return
    this.patch({ exporting: true, error: "" })
    try {
      const data = await request<Record<string, unknown>>("export", {
        ...this.binding(),
        edit_id: lenses ? lenses.steer?.edit_id : edit?.edit_id,
        branch_id: lenses ? undefined : branch?.branch_id,
        include_prompt: true,
      })
      if (this.state.run !== run) return
      if (lenses) {
        if (lenses.run_id !== run.run_id) throw new Error("Select this answer again.")
        data.lenses = lenses
      }
      if (includeStudy && analysis?.run_id === run.run_id && analysis.status === "complete")
        data.investigation = analysis
      if ((includeStudy || includeReading) && run.diagnostics && this.state.model.reading)
        data.independent_checks = run.diagnostics
      if (includeReading && story?.run_id === run.run_id && story.status === "complete") {
        const inspection = inspectInput
          ? { index: inspectInput.index, units: inspectInput.units, layers: inspectInput.layers }
          : undefined
        data.reading = {
          report: story,
          inspection,
          comparison: other?.status === "complete" ? other : undefined,
          contrast: contrast?.status === "complete" ? contrast : undefined,
        }
      }
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }))
      const a = document.createElement("a")
      a.href = url
      a.download = "neural-" + run.run_id.slice(0, 8) + (edit ? "-t" + edit.step : "") + ".json"
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 10000)
    } catch (err) {
      if (this.state.run === run) this.fail(err)
    } finally {
      if (this.state.run === run) this.patch({ exporting: false, dialog: null })
    }
  }
}

export const studio = new Studio()
export const useStudio = () => useSyncExternalStore(studio.subscribe, studio.snapshot)
export function useStep() {
  const { cursor, run } = useStudio()
  return cursor?.source === "output" ? run?.steps[cursor.index] : undefined
}
