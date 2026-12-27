import { chosen } from "./types"
import { useEffect, useState } from "react"
import { Check, ChevronLeft, ChevronRight, LoaderCircle, Plus, X } from "lucide-react"
import { pageSize, studio, useStudio } from "./studio"
import { activationLabel } from "./research"
import { num, same, short, signed, tag, titles, typeName, unitKey } from "./format"
import type { Filter, Kind, Row, Track } from "./types"

function TrackPair({ tracks, layer, max }: { tracks: Track[]; layer: number; max: number[] }) {
  const { filter, selected } = useStudio()
  return (
    <div className={"track-pair" + (filter.layer === layer ? " active" : "")}>
      <div className="track-bars">
        {tracks.map((t, j) => {
          const name = "L" + layer + " " + typeName[t.kind] + " · RMS " + num(t.rms)
          const on = filter.layer === layer && filter.kind === t.kind
          return (
            <button
              key={t.kind}
              className={t.kind === "mlp" ? "mlp" : "ov"}
              aria-label={name}
              title={name}
              aria-pressed={on}
              onClick={() =>
                studio.applyFilter({ layer: on ? null : layer, kind: on ? null : t.kind, channel: null })
              }
            >
              <i style={{ height: (100 * t.rms) / (max[j] || 1) + "%" }} />
            </button>
          )
        })}
      </div>
      <button
        className={"track-num" + (selected?.layer === layer ? " hit" : "")}
        title={"Browse layer " + layer}
        onClick={() =>
          studio.applyFilter({ layer: filter.layer === layer ? null : layer, kind: null, channel: null })
        }
      >
        {layer}
      </button>
    </div>
  )
}

function UnitRow({ row }: { row: Row }) {
  const { picks, cursor } = useStudio()
  const picked = picks.some((u) => same(u, row))
  return (
    <div className={"unit-row" + (picked ? " chosen" : "")}>
      <button
        className="pick"
        disabled={!picked && picks.length >= 4}
        title={
          picked
            ? "Focus this unit"
            : picks.length === 4
              ? "Remove a unit to make room"
              : picks.length > 1
                ? "Add to this group"
                : "Select this unit"
        }
        aria-pressed={picked}
        onClick={() => {
          studio.choose(row)
          studio.patch({ sheet: true })
        }}
        aria-label={"Select " + tag(row)}
      >
        <span>
          <b>L{row.layer}</b>
          <span className={"kind " + row.kind}>{titles[row.kind]}</span>
          <strong>{row.channel}</strong>
        </span>
        <span className="mono">{signed(row.activation)}</span>
        <span className="mono">{num(row.write)}</span>
        {row.label && (
          <span className="row-caption" title={activationLabel(row.label)}>
            <i>{row.label.pole < 0 ? "−" : "+"}</i>{" "}
            {activationLabel(row.label) || "No activation label for this sign"}
          </span>
        )}
      </button>
      <button
        className="icon add"
        title={picked ? "Focus this unit" : "Add to group"}
        aria-label={(picked ? "Selected " : "Add ") + tag(row)}
        disabled={
          !!studio.state.run?.sampling ||
          cursor?.source === "input" ||
          (picked ? picks.length === 1 : picks.length === 4)
        }
        onClick={() => studio.choose(row, true)}
      >
        {picked ? <Check /> : <Plus />}
      </button>
    </div>
  )
}

export function Layers() {
  const { model, inspection: data, cursor, filter, reading, run } = useStudio()
  const [value, set] = useState(filter.channel?.toString() ?? "")
  useEffect(() => set(filter.channel?.toString() ?? ""), [filter.channel])
  const layerList = [...new Set(model.sites?.map((t) => t.layer))]
  const mapping = layerList.map((l) =>
    (data?.tracks ?? [])
      .filter((t) => t.layer === l)
      .sort((a, b) => Number(b.kind === "mlp") - Number(a.kind === "mlp")),
  )
  const max = [0, 1].map((j) => Math.max(0, ...mapping.map((t) => t[j]?.rms ?? 0)))
  const selectedKind = (k: Kind) => model.sites?.some((s) => s.layer === filter.layer && s.kind === k)
  const detail = data?.tracks.find((t) => t.layer === filter.layer && t.kind === filter.kind)
  const current = run && cursor?.source === "output" ? chosen(run.steps[cursor.index]) : undefined
  const apply = () => {
    const n = Number(value)
    if (value !== "" && (!Number.isInteger(n) || n < 0 || n > 8191))
      return studio.patch({ error: "Use a channel ID between 0 and 8,191." })
    studio.applyFilter({ channel: value === "" ? null : n })
  }
  return (
    <section className="layers" aria-label="Model view">
      <div className="panel-heading">
        <div>
          <strong>Layer activity</strong>
          {model.atlas && (
            <button type="button" className="link" onClick={() => studio.library()}>
              Search labels
            </button>
          )}
          <span className="hint">
            {current ? "Before “" + short(current) + "”" : "Reading input"} · {cursor?.index}
          </span>
        </div>
        {reading && <LoaderCircle className="spin" />}
        <button
          className="icon"
          aria-label="Close model view"
          onClick={() => studio.patch({ showLayers: false })}
        >
          <X />
        </button>
      </div>
      <div className="legends">
        <span>
          <i className="mlp-dot" /> MLP
        </span>
        <span>
          <i className="ov-dot" /> Attention OV
        </span>
        <span className="hint">RMS · each type scaled to its peak</span>
      </div>
      {data && (
        <div className="track-scroll">
          <div className="tracks">
            {mapping.map((tracks, l) => (
              <TrackPair key={l} layer={layerList[l]} tracks={tracks} max={max} />
            ))}
          </div>
        </div>
      )}
      {detail && (
        <div className="measured-track" role="status">
          L{detail.layer} · {typeName[detail.kind]} · RMS {num(detail.rms, 4)} · Max |x|{" "}
          {num(detail.max_abs, 4)}
        </div>
      )}
      <div className="filters">
        <select
          aria-label="Layer"
          value={filter.layer ?? ""}
          onChange={(e) => {
            const layer = e.target.value === "" ? null : Number(e.target.value)
            const kind =
              filter.kind &&
              filter.kind !== "attention" &&
              layer !== null &&
              !model.sites?.find((s) => s.layer === layer && s.kind === filter.kind)
                ? null
                : filter.kind
            studio.applyFilter({ layer, kind, channel: null })
          }}
        >
          <option value="">All layers</option>
          {layerList.map((l) => (
            <option key={l} value={l}>
              L{l}
            </option>
          ))}
        </select>
        <select
          aria-label="Unit type"
          value={filter.kind ?? ""}
          onChange={(e) =>
            studio.applyFilter({ kind: (e.target.value || null) as Filter["kind"], channel: null })
          }
        >
          <option value="">All types</option>
          <option value="mlp">MLP</option>
          <option value="attention">Attention OV</option>
          {(["full", "linear"] as const).map((k) => (
            <option key={k} value={k} disabled={filter.layer !== null && !selectedKind(k)}>
              {titles[k]}
            </option>
          ))}
        </select>
        <input
          type="number"
          min="0"
          max="8191"
          placeholder="Unit ID"
          aria-label="Unit ID"
          value={value}
          inputMode="numeric"
          onChange={(e) => set(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") apply()
          }}
          onBlur={() => {
            if (value !== (filter.channel?.toString() ?? "")) apply()
          }}
        />
        <button
          className="link"
          onClick={() => {
            set("")
            studio.applyFilter({ kind: null, layer: null, channel: null })
          }}
        >
          Reset
        </button>
      </div>
      {data && (
        <div className={"browser" + (reading ? " filtering" : "")} aria-busy={reading}>
          <div className="column-head">
            <span>Layer · Type · ID</span>
            <span>Active</span>
            <span>Est. write</span>
            <span />
          </div>
          {data.items.map((u) => (
            <UnitRow key={unitKey(u)} row={u} />
          ))}
          <div className="paging">
            <span>
              {data.offset + 1}–{data.offset + data.items.length} of {data.total.toLocaleString("en-US")}
            </span>
            <button
              className="icon"
              disabled={data.offset === 0 || reading}
              aria-label="Previous units"
              onClick={() => studio.applyFilter({ offset: Math.max(0, data.offset - pageSize) })}
            >
              <ChevronLeft />
            </button>
            <button
              className="icon"
              disabled={data.offset + data.items.length >= data.total || reading}
              aria-label="More units"
              onClick={() => studio.applyFilter({ offset: data.offset + pageSize })}
            >
              <ChevronRight />
            </button>
          </div>
        </div>
      )}
      <p className="note">
        Estimated write size ranks units by absolute activation × output column norm. Only a test measures the
        effect on the prediction.
      </p>
    </section>
  )
}
