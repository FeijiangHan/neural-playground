import { studio, useStudio } from "./studio"
import { useState } from "react"

export function GainLimit({ disabled = false, target = false }: { disabled?: boolean; target?: boolean }) {
  const { maxGain, targetGain, model, job } = useStudio()
  const search = target && !!model.target_search
  const [draft, set] = useState<string>()
  if (!model.max_gain) return null
  const cap = Math.round(model.max_gain * 100)
  const invalid = draft !== undefined && (!Number.isInteger(+draft) || +draft < 150 || +draft > cap)
  return (
    <div className="gain-limit">
      <label>
        {search ? "Search ceiling" : "Max gain"}{" "}
        <input
          type="number"
          aria-label="Maximum gain percent"
          required
          inputMode="numeric"
          min={150}
          max={cap}
          step={1}
          disabled={disabled || !!job}
          value={draft ?? (search ? targetGain : maxGain)}
          onChange={(e) => {
            set(e.target.value)
            if (e.target.value && e.target.validity.valid)
              studio.patch(
                search ? { targetGain: e.target.valueAsNumber } : { maxGain: e.target.valueAsNumber },
              )
          }}
          onBlur={() => {
            if (!invalid) set(undefined)
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault()
              e.currentTarget.blur()
            }
          }}
        />
        %
      </label>
      {invalid ? (
        <small role="alert">150–{cap}%</small>
      ) : search ? (
        <small>Starts with small edits. High gains can change unrelated words.</small>
      ) : target ? (
        <small role="status">Basic search only. Restart the model server to enable adaptive targeting.</small>
      ) : maxGain > 150 ? (
        <small>Large gains can distort output.</small>
      ) : null}
    </div>
  )
}
