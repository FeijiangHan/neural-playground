import { useState } from "react"
import { ChevronDown, Fingerprint, ListTree } from "lucide-react"
import { num, signed, tag, tokenText, typeName } from "./format"
import { studio, useStep, useStudio } from "./studio"

export function Evidence() {
  const { cursor, run, inspection, selected, edit, trace } = useStudio()
  const step = useStep()
  const [open, show] = useState(false)
  if (!cursor || !run) return null
  const position = step?.position ?? cursor.index
  return (
    <section className="evidence">
      <button className="evidence-switch" aria-expanded={open} onClick={() => show(!open)}>
        <Fingerprint size={17} /> Inspector <ChevronDown size={16} />
      </button>
      {open && (
        <div className="proof">
          <button className="subtle" onClick={() => studio.patch({ dialog: "tokens" })}>
            <ListTree /> Select exact token
          </button>
          <dl>
            <dt>{step ? "Output step t" : "Input index"}</dt>
            <dd>{cursor.index}</dd>
            <dt>Absolute position</dt>
            <dd>{position}</dd>
            <dt>Prefix length</dt>
            <dd>{position + 1} IDs</dd>
            <dt>{step ? "Next ID" : "Read ID"}</dt>
            <dd>{step?.token_id ?? run.prompt.ids[cursor.index]}</dd>
            {step && (
              <>
                <dt>Replay error</dt>
                <dd>{(edit?.replay_error ?? inspection?.replay_error)?.toExponential(2) ?? "Pending"}</dd>
                <dt>Probability sum</dt>
                <dd>{step.probability_sum.toFixed(8)}</dd>
              </>
            )}
          </dl>
          {step && (
            <p className="note">
              The input ends at position {position}. The next token and all later words are excluded. Replay
              error is the largest absolute logit difference among the displayed candidates.
            </p>
          )}
          {step && (
            <div className="evidence-table">
              <strong>{edit ? "Original and tested logits" : "Original logits"}</strong>
              <table>
                <thead>
                  <tr>
                    <th>Token</th>
                    <th>ID</th>
                    <th>Original</th>
                    {edit && <th>Edited</th>}
                  </tr>
                </thead>
                <tbody>
                  {(edit?.before ?? step.top).map((t) => (
                    <tr key={t.id}>
                      <td>{tokenText(t)}</td>
                      <td>{t.id}</td>
                      <td>{num(t.logit, 5)}</td>
                      {edit && <td>{num(edit.after.find((x) => x.id === t.id)!.logit, 5)}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {edit && (
            <>
              <dl>
                <dt>Fixed IDs a / b</dt>
                <dd>
                  {edit.a} / {edit.b}
                </dd>
                <dt>New top ID</dt>
                <dd>{edit.winner}</dd>
                <dt>Lead before</dt>
                <dd>{signed(edit.margin_before, 6)}</dd>
                <dt>Lead after</dt>
                <dd>{signed(edit.margin_after, 6)}</dd>
                <dt>Δ lead</dt>
                <dd>{signed(edit.delta_margin, 6)}</dd>
                <dt>Max |Δ logit|</dt>
                <dd>{num(edit.max_logit_change, 6)}</dd>
                <dt>New prob. sum</dt>
                <dd>{edit.probability_sum.toFixed(8)}</dd>
              </dl>
              {edit.applied.map((a, i) => (
                <div key={i} className="evidence-record">
                  <b>{tag(a.unit)}</b>
                  <code>{a.path}</code>
                  <dl>
                    <dt>Shape</dt>
                    <dd>[{a.shape.join(", ")}]</dd>
                    <dt>Tensor index</dt>
                    <dd>
                      [0, {a.position}, {a.unit.channel}]
                    </dd>
                    <dt>Original</dt>
                    <dd>{signed(a.baseline_value, 6)}</dd>
                    <dt>Hook input</dt>
                    <dd>{signed(a.hook_input, 6)}</dd>
                    <dt>Applied</dt>
                    <dd>
                      × {a.gain} → {signed(a.value, 6)}
                    </dd>
                    <dt>Hook hits</dt>
                    <dd>{a.hits}</dd>
                  </dl>
                </div>
              ))}
              {edit.applied.length > 1 && (
                <p className="note">
                  An earlier change can affect later hook inputs. Each gain multiplies the actual input in
                  this joint pass.
                </p>
              )}
            </>
          )}
          {selected && (
            <div className="evidence-record">
              <b>
                {typeName[selected.kind]} · {selected.channel}
              </b>
              <code>{selected.path}</code>
              <dl>
                <dt>Signed activation</dt>
                <dd>{signed(selected.activation, 6)}</dd>
                <dt>Absolute rank</dt>
                <dd>
                  {selected.rank} / {selected.width}
                </dd>
                <dt>Column norm</dt>
                <dd>{num(selected.norm, 5)}</dd>
                <dt>Estimated write size</dt>
                <dd>{num(selected.write, 5)}</dd>
              </dl>
              <p className="note">
                Rank compares magnitudes within this layer and projection. The write estimate measures
                magnitude before the residual addition.
              </p>
            </div>
          )}
          {trace && (
            <div className="evidence-record">
              <b>Pinned · {tag(trace.unit)}</b>
              <p className="note">
                {trace.method} · Peak at step {trace.peak}. Each spot check allows an error of{" "}
                {trace.tolerance} × (1 + |reference|).
              </p>
              <table>
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Reference</th>
                    <th>Pass error</th>
                  </tr>
                </thead>
                <tbody>
                  {trace.checks.map((c) => (
                    <tr key={c.step}>
                      <td>{c.step}</td>
                      <td>{signed(c.single, 6)}</td>
                      <td>{c.error.toExponential(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
