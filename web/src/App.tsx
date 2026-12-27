import { useEffect } from "react"
import { CircleAlert, X } from "lucide-react"
import { Header, Composer } from "./Composer"
import { Reader } from "./Reader"
import { Inspector } from "./Inspector"
import { Timeline } from "./Timeline"
import { Dialogs } from "./Dialogs"
import { studio, useStudio } from "./studio"
import { ComparePrompts } from "./PromptPairs"
import { Guide } from "./Guide"

export function App() {
  const { run, error, sheet, view } = useStudio()
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const s = studio.state
      if (e.defaultPrevented || s.dialog || e.altKey || e.ctrlKey || e.metaKey || e.isComposing) return
      if (e.key === "Escape") {
        if (s.error) studio.patch({ error: "" })
        else if (s.view === "guide" && s.panel && !s.job && !s.editor) {
          if (s.branch && document.querySelector(".alternate-box")) studio.patch({ branch: undefined })
          else studio.backToAnswer()
        } else if (s.sheet) studio.patch({ sheet: false })
        else if (s.replay) studio.original()
        else if (s.editor && s.run)
          studio.patch({
            editor: false,
            text: s.run.prompt.text,
            mode: s.run.prompt.mode,
            length: s.run.auto ? 0 : s.run.limit,
            sampling: s.run.sampling,
          })
        else if (s.branch && !s.job) studio.resumeEdit()
        return
      }
      const el = e.target as HTMLElement
      if (s.view === "guide") return
      if (!s.run || s.job || el.closest("textarea, input, select, [contenteditable], [role=slider]")) return
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault()
        studio.move(e.key === "ArrowLeft" ? -1 : 1)
      }
      if (e.key === " " && !el.closest("button")) {
        e.preventDefault()
        if (!e.repeat) studio.replay()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])
  return (
    <div
      className={
        view === "guide"
          ? "studio guide-shell" + (run ? " in-session" : "")
          : run
            ? "studio working"
            : "studio welcome"
      }
    >
      <Header />
      {view === "guide" ? (
        <Guide />
      ) : run ? (
        <>
          <div className="shell desk">
            <Reader />
            {sheet && (
              <button
                className="veil"
                aria-label="Dismiss details"
                onClick={() => studio.patch({ sheet: false })}
              />
            )}
            <Inspector />
          </div>
          <Timeline />
        </>
      ) : (
        <main className="lobby">
          <Composer key={studio.homeKey} />
          <ComparePrompts compact />
        </main>
      )}
      {error && (
        <div className="toast" role="alert">
          <CircleAlert size={18} />
          <span>{error}</span>
          <button className="icon" onClick={() => studio.patch({ error: "" })} aria-label="Dismiss error">
            <X />
          </button>
        </div>
      )}
      <Dialogs />
    </div>
  )
}
