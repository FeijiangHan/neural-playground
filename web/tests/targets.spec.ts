import { expect, test, type Page } from "@playwright/test"
import AxeBuilder from "@axe-core/playwright"
import { readFile } from "node:fs/promises"
import { button as b, visit, fits, exportRecord } from "./helpers"
import type { Investigation } from "../src/research"

const question = "Do you love me?"
async function begin(p: Page, view: "guide" | "lab") {
  const errors = await visit(p, view)
  await p.getByLabel("Prompt", { exact: true }).fill(question)
  if (view === "guide") await p.locator(".guide-prefs").click()
  await p.getByLabel("Maximum new tokens").fill("24")
  await b(p, "Generate").click()
  await b(p, view === "guide" ? "Debug" : "Model view").waitFor()
  return errors
}
async function study(p: Page, name: string) {
  await b(p, "Export experiment").click()
  const boxes = p.getByRole("dialog").getByRole("checkbox")
  for (let i = 0; i < (await boxes.count()); i++) await boxes.nth(i).check()
  const file = p.waitForEvent("download")
  await b(p, "Download with prompt").click()
  const record = await file
  if (process.env.NP_TARGET_CAPTURE)
    await record.saveAs(process.env.NP_TARGET_CAPTURE + "/target-" + name + ".json")
  const data = JSON.parse(await readFile(await record.path(), "utf8"))
  expect(data.run.prompt.text).toBe(question)
  const r: Investigation = data.investigation
  const t = r.tests.find((x) => x.edit.edit_id === r.recommended)!
  expect(t.edit.winner).toBe(r.goal!.ids[0])
  expect(t.edit.b).toBe(t.edit.winner)
  expect(
    t.edit.applied.every(
      (x) =>
        x.hits === 1 &&
        x.position === data.run.prompt.ids.length + r.step - 1 &&
        x.gain <= r.request!.target_limit!,
    ),
  ).toBe(true)
  expect(r.preview?.improved).toBe(true)
  expect(r.control?.measure?.after.winner_hit).toBe(false)
  expect(r.tests.some((t) => t.reason.startsWith("adaptive"))).toBe(true)
  return { r, edit: t.edit }
}
async function snapshot(p: Page, name: string, selector = ".target-progress") {
  if (!process.env.NP_TARGET_CAPTURE) return
  await p
    .locator(selector)
    .first()
    .evaluate((el) => el.scrollIntoView({ block: "center", behavior: "instant" }))
  await p.screenshot({ path: process.env.NP_TARGET_CAPTURE + "/" + name + ".png", animations: "disabled" })
}
async function checkPanel(p: Page) {
  await fits(p)
  const scan = await new AxeBuilder({ page: p }).include(".target-progress").analyze()
  expect(scan.violations.map((x) => x.id)).toEqual([])
  await expect(p.locator(".rank-impact")).toContainText("Probability moved")
  const slider = p.getByLabel("Inspect target rank by trial")
  await slider.press("Home")
  await expect(p.locator(".target-progress footer")).toContainText("Original")
  await expect(p.locator(".rank-impact")).toHaveCount(0)
  await b(p, "Return to result").click()
  await expect(p.locator(".target-progress footer")).toContainText("Selected")
}
test("Debug reaches a rare Chinese first token and hands off the same recipe to Lab", async ({ page: p }) => {
  const errors = await begin(p, "guide")
  await b(p, "Debug").click()
  await p.locator(".manual-picker button").first().click()
  await p.locator("#wanted-term").fill("我")
  await b(p, "Test change").click()
  await expect(p.locator(".debug-report .success-title")).toBeVisible({ timeout: 90000 })
  await expect(p.locator(".debug-report .target-progress header")).toContainText("#685 → #1")
  await expect(p.locator(".reply-pair .pass p")).toHaveText(/^我/)
  await checkPanel(p)
  await p.setViewportSize({ width: 390, height: 844 })
  await fits(p)
  await p.setViewportSize({ width: 1440, height: 900 })
  await snapshot(p, "debug-chinese")
  const { r, edit } = await study(p, "chinese")
  expect(r.audit!.rows).toHaveLength(2 ** edit.applied.length)
  expect(r.step).toBe(0)
  await b(p, "Replay this change").click()
  await b(p, "Replay again").waitFor()
  await b(p, "Adjust in Lab").first().click()
  await expect(p.locator(".pair-rival")).toContainText("Target")
  await expect(p.locator(".pair-rival")).toContainText("#685 → #1")
  await expect(p.locator(".dose-entry input")).toHaveCount(edit.applied.length)
  await expect(b(p, "Create branch")).toBeEnabled()
  expect(errors).toEqual([])
})
test("Steer toward uses the selected don position, preserving the space and original I", async ({
  page: p,
}) => {
  const errors = await begin(p, "lab")
  await p.locator(".original-text .word").nth(1).click()
  await b(p, "Steer toward…").click()
  await expect(p.getByLabel("Where to investigate")).toHaveValue("step")
  await p.getByLabel("Ask the model").fill("hate")
  await b(p, "Investigate").click()
  await expect(p.locator(".agent-note")).toBeVisible({ timeout: 90000 })
  await expect(p.locator(".target-progress header")).toContainText("#78 → #1")
  await expect(p.locator(".big-swap b").last()).toHaveText("hate")
  await checkPanel(p)
  await p.setViewportSize({ width: 320, height: 640 })
  await fits(p)
  await p.setViewportSize({ width: 1440, height: 900 })
  await expect(p.locator(".prism-row")).toHaveCount(4)
  await snapshot(p, "steer-hate")
  await p.locator(".apply-pair .primary").click()
  await b(p, "Adjust gains").waitFor()
  await expect(p.locator(".edited mark")).toHaveText("hate")
  const { r, edit } = await study(p, "hate")
  expect(r.step).toBe(1)
  expect(r.goal!.pieces[0].text).toBe(" hate")
  expect(r.preview!.after.startsWith(" hate")).toBe(true)
  await b(p, "Adjust gains").click()
  await expect(p.locator(".dose-entry input")).toHaveCount(edit.applied.length)
  await expect(b(p, "Create branch")).toBeEnabled()
  expect(errors).toEqual([])
})
test("Group activation labels, automatic edits, immutable sibling branches and history", async ({
  page: p,
}) => {
  const errors = await visit(p, "guide")
  for (const action of ["Compare prompts", "Dinner by the pier", "Compare & test", "Adjust in Lab"])
    await b(p, action).click()
  await expect(b(p, "Create branch")).toBeEnabled()
  await b(p, /Expand labels/).click()
  const rows = p.locator(".mix-pick")
  const inputs = p.locator(".dose-entry input")
  const live = await exportRecord(p)
  const result = await p.request.post("/api/reference", {
    data: { session_id: "label_compare", layer: 19, family: "ov", channel: 1835, pole: -1 },
  })
  expect(result.ok()).toBe(true)
  const ref = await result.json()
  await expect(rows.nth(1)).toContainText(ref.label.fires)
  await expect(rows.nth(1)).not.toContainText(ref.label.writes)
  await rows.nth(1).click()
  const before = await inputs.allTextContents()
  expect(before.length).toBe(3)
  await b(p, "Create branch").click()
  await b(p, "Adjust gains").click()
  await expect(rows.nth(1)).toHaveAttribute("aria-pressed", "true")
  await expect(rows).toHaveCount(3)
  await snapshot(p, "edit-group", ".mix-pick")
  const restored = await exportRecord(p)
  expect(restored.branch).toBeFalsy()
  expect(restored.edit).toEqual(live.edit)
  await inputs.nth(1).fill("107")
  await expect(b(p, "Create branch")).toBeEnabled()
  await b(p, "Create branch").click()
  await b(p, "Adjust gains").waitFor()
  const second = await exportRecord(p)
  expect(second.edit!.applied.map((x) => x.gain)).toEqual([
    live.edit!.applied[0].gain,
    1.07,
    live.edit!.applied[2].gain,
  ])
  await b(p, "Branch history").click()
  await expect(p.locator(".history-item")).toHaveCount(2)
  await p.locator(".history-item").first().click()
  await b(p, "Edit again").click()
  await expect(rows.nth(1)).toHaveAttribute("aria-pressed", "true")
  expect((await exportRecord(p)).edit).toEqual(live.edit)
  expect(errors).toEqual([])
})

test("Debug also checks the second word and every subset of the four selected gains", async ({ page: p }) => {
  const errors = await visit(p, "guide")
  await p.getByLabel("Prompt", { exact: true }).fill(question)
  await b(p, "Generate").click()
  await b(p, "Debug").click()
  await p.locator(".manual-picker button").nth(1).click()
  await p.locator("#wanted-term").fill("don")
  await expect(b(p, "Test change")).toBeDisabled()
  await p.locator("#wanted-term").fill("hate")
  await b(p, "Test change").click()
  await expect(p.locator(".debug-report .success-title")).toBeVisible({ timeout: 90000 })
  await expect(p.locator(".target-progress header")).toContainText("#78 → #1")
  await b(p, "Replay this change").click()
  await expect(b(p, "Replay again")).toBeEnabled({ timeout: 90000 })
  const { r, edit } = await study(p, "debug-hate")
  expect(edit.applied).toHaveLength(4)
  const love = p.locator(".switch-winners button").filter({ hasText: "love" })
  await expect(love).toContainText("2876")
  await love.click()
  await expect(p.locator(".audit-readout > div > b").first()).toHaveText("love")
  await b(p, "Replay this selection").click()
  await expect(b(p, "Replay again")).toBeEnabled({ timeout: 90000 })
  await expect(p.locator(".subset-replay .replay-pass").last()).toContainText("love")
  await snapshot(p, "one-away", ".audit-main")
  const record = await exportRecord(p)
  expect(record.branch!.finish).toBe("eos")
  expect(record.edit!.applied).toHaveLength(3)
  await study(p, "debug-love")
  await p.setViewportSize({ width: 320, height: 700 })
  await fits(p)
  const scan = await new AxeBuilder({ page: p }).include(".switch-winners").analyze()
  expect(scan.violations.map((x) => x.id)).toEqual([])
  await love.click()
  await expect(p.locator(".audit-readout > div > b").first()).toHaveText("hate")
  expect(r.audit!.rows).toHaveLength(16)
  expect(r.step).toBe(1)
  expect(errors).toEqual([])
})
test("Steer toward resolves a quoted pair and seeks the original first token", async ({ page: p }) => {
  const errors = await begin(p, "lab")
  await p.locator(".original-text .word").first().click()
  await b(p, "Steer toward…").click()
  await p.getByLabel("Ask the model").fill("让“I”变成“我”")
  await b(p, "Investigate").click()
  await expect(p.locator(".agent-note")).toBeVisible({ timeout: 90000 })
  await expect(p.locator(".target-progress header")).toContainText("#685 → #1")
  await expect(p.locator(".big-swap b").last()).toHaveText("我")
  await p.locator(".apply-pair .primary").click()
  await b(p, "Adjust gains").waitFor()
  await expect(p.locator(".edited mark")).toHaveText("我")
  const { r } = await study(p, "steer-chinese")
  expect(r.step).toBe(0)
  expect(errors).toEqual([])
})
