import { test, expect, type Page } from "@playwright/test"
import AxeBuilder from "@axe-core/playwright"
import { readFile } from "node:fs/promises"
import type { PairResult } from "../src/pair"
import type { LensResult } from "../src/workspace"
import { button as b, visit, fits, exportRecord, generate } from "./helpers"

async function audit(page: Page) {
  // Scan final text colors after any modal entrance fade has completed.
  await page.evaluate(async () => {
    await Promise.all(
      document
        .getAnimations()
        .filter((a) => a.effect?.getComputedTiming().iterations !== Infinity)
        .map((a) => a.finished.catch(() => {})),
    )
  })
  await fits(page)
  const bad = await page
    .locator(
      "dialog,.lens-stage,.pair-body,.pair-start,.pair-arm,.pair-bars,.donor-list,.trial-table,.prism-table,.mix-row,.mix-detail,.test-anchor,.unit-heading",
    )
    .evaluateAll((nodes) =>
      nodes
        .filter((e) => e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 2)
        .map((e) => [e.className, e.scrollWidth, e.clientWidth]),
    )
  expect(bad).toEqual([])
  const scan = await new AxeBuilder({ page }).analyze()
  expect(scan.violations.map((v) => [v.id, v.nodes.slice(0, 3).map((n) => n.target)])).toEqual([])
}

async function save(p: Page, name: string) {
  const wait = p.waitForEvent("download")
  await b(p, name).click()
  return JSON.parse(await readFile(await (await wait).path(), "utf8"))
}

test("one-step edit keeps all labels, separate gains and a steady result through repeated drags", async ({
  page: p,
}) => {
  const errors = await visit(p)
  await generate(p, 8, "Python completion")
  await b(p, "Model view").click()
  const extra = p.locator(".unit-row:not(.chosen)")
  await extra.locator(".add").first().click()
  await extra.locator(".pick").first().click()
  const pick = p.locator(".mix-pick"),
    entry = p.locator(".dose-entry input")
  await expect(pick).toHaveCount(3)
  const labels = await p.locator(".mix-caption").allInnerTexts()
  expect(labels.every((label) => label.trim().length > 0)).toBeTruthy()
  await b(p, /Expand labels/).click()
  expect(
    await p
      .locator(".mix-caption")
      .evaluateAll((list) => list.every((e) => e.scrollHeight <= e.clientHeight + 1)),
  ).toBeTruthy()
  await b(p, /Collapse labels/).click()
  const requests: number[][] = []
  p.on("request", (r) => {
    if (r.url().endsWith("/api/edits"))
      requests.push(r.postDataJSON().changes.map((v: { gain: number }) => v.gain))
  })
  for (const [i, v] of ["12", "88", "120"].entries()) await entry.nth(i).fill(v)
  await expect(b(p, "Test together")).toHaveCount(0)
  await expect(b(p, "Repeat test")).toHaveCount(0)
  await expect(b(p, "Test")).toHaveCount(0)
  await expect(b(p, "Create branch")).toBeEnabled()
  expect(requests).toEqual([[0.12, 0.88, 1.2]])
  await pick.nth(1).click()
  await expect(pick.nth(1)).toHaveAttribute("aria-pressed", "true")
  await expect(pick).toHaveCount(3)
  await expect(b(p, "Create branch")).toBeEnabled()
  const slider = p.getByLabel("Activation gain", { exact: true })
  await slider.scrollIntoViewIfNeeded()
  const rect = (await slider.boundingBox())!
  await p.evaluate(() => {
    const w = window as typeof window & { framesRead: number[][]; recording: boolean }
    w.framesRead = []
    w.recording = true
    const observe = () => {
      const slider = document.querySelector(".gain input")!
      w.framesRead.push([
        Math.round(slider.getBoundingClientRect().top),
        document.querySelector(".inspector")!.scrollTop,
        Number(!!document.querySelector(".result")),
      ])
      if (w.recording) requestAnimationFrame(observe)
    }
    observe()
  })
  for (const f of [0.2, 0.8, 0.45, 0.08]) {
    const i = requests.length
    await p.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2)
    await p.mouse.down()
    await p.mouse.move(rect.x + rect.width * f, rect.y + rect.height / 2, { steps: 6 })
    await expect(p.locator(".gain label")).toHaveText("Preview")
    await expect(p.locator(".result")).toBeVisible()
    await expect(b(p, "Create branch")).toBeDisabled()
    expect(requests).toHaveLength(i)
    await p.mouse.up()
    await expect(b(p, "Create branch")).toBeEnabled()
    expect(requests).toHaveLength(i + 1)
    expect(requests[i][0]).toBe(0.12)
    expect(requests[i][2]).toBe(1.2)
  }
  const frames = await p.evaluate(() => {
    const w = window as typeof window & { framesRead: number[][]; recording: boolean }
    w.recording = false
    return w.framesRead
  })
  expect(frames.length).toBeGreaterThan(10)
  expect(
    frames.every(
      ([y, scroll, shown]) => Math.abs(y - frames[0][0]) <= 1 && scroll === frames[0][1] && shown === 1,
    ),
  ).toBeTruthy()
  await entry.nth(2).fill("115")
  await expect(p.locator(".mix-state")).toContainText("Last test")
  await expect(b(p, "Create branch")).toBeDisabled()
  await entry.nth(2).press("Enter")
  await expect(b(p, "Create branch")).toBeEnabled()
  expect(requests.at(-1)![2]).toBe(1.15)
  await b(p, "Link gains").click()
  await slider.press("Home")
  await expect(b(p, "Create branch")).toBeEnabled()
  expect(requests.at(-1)).toEqual([0, 0, 0])
  await b(p, "Link gains").click()
  await pick.first().click()
  await slider.press("End")
  await expect(b(p, "Create branch")).toBeEnabled()
  expect(requests.at(-1)).toEqual([1.5, 0, 0])
  await extra.locator(".add").first().click()
  await expect(pick).toHaveCount(4)
  await expect(extra.locator(".pick").first()).toBeDisabled()
  await p.locator(".mix-remove").last().click()
  await expect(pick).toHaveCount(3)
  await pick.first().click()
  await b(p, /Solo · Keep only/).click()
  await expect(pick).toHaveCount(1)
  await expect(entry).toHaveValue("150")
  expect(errors).toEqual([])
})

test("four live readouts track the same IDs and the steer view uses the measured edit", async ({
  page: p,
}) => {
  await p.emulateMedia({ reducedMotion: "reduce" })
  const errors = await visit(p, "guide")
  await p.getByLabel("Prompt", { exact: true }).fill("I love you")
  await b(p, "Generate").click()
  await b(p, "Why this answer?").click()
  await b(p, "Trace layers").click()
  await expect(p.locator(".prism-row")).toHaveCount(4)
  await expect(p.locator(".rank-gates button")).toHaveCount(4)
  await p.locator(".rank-gates button").nth(2).click()
  await expect(p.locator(".prism-row[data-method=r]")).toHaveAttribute("aria-pressed", "true")
  await expect(p.locator(".prism-row[data-method=r] span").nth(1)).toHaveText(/^#([1-9]|10)$/)
  await p.locator(".prism-row[data-method=j]").click()
  await b(p, "Lead").click()
  await b(p, /Biggest split/).click()
  const control = p.getByLabel("Inspect decoder layer")
  await control.press("End")
  await expect(p.locator(".prism-table")).toHaveAttribute("aria-label", "Readouts at layer 23")
  await audit(p)
  await b(p, "Lab").click()
  await b(p, "Mute").click()
  await expect(b(p, "Create branch")).toBeEnabled()
  await b(p, "Compare lenses").click()
  await b(p, "Edited").click()
  await expect(p.locator("dialog .faint-baseline")).toBeAttached()
  await expect(p.locator("dialog .steer-read")).toContainText("Measured")
  await expect(p.locator("dialog .write-card")).toBeVisible()
  await p.locator(".lens-methods summary").click()
  await b(p, "Export lens results").click()
  const data = await save(p, "Download with prompt")
  const record: LensResult = data.lenses
  expect(record.run_id).toBe(data.run.run_id)
  expect(record.steer!.edit_id).toBe(data.edit.edit_id)
  expect(Object.keys(record.tracks).sort()).toEqual(["j", "jpp", "logit", "r"])
  expect(record.steer!.tv).toBeGreaterThan(0)
  for (const [method, track] of Object.entries(record.tracks)) {
    expect(track.rows).toHaveLength(24)
    expect(track.rows[23].winner).toBe(data.edit.a)
    expect(track.end_error).toBeLessThanOrEqual(0.0001)
    expect(record.steer!.tracks[method].rows[23].winner).toBe(data.edit.winner)
  }
  for (const width of [390, 320]) {
    await p.setViewportSize({ width, height: 844 })
    await audit(p)
  }
  expect(errors).toEqual([])
})

test("compare two prompts, check the donor, replay its independent gains in Lab and return", async ({
  page: p,
}) => {
  const errors = await visit(p, "guide")
  await b(p, "Compare prompts").click()
  await b(p, "Dinner by the pier").click()
  const a = await p.getByLabel("Prompt A", { exact: true }).inputValue()
  const bText = await p.getByLabel("Prompt B", { exact: true }).inputValue()
  await b(p, "Compare & test").click()
  await expect(p.locator(".pair-effect")).toBeVisible()
  await p.locator(".pair-detail summary").first().click()
  await b(p, "Prompt B").click()
  await expect(p.locator(".prism-row")).toHaveCount(4)
  await p.locator(".pair-detail summary").last().click()
  await audit(p)
  const pair: PairResult = await save(p, "Save both prompts & results")
  expect(pair.request.first).toBe(a)
  expect(pair.request.second).toBe(bText)
  const x = pair.transfer!,
    trial = x.trials[x.selected!]
  expect(trial.donor.length).toBeGreaterThan(1)
  expect(x.branch!.ids[pair.step]).toBe(trial.edit.winner)
  expect(x.control!.target.id).toBe(trial.target.id)
  await p.locator(".frozen-test summary").click()
  await b(p, "Test fixed gains").click()
  await expect(p.locator(".frozen-row")).toHaveCount(1)
  const withCheck: PairResult = await save(p, "Save all prompts & results")
  const check = withCheck.checks![0]
  expect(check.compatible).toBeTruthy()
  if (check.compatible) {
    expect(check.before.id).toBe(trial.target.id)
    expect(check.edit.applied.map((x) => [x.unit, x.gain])).toEqual(
      trial.edit.applied.map((x) => [x.unit, x.gain]),
    )
    expect(check.branch.ids[pair.step]).toBe(check.edit.winner)
  }
  await b(p, "Adjust in Lab").click()
  await expect(b(p, "Create branch")).toBeEnabled()
  const firstLine = await p.locator(".prompt-content .word").first().boundingBox()
  const secondLine = await p
    .locator(".prompt-content .word")
    .filter({ hasText: "Dinner" })
    .first()
    .boundingBox()
  expect(secondLine!.y).toBeGreaterThan(firstLine!.y + 5)
  const retest = await exportRecord(p)
  expect(retest.run.prompt.text).toBe(a)
  expect(retest.run.prompt.ids).toEqual(pair.sides[0].prompt_ids)
  const raw = trial.edit.applied.map(({ label, ...actual }) => actual)
  expect(retest.edit!.applied).toEqual(raw)
  expect(retest.edit!.winner).toBe(trial.edit.winner)
  await p.locator(".mix-pick").last().click()
  await p.getByLabel("Activation gain", { exact: true }).press("End")
  await expect(b(p, "Create branch")).toBeEnabled()
  const changed = (await exportRecord(p)).edit!.applied
  expect(changed.slice(0, -1)).toEqual(raw.slice(0, -1))
  expect(changed.at(-1)!.gain).toBe(3)
  await b(p, "Back to prompt comparison").click()
  await b(p, "Swap A and B").click()
  await expect(p.getByLabel("Prompt A", { exact: true })).toHaveValue(bText)
  await p.keyboard.press("Escape")
  await expect(p.getByRole("dialog")).toHaveCount(0)
  expect(errors).toEqual([])
})

test("phone keeps both texts on cancel and shows an honest same-answer outcome", async ({ page: p }) => {
  await p.setViewportSize({ width: 320, height: 740 })
  const errors = await visit(p, "guide")
  await b(p, "Compare prompts").click()
  await audit(p)
  await b(p, "My own").click()
  const a = p.getByLabel("Prompt A", { exact: true }),
    bText = p.getByLabel("Prompt B", { exact: true })
  await a.fill("Write a long poem about a cat.")
  await bText.fill("Write a long poem about a cat.")
  await expect(b(p, "Compare & test")).toBeDisabled()
  await bText.fill("Write a long poem about a dog.")
  await b(p, "Compare & test").click()
  await p.locator(".pair-running").getByRole("button", { name: "Stop" }).click()
  await expect(a).toHaveValue("Write a long poem about a cat.")
  await expect(bText).toHaveValue("Write a long poem about a dog.")
  await b(p, "River bank").click()
  await b(p, "Compare & test").click()
  await expect(p.locator(".no-transfer")).toBeVisible()
  await expect(b(p, "Adjust in Lab")).toHaveCount(0)
  await p.locator(".pair-detail summary").first().click()
  await audit(p)
  await b(p, "Edit prompts").click()
  await b(p, "Translate 开").click()
  await b(p, "Compare & test").click()
  await expect(p.locator(".pair-effect:not(.hit)")).toBeVisible()
  const v: PairResult = await save(p, "Save both prompts & results")
  expect(v.step).toBeGreaterThan(0)
  expect(v.sides[0].ids.slice(0, v.step)).toEqual(v.sides[1].ids.slice(0, v.step))
  expect(v.transfer!.trials.every((x) => x.target.rank > 1)).toBe(true)
  await p.locator(".frozen-test summary").click()
  await p.getByLabel("New prompt to test").fill("What is two plus three? Reply with just the number.")
  await b(p, "Test fixed gains").click()
  await expect(p.locator(".frozen-row")).toContainText("Skipped")
  await audit(p)
  await b(p, "Adjust in Lab").click()
  await expect(b(p, "Create branch")).toBeEnabled()
  const selected = v.transfer!.trials[v.transfer!.selected!]
  await expect(p.locator(".pair-rival")).toHaveAttribute("aria-pressed", "true")
  await expect(p.locator(".pair-rival")).toContainText(
    "#" + v.sides[0].b.rank + " → #" + selected.target.rank,
  )
  await audit(p)
  expect(errors).toEqual([])
})
