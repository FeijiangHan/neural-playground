import { test, expect, type Page } from "@playwright/test"
import AxeBuilder from "@axe-core/playwright"
import { button as b, fits, generate, visit } from "./helpers"

async function swipe(page: Page, from: number, to: number, y: number) {
  const client = await page.context().newCDPSession(page)
  await client.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: from, y }] })
  for (let i = 1; i <= 8; i++)
    await client.send("Input.dispatchTouchEvent", {
      type: "touchMove",
      touchPoints: [{ x: from + ((to - from) * i) / 8, y }],
    })
  await client.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] })
  await client.detach()
}

for (const [width, height] of [
  [390, 844],
  [320, 640],
]) {
  test.describe("Touch at " + width, () => {
    test.use({ viewport: { width, height }, hasTouch: true, isMobile: true })
    test("tap a word, swipe the timeline, compare both paths and return", async ({ page: p }) => {
      const errors = await visit(p)
      await fits(p)
      await expect(p.locator(".start-meta")).toContainText("Connected host")
      await generate(p, 48, "Last train · 中文")
      await fits(p)
      await expect(p.locator(".drawer-switch")).toHaveAttribute("aria-expanded", "false")
      await p.locator(".original-text .word").nth(2).tap()
      await expect(b(p, "Mute")).toBeEnabled()
      await fits(p)
      await b(p, "Mute").tap()
      await expect(b(p, "Create branch")).toBeVisible()
      await fits(p)
      await b(p, /^Collapse details/).tap()
      const rail = p.locator(".roll")
      const ticks = (await p.locator(".ticks").boundingBox())!
      const x0 = await rail.evaluate((el) => el.scrollLeft)
      await swipe(p, width - 55, 50, ticks.y + 6)
      await expect.poll(() => rail.evaluate((el) => el.scrollLeft)).toBeGreaterThan(x0)
      const bar = (await p.locator(".bars").boundingBox())!
      await p.touchscreen.tap(95, bar.y + 12)
      await expect(p.locator(".drawer-switch")).toHaveAttribute("aria-expanded", "false")
      await b(p, "Find a fork").tap()
      await expect(p.locator(".results")).toContainText("12 tested")
      await b(p, "Verified flip at step 16").tap()
      await expect(p.locator(".drawer-switch")).toContainText("扭曲")
      await expect(p.locator(".result")).toContainText("细长")
      await fits(p)
      await b(p, "Create branch").tap()
      await p.locator(".comparison .subtle").waitFor()
      await expect(p.locator(".edited mark")).toHaveText("细长")
      await expect(p.locator(".original")).toBeHidden()
      await p.locator(".arms").scrollIntoViewIfNeeded()
      await p.waitForTimeout(250)
      const card = (await p.locator(".arms").boundingBox())!
      await swipe(p, 45, width - 45, card.y + 50)
      await expect(p.locator(".original mark")).toBeVisible()
      await expect(p.locator(".original mark")).toHaveText("扭曲")
      await b(p, "Edited").tap()
      await expect(p.locator(".edited mark")).toBeVisible()
      await fits(p)
      await b(p, "Back to original").tap()
      await expect(p.locator(".original-text")).toBeVisible()
      await b(p, "Model view").tap()
      await expect(p.locator(".layers .unit-row")).toHaveCount(8)
      await fits(p)
      expect(errors).toEqual([])
    })
  })
}

test("reduced motion, keyboard, explicit limits, accessible controls", async ({ page: p }) => {
  await p.emulateMedia({ reducedMotion: "reduce" })
  const errors = await visit(p)
  const scan = async () => {
    const result = await new AxeBuilder({ page: p })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
      .analyze()
    return result.violations.map((v) => ({
      rule: v.id,
      examples: v.nodes.slice(0, 4).map((n) => [n.target, n.failureSummary]),
    }))
  }
  const initial = await scan()
  await p.getByRole("textbox").fill(" tiny".repeat(600))
  await p.keyboard.press("Control+Enter")
  await expect(p.getByRole("alert")).toContainText("512")
  await p.keyboard.press("Escape")
  await generate(p, 24)
  await p.locator(".scrubber").focus()
  await p.keyboard.press("ArrowRight")
  await expect(p.locator(".token-selector")).toContainText("Step 1")
  await p.keyboard.press("End")
  await expect(p.locator(".token-selector")).toContainText("Step 23")
  await expect(b(p, "Mute")).toBeEnabled()
  expect(await p.locator(".playhead").evaluate((el) => getComputedStyle(el).transitionDuration)).toBe("0s")
  const reading = await scan()
  await b(p, "Find a fork").click()
  await expect(b(p, "Create branch")).toBeVisible()
  const edited = await scan()
  expect(errors).toEqual([])
  expect({ initial, reading, edited }).toEqual({ initial: [], reading: [], edited: [] })
})
