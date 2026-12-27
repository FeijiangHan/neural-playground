import { expect, type Page } from "@playwright/test"
import { readFile } from "node:fs/promises"
import type { Branch, Edit, Run } from "../src/types"

export const button = (p: Page, name: RegExp | string) =>
  p.getByRole("button", { name, exact: typeof name === "string" })

export async function visit(page: Page, view: "lab" | "guide" = "lab") {
  const failures: string[] = []
  page.on("pageerror", (error) => failures.push(error.message))
  page.on("request", (r) => {
    if (
      !r.url().startsWith("data:") &&
      !r.url().startsWith("blob:") &&
      new URL(r.url()).origin !== new URL(page.url() === "about:blank" ? r.url() : page.url()).origin
    )
      failures.push("external request " + r.url())
  })
  await page.goto(view === "lab" ? "/?view=lab" : "/")
  await expect(page.locator(".status-light.ready")).toBeAttached({ timeout: 120000 })
  await page.evaluate(() => document.fonts.ready)
  return failures
}

export async function generate(page: Page, n = 48, example = "Midnight mystery") {
  await button(page, example).click()
  await page.getByLabel("Maximum new tokens").fill(String(n))
  await button(page, "Generate").click()
  await expect(button(page, "Model view")).toBeVisible()
  await expect(page.locator(".toast")).toHaveCount(0)
}

export async function exportRecord(page: Page) {
  await button(page, "Export experiment").click()
  await expect(page.getByRole("dialog")).toContainText("your original prompt")
  const download = page.waitForEvent("download")
  await button(page, "Download with prompt").click()
  const file = await download
  return JSON.parse(await readFile(await file.path(), "utf8")) as {
    contains_prompt: boolean
    run: Run
    edit: Edit | null
    branch: (Branch & { edit_id: string }) | null
  }
}

export async function fits(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy()
  const overflow = await page
    .locator(".book,.inspector,.prompt-box,.transport,.mast-inner,.timeline-inner")
    .evaluateAll((nodes) =>
      nodes
        .filter((el) => el.scrollWidth > el.clientWidth + 2)
        .map((el) => [el.className, el.clientWidth, el.scrollWidth]),
    )
  expect(overflow).toEqual([])
}
