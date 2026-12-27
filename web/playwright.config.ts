import { defineConfig } from "@playwright/test"

export default defineConfig({
  testDir: "./tests",
  workers: 1,
  timeout: 180000,
  expect: { timeout: 30000 },
  reporter: "list",
  use: {
    baseURL: process.env.NP_URL ?? "http://127.0.0.1:18432",
    viewport: { width: 1440, height: 900 },
    browserName: "chromium",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    actionTimeout: 30000,
  },
})
