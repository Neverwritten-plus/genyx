import { defineConfig } from "@playwright/test";

/**
 * The acceptance tests run against the studio that is already running, so
 * they never start a server of their own.
 */
export default defineConfig({
  testDir: "./e2e",
  outputDir: "/tmp/genyx-playwright",
  timeout: 180_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: process.env.GENYX_BASE_URL ?? "http://127.0.0.1:4000",
    headless: true,
    viewport: { width: 1440, height: 900 },
    launchOptions: {
      executablePath:
        process.env.GENYX_CHROMIUM ??
        "/home/user/.cache/ms-playwright/chromium-1259/chrome-linux64/chrome",
      args: [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--autoplay-policy=no-user-gesture-required",
        "--use-fake-ui-for-media-stream",
      ],
    },
  },
});
