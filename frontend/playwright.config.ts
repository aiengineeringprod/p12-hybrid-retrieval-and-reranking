import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  retries: 0,
  use: {
    baseURL: process.env.P12_BASE_URL || "http://127.0.0.1:5212",
    viewport: { width: 1440, height: 1100 },
    reducedMotion: "reduce",
    trace: "off",
  },
});
