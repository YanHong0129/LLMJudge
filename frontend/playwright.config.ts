import { defineConfig } from "@playwright/test";

/**
 * Assumes the API (port 8000) and the Vite dev server (5173) are already
 * running, because the dashboard is only meaningful against real data in
 * Postgres. Start them with:
 *   uvicorn app.main:app --port 8000
 *   npm run dev
 */
export default defineConfig({
  testDir: "./tests",
  use: {
    baseURL: "http://localhost:5173",
    // Deterministic waits only: no arbitrary timeouts.
    actionTimeout: 5000,
  },
  webServer: {
    command: "npm run dev -- --port 5173",
    url: "http://localhost:5173",
    reuseExistingServer: true,
    timeout: 30_000,
  },
});
