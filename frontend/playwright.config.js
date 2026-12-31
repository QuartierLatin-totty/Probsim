// End-to-end tests: the real Flask API and the Vite dev server, driven in Chromium.
//   npm run e2e          (needs the backend installed, and `npx playwright install chromium` once)
import { defineConfig } from "@playwright/test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const state = mkdtempSync(join(tmpdir(), "probsim-e2e-")); // job and slot files of this test run only
const python = process.env.PYTHON ?? "python";

export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,
  workers: 1,
  reporter: [["list"]],
  use: { baseURL: "http://127.0.0.1:5173", trace: "retain-on-failure" },
  webServer: [
    {
      command: `${python} -m flask --app probsim.web:create_app run --host 127.0.0.1 --port 5000`,
      cwd: "../backend",
      env: { PYTHONPATH: "src", PROBSIM_JOBS_DB: join(state, "jobs.db"), PROBSIM_SLOTS_DB: join(state, "slots.db") },
      url: "http://127.0.0.1:5000/api/v1/health",
      reuseExistingServer: false,
    },
    { command: "npx vite --host 127.0.0.1 --port 5173 --strictPort", url: "http://127.0.0.1:5173", reuseExistingServer: false },
  ],
});
