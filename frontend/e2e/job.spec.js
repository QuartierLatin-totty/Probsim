import { expect, test } from "@playwright/test";

// iid normal, mean (the defaults) with n=1000 and 600,000 trials is predicted at several seconds: a job.
async function setSize(page, n, trials) {
  await page.getByLabel("path length n").fill(String(n));
  await page.getByLabel("trials").fill(String(trials));
}

const run = (page) => page.getByRole("button", { name: "Run experiment" });
const bar = (page) => page.getByRole("progressbar", { name: "Experiment progress" });
const summary = (page) => page.getByRole("region", { name: "Summary" });
const started = (page) => expect(page.getByText(/Running: [1-9]\d*%/)).toBeVisible({ timeout: 30_000 });

test("long experiment: progress, cancel, run again to the end", async ({ page }) => {
  await page.goto("/");
  await setSize(page, 1000, 600000);
  await run(page).click();
  await expect(bar(page)).toBeVisible();
  await started(page);

  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByText("Cancelled. No result was kept.")).toBeVisible({ timeout: 15_000 });
  await expect(bar(page)).toBeHidden();
  await expect(summary(page)).toBeHidden();

  await run(page).click();
  await started(page);
  await expect(summary(page)).toBeVisible({ timeout: 60_000 });
  await expect(summary(page)).toContainText("600,000");
  await expect(bar(page)).toBeHidden();
});

test("a reload picks the running job up again, and later shows its result", async ({ page }) => {
  await page.goto("/");
  await setSize(page, 1000, 600000);
  await page.getByLabel("seed").fill("77");
  await run(page).click();
  await started(page);

  const posts = [];
  page.on("request", (r) => r.method() === "POST" && /\/api\/v1\/(jobs|experiments)$/.test(r.url()) && posts.push(r.url()));
  await page.reload();
  await expect(bar(page)).toBeVisible();
  await expect(page.getByLabel("trials")).toHaveValue("600000");
  await expect(page.getByLabel("seed")).toHaveValue("77");
  await expect(summary(page)).toBeVisible({ timeout: 60_000 });
  await expect(summary(page)).toContainText("seed 77");

  await page.reload();
  await expect(summary(page)).toBeVisible();
  expect(posts).toEqual([]); // nothing was computed again
});

test("a small experiment does not become a job", async ({ page }) => {
  const jobs = [];
  page.on("request", (r) => r.url().includes("/api/v1/jobs") && jobs.push(r.url()));
  await page.goto("/");
  await run(page).click();
  await expect(summary(page)).toContainText("10,000");
  expect(jobs).toEqual([]);
});

test("an expired or unknown saved job is reported and forgotten", async ({ page }) => {
  await page.goto("/");
  await expect(run(page)).toBeVisible();
  await page.evaluate(() => sessionStorage.setItem("probsim.job", JSON.stringify({
    id: "0".repeat(32),
    spec: { generator: { id: "iid", params: {} }, statistic: { id: "mean", params: {} }, n: 30, trials: 10000 },
  })));
  await page.reload();
  await expect(page.getByRole("alert")).toContainText("no such job");
  await expect(run(page)).toBeEnabled();
  expect(await page.evaluate(() => sessionStorage.getItem("probsim.job"))).toBeNull();
});
