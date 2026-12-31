import assert from "node:assert/strict";
import test from "node:test";
import { ApiError } from "../api/client.js";
import { followJob, savedJob } from "./jobs.js";

const noSleep = async () => {};

/** An API whose job() answers with the given steps (objects, or errors to throw). */
function fakeApi(steps) {
  const calls = { job: 0, result: 0 };
  return {
    calls,
    job: async () => {
      const step = steps[Math.min(calls.job++, steps.length - 1)];
      if (step instanceof Error) throw step;
      return step;
    },
    jobResult: async () => (calls.result++, { summary: 1 }),
  };
}

test("returns the result and reports every status", async () => {
  const api = fakeApi([{ status: "queued" }, { status: "running" }, { status: "succeeded" }]);
  const seen = [];
  const result = await followJob(api, "a", { sleep: noSleep, onStatus: (j) => seen.push(j.status) });
  assert.deepEqual(result, { summary: 1 });
  assert.deepEqual(seen, ["queued", "running", "succeeded"]);
});

test("a cancelled job resolves to null without asking for a result", async () => {
  const api = fakeApi([{ status: "running" }, { status: "cancelled" }]);
  assert.equal(await followJob(api, "a", { sleep: noSleep }), null);
  assert.equal(api.calls.result, 0);
});

test("a failed job throws the server's error", async () => {
  const api = fakeApi([{ status: "failed", error: { code: "deadline_exceeded", message: "too slow", details: [] } }]);
  await assert.rejects(followJob(api, "a", { sleep: noSleep }), { code: "deadline_exceeded", message: "too slow" });
});

test("short outages are ridden out, a lasting one is reported", async () => {
  const down = new ApiError("down", "network_error");
  const ok = fakeApi([down, down, { status: "succeeded" }]);
  assert.deepEqual(await followJob(ok, "a", { sleep: noSleep }), { summary: 1 });
  const gone = fakeApi([down]);
  await assert.rejects(followJob(gone, "a", { sleep: noSleep }), { code: "network_error" });
  assert.equal(gone.calls.job, 6);
});

test("an unknown or expired job fails at once", async () => {
  const api = fakeApi([new ApiError("expired", "job_expired", [], 410)]);
  await assert.rejects(followJob(api, "a", { sleep: noSleep }), { code: "job_expired" });
  assert.equal(api.calls.job, 1);
});

test("aborting stops the polling", async () => {
  const ctrl = new AbortController();
  const api = fakeApi([{ status: "running" }]);
  const following = followJob(api, "a", { signal: ctrl.signal });
  setTimeout(() => ctrl.abort(), 20);
  await assert.rejects(following, { name: "AbortError" });
});

test("missing or broken storage never throws", () => {
  delete globalThis.sessionStorage;
  savedJob.save("a", {});
  savedJob.clear();
  assert.equal(savedJob.load(), null);
  globalThis.sessionStorage = { getItem: () => "{not json" };
  assert.equal(savedJob.load(), null);
  delete globalThis.sessionStorage;
});
