// Following an asynchronous experiment (job API). Framework-free, so it can be unit tested with node.
import { ApiError } from "../api/client.js";

export const POLL_MS = 500;
const MAX_FAILURES = 6; // consecutive failed polls (server restarting, network blip) before giving up
const KEY = "probsim.job";

/** The job of this tab, kept so that a reload can pick it up again. Storage may be unavailable. */
export const savedJob = {
  load() {
    try {
      const value = JSON.parse(globalThis.sessionStorage.getItem(KEY));
      return value && typeof value.id === "string" && value.spec ? value : null;
    } catch {
      return null;
    }
  },
  save(id, spec) {
    try {
      globalThis.sessionStorage.setItem(KEY, JSON.stringify({ id, spec }));
    } catch {
      /* private mode or quota: only the restore after a reload is lost */
    }
  },
  clear() {
    try {
      globalThis.sessionStorage.removeItem(KEY);
    } catch {
      /* see save */
    }
  },
};

function pause(ms, signal) {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(new DOMException("aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", abort);
      resolve();
    }, ms);
    if (signal?.aborted) abort();
    else signal?.addEventListener("abort", abort, { once: true });
  });
}

/** Poll until the job ends. Resolves with the result, or null if it was cancelled. */
export async function followJob(api, id, { signal, onStatus = () => {}, sleep = pause } = {}) {
  let failures = 0;
  for (;;) {
    try {
      const job = await api.job(id, signal);
      onStatus(job);
      if (job.status === "succeeded") return await api.jobResult(id, signal);
      if (job.status === "cancelled") return null;
      if (job.status === "failed") throw new ApiError(job.error.message, job.error.code, job.error.details);
      failures = 0;
    } catch (error) {
      const transient = error.code === "network_error" || error.status >= 500;
      if (!transient || ++failures >= MAX_FAILURES) throw error;
    }
    await sleep(POLL_MS, signal);
  }
}
