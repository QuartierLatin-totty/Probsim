// Thin fetch wrapper. All server errors share one envelope: {error: {code, message, details}}.
const BASE = import.meta.env?.VITE_API_BASE ?? "/api/v1";

export class ApiError extends Error {
  constructor(message, code, details = [], status = 0) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.details = details; // [{loc: ["distribution","params","sigma"], message: "must be > 0"}]
    this.status = status;
  }
}

async function request(path, { method = "GET", body, signal } = {}) {
  let res;
  try {
    res = await fetch(BASE + path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError("Cannot reach the server. Is the API running?", "network_error");
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON error page */
  }
  if (!res.ok) {
    const e = data?.error;
    throw new ApiError(e?.message ?? res.statusText, e?.code ?? "http_error", e?.details ?? [], res.status);
  }
  return data;
}

export const api = {
  catalog: (signal) => request("/catalog", { signal }),
  validate: (spec, signal) => request("/experiments/validate", { method: "POST", body: spec, signal }),
  run: (spec, signal) => request("/experiments", { method: "POST", body: spec, signal }),
  submitJob: (spec, signal) => request("/jobs", { method: "POST", body: spec, signal }),
  job: (id, signal) => request(`/jobs/${id}`, { signal }),
  jobResult: (id, signal) => request(`/jobs/${id}/result`, { signal }),
  cancelJob: (id, signal) => request(`/jobs/${id}`, { method: "DELETE", signal }),
  trace: (spec, index, signal) =>
    request("/experiments/trace", { method: "POST", body: { ...spec, index }, signal }),
};
