import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client.js";
import { followJob, savedJob } from "../lib/jobs.js";

/**
 * Runs an experiment. Light ones are a single request. Those the server calls heavy become a job:
 * `job` then holds its progress, `cancel` stops it, and a reload of the tab picks it up again.
 */
export function useExperiment() {
  const [state, setState] = useState({ status: "idle", result: null, error: null, job: null });
  const ctrl = useRef(null);
  const jobId = useRef(null);

  const begin = useCallback(() => {
    ctrl.current?.abort();
    ctrl.current = new AbortController();
    jobId.current = null;
    setState((s) => ({ ...s, status: "running", error: null, job: null }));
    return ctrl.current.signal;
  }, []);

  const follow = useCallback(async (id, signal) => {
    jobId.current = id;
    const onStatus = (job) => setState((s) => ({ ...s, job }));
    const result = await followJob(api, id, { signal, onStatus });
    if (result === null) {
      savedJob.clear();
      setState((s) => ({ ...s, status: "cancelled", job: null }));
    } else {
      setState({ status: "done", result, error: null, job: null }); // stays saved: a reload shows it again
    }
  }, []);

  const fail = useCallback((error) => {
    if (error.name === "AbortError") return;
    // Keep the job if the server was merely unreachable: a reload can still pick it up.
    if (error.code !== "network_error") savedJob.clear();
    setState((s) => ({ ...s, status: "error", error, job: null }));
  }, []);

  const run = useCallback(async (spec) => {
    const signal = begin();
    savedJob.clear();
    try {
      const info = await api.validate(spec, signal);
      if (!info.use_job) {
        const result = await api.run(spec, signal);
        setState({ status: "done", result, error: null, job: null });
        return;
      }
      const job = await api.submitJob(spec, signal);
      savedJob.save(job.id, spec);
      setState((s) => ({ ...s, job }));
      await follow(job.id, signal);
    } catch (error) {
      fail(error);
    }
  }, [begin, follow, fail]);

  const cancel = useCallback(async () => {
    const id = jobId.current;
    if (!id) return;
    setState((s) => (s.job ? { ...s, job: { ...s.job, cancel_requested: true } } : s));
    try {
      await api.cancelJob(id);
    } catch (error) {
      // the polling loop reports what really happened to the job
      console.warn("cancel failed", error);
    }
  }, []);

  useEffect(() => {
    const saved = savedJob.load();
    if (saved) follow(saved.id, begin()).catch(fail);
    return () => ctrl.current?.abort(); // stop polling; the job itself keeps running
  }, [begin, follow, fail]);

  return { ...state, run, cancel };
}

/** Debounced pre-flight validation: tells the user *before* running that a pair is incompatible. */
export function usePreflight(spec, delay = 300) {
  const [state, setState] = useState({ status: "idle", info: null, error: null });
  const key = JSON.stringify(spec);

  useEffect(() => {
    if (!spec) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      api
        .validate(spec, ctrl.signal)
        .then((info) => setState({ status: "ok", info, error: null }))
        .catch((error) => error.name !== "AbortError" && setState({ status: "invalid", info: null, error }));
    }, delay);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, delay]);

  return state;
}
