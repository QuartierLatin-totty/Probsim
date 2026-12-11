import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client.js";

/** Runs an experiment; starting a new run cancels the previous request. */
export function useExperiment() {
  const [state, setState] = useState({ status: "idle", result: null, error: null });
  const ctrl = useRef(null);

  const run = useCallback(async (spec) => {
    ctrl.current?.abort();
    ctrl.current = new AbortController();
    setState((s) => ({ ...s, status: "running", error: null }));
    try {
      const result = await api.run(spec, ctrl.current.signal);
      setState({ status: "done", result, error: null });
    } catch (error) {
      if (error.name === "AbortError") return;
      setState((s) => ({ ...s, status: "error", error }));
    }
  }, []);

  useEffect(() => () => ctrl.current?.abort(), []);
  return { ...state, run };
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
