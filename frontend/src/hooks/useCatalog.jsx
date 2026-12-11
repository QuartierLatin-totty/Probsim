import { createContext, useContext, useEffect, useState } from "react";
import { api } from "../api/client.js";

export const CatalogContext = createContext(null);
export const useCatalog = () => useContext(CatalogContext);

/** Loads generators / statistics / distributions once; everything in the UI is driven by it. */
export function CatalogProvider({ children }) {
  const [state, setState] = useState({ status: "loading", catalog: null, error: null });

  useEffect(() => {
    const ctrl = new AbortController();
    api
      .catalog(ctrl.signal)
      .then((catalog) => setState({ status: "ready", catalog, error: null }))
      .catch((error) => error.name !== "AbortError" && setState({ status: "error", catalog: null, error }));
    return () => ctrl.abort();
  }, []);

  return <CatalogContext.Provider value={state}>{children}</CatalogContext.Provider>;
}
