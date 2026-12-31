import { useMemo, useState } from "react";
import ConvergenceChart from "./components/ConvergenceChart.jsx";
import HistogramChart from "./components/HistogramChart.jsx";
import JobProgress from "./components/JobProgress.jsx";
import PathsChart from "./components/PathsChart.jsx";
import PluginSelector from "./components/PluginSelector.jsx";
import SummaryTable from "./components/SummaryTable.jsx";
import { useCatalog } from "./hooks/useCatalog.jsx";
import { useExperiment, usePreflight } from "./hooks/useExperiment.js";
import { fmtInt } from "./lib/format.js";
import { savedJob } from "./lib/jobs.js";
import { initialRef } from "./lib/schema.js";

export default function App() {
  const { status, catalog, error } = useCatalog();
  if (status === "loading") return <main className="shell"><p>Loading the catalog…</p></main>;
  if (status === "error") return <main className="shell"><p className="error-text">{error.message}</p></main>;
  return <Lab catalog={catalog} />;
}

function Lab({ catalog }) {
  // After a reload, show the settings of the job that is being picked up again.
  // Saved parameters are completed with the current defaults: the plugin may have changed since.
  const [saved] = useState(() => {
    const spec = savedJob.load()?.spec;
    if (!spec) return null;
    const restore = (entries, ref) => {
      const entry = entries.find((e) => e.id === ref?.id);
      return entry ? initialRef(entry, ref) : undefined;
    };
    return { ...spec, generator: restore(catalog.generators, spec.generator), statistic: restore(catalog.statistics, spec.statistic) };
  });
  const [generator, setGenerator] = useState(() => saved?.generator ?? initialRef(catalog.generators[0]));
  const [statistic, setStatistic] = useState(() => saved?.statistic
    ?? initialRef(catalog.statistics.find((s) => s.id === "mean") ?? catalog.statistics[0]));
  const [n, setN] = useState(saved?.n ?? 30);
  const [trials, setTrials] = useState(saved?.trials ?? 10000);
  const [seed, setSeed] = useState(saved?.seed ?? "");

  const spec = useMemo(
    () => ({ generator, statistic, n: Number(n), trials: Number(trials), seed: seed === "" ? undefined : Number(seed) }),
    [generator, statistic, n, trials, seed],
  );
  const preflight = usePreflight(spec);
  const exp = useExperiment();
  const r = exp.result;
  const genName = catalog.generators.find((g) => g.id === generator.id)?.display_name;
  const statName = catalog.statistics.find((s) => s.id === statistic.id)?.display_name;
  const canRun = preflight.status === "ok" && exp.status !== "running";

  return (
    <main className="shell">
      <header>
        <h1>Probability lab</h1>
        <ol className="pipeline" aria-label="Simulation pipeline">
          <li><small>generator</small><b>{genName}</b></li>
          <li><small>sample path</small><b>X<sub>1</sub> … X<sub>{n}</sub></b></li>
          <li><small>statistic f</small><b>{statName}</b></li>
          <li><small>repeat</small><b>{fmtInt(Number(trials))} × Y</b></li>
        </ol>
      </header>

      <div className="layout">
        <aside className="config">
          <section>
            <h2>Generator</h2>
            <PluginSelector kind="generator" value={generator} onChange={setGenerator} />
          </section>
          <section>
            <h2>Statistic</h2>
            <PluginSelector kind="statistic" value={statistic} onChange={setStatistic} />
          </section>
          <section>
            <h2>Run</h2>
            <div className="params">
              <div className="field"><label htmlFor="n">path length n</label>
                <input id="n" type="number" min="1" value={n} onChange={(e) => setN(e.target.value)} /></div>
              <div className="field"><label htmlFor="trials">trials</label>
                <input id="trials" type="number" min="1" value={trials} onChange={(e) => setTrials(e.target.value)} />
                <span className="hint">Limit: {fmtInt(catalog.limits.max_trials)}</span></div>
              <div className="field"><label htmlFor="seed">seed</label>
                <input id="seed" type="number" min="0" placeholder="random" value={seed} onChange={(e) => setSeed(e.target.value)} />
                <span className="hint">Same seed and settings give identical results.</span></div>
            </div>
            <ErrorNote error={preflight.status === "invalid" ? preflight.error : null} />
            <button className="run" disabled={!canRun} onClick={() => exp.run(spec)}>
              {exp.status === "running" ? "Running…" : "Run experiment"}
            </button>
            {exp.job && <JobProgress job={exp.job} onCancel={exp.cancel} />}
            {exp.status === "cancelled" && <p className="hint" role="status">Cancelled. No result was kept.</p>}
            <ErrorNote error={exp.error} />
          </section>
        </aside>

        <section className="results" aria-live="polite">
          {!r && exp.status !== "running" && (
            <p className="empty">Choose a generator and a statistic, then run the experiment to see the distribution of Y.</p>
          )}
          {r && (
            <>
              <SummaryTable summary={r.summary} theory={r.theory} meta={{ ...r.meta, seed: r.spec.seed }} />
              <HistogramChart histogram={r.histogram} theory={r.theory} />
              <ConvergenceChart convergence={r.convergence} theoryMean={r.theory?.mean ?? null} />
              <PathsChart examples={r.examples} pathSpace={r.path_space} />
            </>
          )}
        </section>
      </div>
    </main>
  );
}

function ErrorNote({ error }) {
  if (!error) return null;
  return (
    <div className="error" role="alert">
      <p>{error.message}</p>
      {error.details?.length > 0 && (
        <ul>
          {error.details.map((d, i) => (
            <li key={i}>{d.loc?.length ? <b>{d.loc.join(" › ")}: </b> : null}{d.message}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
