import { fmt, fmtInt } from "../lib/format.js";

/** Empirical estimates with their Monte Carlo uncertainty, next to theory when it exists. */
export default function SummaryTable({ summary: s, theory, meta }) {
  const z = theory?.z_mean;
  const consistent = z != null && Math.abs(z) < 3;
  return (
    <section className="summary" aria-label="Summary">
      <dl>
        <div><dt>trials</dt><dd>{fmtInt(s.count)}</dd></div>
        <div>
          <dt>empirical mean of Y</dt>
          <dd>{fmt(s.mean, 5)} <small>± {fmt(1.96 * s.mcse, 2)} (95% CI)</small></dd>
        </div>
        {s.wilson95 && (
          <div>
            <dt>P(Y = 1), Wilson 95% interval</dt>
            <dd>{fmt(s.mean, 4)} <small>[{fmt(s.wilson95[0], 3)}, {fmt(s.wilson95[1], 3)}]</small></dd>
          </div>
        )}
        <div><dt>empirical variance of Y</dt><dd>{fmt(s.variance, 5)}</dd></div>
        <div><dt>standard deviation</dt><dd>{fmt(s.std, 5)}</dd></div>
        <div><dt>range</dt><dd>{fmt(s.min)} … {fmt(s.max)}</dd></div>
        <div><dt>median (5% – 95%)</dt><dd>{fmt(s.quantiles["0.5"])} <small>({fmt(s.quantiles["0.05"])} – {fmt(s.quantiles["0.95"])})</small></dd></div>
      </dl>

      {theory ? (
        <div className="theory">
          <h3>Theory</h3>
          <p>{theory.description}</p>
          <dl>
            {theory.mean != null && <div><dt>E[Y]</dt><dd>{fmt(theory.mean, 5)}</dd></div>}
            {theory.variance != null && <div><dt>Var[Y]</dt><dd>{fmt(theory.variance, 5)}</dd></div>}
            {z != null && (
              <div>
                <dt>simulation vs theory</dt>
                <dd className={consistent ? "ok" : "warn"}>
                  z = {fmt(z, 3)} — {consistent ? "consistent" : "unlikely by chance: check the setup"}
                </dd>
              </div>
            )}
          </dl>
          {theory.notes && <p className="hint">{theory.notes}</p>}
        </div>
      ) : (
        <p className="hint">
          No closed form is registered for this combination, so the simulation <em>is</em> the answer. Its
          uncertainty is the ± above; quadruple the trials to halve it.
        </p>
      )}
      <p className="hint meta">
        seed {meta.seed ?? ""} · {meta.elapsed_seconds}s · engine {meta.engine_version}
      </p>
    </section>
  );
}
