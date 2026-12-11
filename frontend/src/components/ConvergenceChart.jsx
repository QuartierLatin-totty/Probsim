import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmt } from "../lib/format.js";

const MIN_K_FOR_BAND = 20; // earlier bands are so wide they flatten the plot

/** Running mean of Y over the first k trials, with a 95% band that should shrink like 1/sqrt(k). */
export default function ConvergenceChart({ convergence: c, theoryMean }) {
  const data = c.k.map((k, i) => ({
    k,
    mean: c.mean[i],
    band: k >= MIN_K_FOR_BAND && c.lo[i] != null ? [c.lo[i], c.hi[i]] : null,
  }));
  const late = data.filter((d) => d.band);
  const values = late.flatMap((d) => d.band).concat(theoryMean != null ? [theoryMean] : []);
  const lo = values.length ? Math.min(...values) : "auto";
  const hi = values.length ? Math.max(...values) : "auto";
  const pad = values.length ? (hi - lo || Math.abs(hi) || 1) * 0.1 : 0;
  const domain = values.length ? [lo - pad, hi + pad] : ["auto", "auto"];

  return (
    <figure className="chart">
      <figcaption>Monte Carlo convergence: running mean of Y</figcaption>
      <ResponsiveContainer width="100%" height={280}>
        <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
          <CartesianGrid stroke="var(--rule)" />
          <XAxis dataKey="k" type="number" scale="log" domain={["dataMin", "dataMax"]}
                 tickFormatter={(v) => fmt(v, 2)} label={{ value: "trials k (log scale)", position: "insideBottom", offset: -2 }} />
          <YAxis width={56} type="number" domain={domain} allowDataOverflow tickFormatter={(v) => fmt(v, 3)} />
          <Tooltip formatter={(v, n) => [Array.isArray(v) ? `${fmt(v[0])} … ${fmt(v[1])}` : fmt(v), n]} labelFormatter={(k) => `k = ${k}`} />
          <Area dataKey="band" name="95% band" stroke="none" fill="var(--sim)" fillOpacity={0.18} isAnimationActive={false} connectNulls />
          <Line dataKey="mean" name="running mean" stroke="var(--sim)" strokeWidth={2} dot={false} isAnimationActive={false} />
          {theoryMean != null && (
            <ReferenceLine y={theoryMean} stroke="var(--theory)" strokeDasharray="6 4" label={{ value: "theory", fill: "var(--theory)", position: "right" }} />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </figure>
  );
}
