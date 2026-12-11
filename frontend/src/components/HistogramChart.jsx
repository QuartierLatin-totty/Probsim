import { Bar, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmt } from "../lib/format.js";

/** Empirical distribution of Y (bars) with the theoretical pdf/pmf overlaid when the server has one. */
export default function HistogramChart({ histogram: h, theory }) {
  const continuous = h.type === "continuous";
  const positions = continuous ? h.edges.slice(0, -1).map((e, i) => (e + h.edges[i + 1]) / 2) : h.support;
  const heights = continuous ? h.density : h.probabilities;
  const overlay = theory?.at ?? null;
  const data = positions.map((x, i) => ({
    x,
    empirical: heights[i],
    theory: overlay ? overlay[i] : null,
    count: h.counts[i],
  }));
  const yLabel = continuous ? "density" : "probability";

  return (
    <figure className="chart">
      <figcaption>Distribution of Y over the trials</figcaption>
      <ResponsiveContainer width="100%" height={320}>
        <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 0 }} barCategoryGap={continuous ? 0 : "15%"}>
          <CartesianGrid vertical={false} stroke="var(--rule)" />
          <XAxis dataKey="x" tickFormatter={(v) => fmt(v, 3)} interval="preserveStartEnd" minTickGap={28} />
          <YAxis width={56} tickFormatter={(v) => fmt(v, 2)} label={{ value: yLabel, angle: -90, position: "insideLeft", offset: 12 }} />
          <Tooltip
            formatter={(v, name) => [fmt(v, 4), name]}
            labelFormatter={(x) => `Y ≈ ${fmt(x, 4)}`}
          />
          <Bar dataKey="empirical" name="simulation" fill="var(--sim)" isAnimationActive={false} />
          {overlay && (
            <Line
              dataKey="theory"
              name={theory.exact ? "theory" : "normal approximation"}
              stroke="var(--theory)"
              strokeWidth={2}
              strokeDasharray={theory.exact ? undefined : "6 4"}
              dot={!continuous}
              type={continuous ? "monotone" : "linear"}
              isAnimationActive={false}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
      {continuous && (h.n_below > 0 || h.n_above > 0) && (
        <p className="hint">
          Heavy tails: the plot shows the central 99% window. {h.n_below + h.n_above} extreme value(s) lie outside it.
        </p>
      )}
    </figure>
  );
}
