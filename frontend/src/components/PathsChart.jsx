import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmt } from "../lib/format.js";

const COLORS = ["#2a6f97", "#c2410c", "#4d7c0f", "#7e22ce", "#b45309", "#0f766e", "#be123c", "#475569"];

/** A few complete sample paths, or (for statistics that support it) f(X_1..X_k) as k grows. */
export default function PathsChart({ examples, pathSpace }) {
  const canRun = examples.length > 0 && examples[0].running != null;
  const [mode, setMode] = useState("path");
  const showRunning = canRun && mode === "running";
  if (examples.length === 0) return null;

  const categorical = pathSpace.kind === "categorical";
  const shown = examples.slice(0, 8);
  const data = examples[0].t.map((t, i) => {
    const row = { t };
    shown.forEach((e, j) => (row[`p${j}`] = showRunning ? e.running[i] : e.path[i]));
    return row;
  });
  const labels = pathSpace.labels;
  const catTicks = categorical ? labels.map((_, i) => i) : undefined;

  return (
    <figure className="chart">
      <figcaption>
        Sample paths
        {canRun && (
          <span className="segmented" role="radiogroup" aria-label="What to plot">
            <button type="button" role="radio" aria-checked={!showRunning} onClick={() => setMode("path")}>values X<sub>t</sub></button>
            <button type="button" role="radio" aria-checked={showRunning} onClick={() => setMode("running")}>f(X<sub>1..k</sub>)</button>
          </span>
        )}
      </figcaption>
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
          <CartesianGrid stroke="var(--rule)" />
          <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} label={{ value: showRunning ? "k" : "t", position: "insideBottom", offset: -2 }} />
          <YAxis width={56} ticks={showRunning ? undefined : catTicks}
                 domain={categorical && !showRunning ? [0, labels.length - 1] : ["auto", "auto"]}
                 tickFormatter={(v) => (categorical && !showRunning ? labels[v] ?? "" : fmt(v, 3))} />
          <Tooltip formatter={(v) => (categorical && !showRunning ? labels[v] : fmt(v))} labelFormatter={(t) => `${showRunning ? "k" : "t"} = ${t}`} />
          {shown.map((e, j) => (
            <Line key={e.index} dataKey={`p${j}`} name={`trial ${e.index}  (Y = ${fmt(e.y)})`}
                  stroke={COLORS[j % COLORS.length]} strokeWidth={1.5} dot={false}
                  type={categorical && !showRunning ? "stepAfter" : "linear"} isAnimationActive={false} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </figure>
  );
}
