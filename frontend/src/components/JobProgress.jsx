import { fmtInt } from "../lib/format.js";

/** Progress of a heavy experiment running as a job, with a way to stop it. */
export default function JobProgress({ job, onCancel }) {
  const { done, total } = job.progress;
  const running = job.status === "running";
  const text = job.cancel_requested
    ? "Cancelling…"
    : running
      ? `Running: ${Math.floor((100 * done) / total)}% (${fmtInt(done)} of ${fmtInt(total)} trials)`
      : job.status === "queued"
        ? "Waiting to start…"
        : "Fetching the result…";
  return (
    <div className="job">
      <progress aria-label="Experiment progress" value={running || done > 0 ? done : undefined} max={total} />
      <p className="hint" role="status">{text}</p>
      <button type="button" className="cancel" onClick={onCancel}
              disabled={job.cancel_requested || !["queued", "running"].includes(job.status)}>
        Cancel
      </button>
    </div>
  );
}
