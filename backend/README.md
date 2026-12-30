# probsim backend

Flask + NumPy engine for Monte Carlo probability simulations, built around:

    Generator -> sample path (X1..Xn) -> Statistic f -> Y = f(path) -> repeated trials -> empirical distribution of Y

## Setup

    pip install -e ".[dev]"             # numpy, flask, pytest, scipy (scipy is only a test oracle)

## Compiled Markov kernel (optional)

    pip install -e ".[fast]"            # Numba

The Markov chain's time loop exists twice (`builtin/generators/markov_kernel.py`): a NumPy version and a
Numba-compiled one. Both use the same uniforms and give bit-identical results; only the speed differs.
The environment variable `PROBSIM_KERNEL` selects one, once per process: `auto` (default: Numba if usable),
`numpy`, or `numba` (fail at start-up if it cannot be used). The web app compiles the kernel when it starts
(about 0.3-0.5 s). If no Numba cache directory is writable it compiles without a cache and logs a warning;
`NUMBA_CACHE_DIR` sets the location. Check which backend is in use with:

    python -c "from probsim.builtin.generators import markov_kernel as k; print(k.warm_up())"

## Run the tests

    PYTHONPATH=src:examples python -m unittest discover -s tests -v
    # or, equivalently:
    pytest

## Run the server

    FLASK_APP=probsim.web:create_app FLASK_ENV=development flask run --port 5000   # dev
    gunicorn 'wsgi:app'                                                             # prod (from backend/, src/ on PYTHONPATH)

## Admission by predicted run time

Experiments are accepted by predicted seconds (`Limits.max_seconds`, default 20, `None` = off), not by
element count. `service/time_model.py` adds up sampling, statistic, per-trial analysis, example paths and
theory, using the coefficients in `service/time_coefficients.py`. The web app's `/experiments/validate`
returns `predicted_seconds`. Path length and trial limits still apply.

**Calibrate on the machine that serves requests** (and after upgrading NumPy, Numba or a kernel), idle.
The built-in defaults come from a Linux development machine; on another machine they can be off by 3x.

    python benchmarks/calibrate.py --out coefficients.local.json --verify
    PROBSIM_TIME_COEFFICIENTS=coefficients.local.json gunicorn -w 4 'wsgi:app'

(PowerShell: `$env:PROBSIM_TIME_COEFFICIENTS="coefficients.local.json"`.) `*.local.json` is ignored by git.
`--verify` exits with code 1 if any case is off by more than 2x; with `PROBSIM_KERNEL=numpy` it checks the
NumPy kernel.

`--verify` counts times below 0.1 s as 0.1 s: admission does not
depend on them. When adding a built-in distribution, statistic or generator, add it to the calibration.
Third-party plugins are estimated from `work_per_trial` with a generic coefficient, without the factor-2
claim; the deadline protects against a wrong estimate.

## Concurrent heavy runs

Accepted experiments that run at the same time share the CPU and can all miss the deadline, so a run predicted
to take longer than `Limits.heavy_seconds` (2 s) has to hold a slot. If none is free the request is answered at
once with 429 `server_busy` and `Retry-After`; nothing is queued (a job queue is the next step, ADR 0003).
Light runs, cached results, `validate` and `trace` need no slot. `heavy_seconds=None` switches the limit off.

**Number of slots**: `Limits.heavy_slots`, else `PROBSIM_HEAVY_SLOTS`, else CPUs − 1 (at least 1). "CPUs" is the
smaller of the CPU affinity (`taskset`, cpuset) and the cgroup bandwidth quota (`docker --cpus`, Kubernetes CPU
limits), rounded down. Check it in the environment that serves requests:

    python -c "from probsim.service import slots as s; print(s.available_cpus(), s.configured_capacity())"

Set `PROBSIM_HEAVY_SLOTS` lower where logical CPUs overstate the machine (hyper-threading, Windows job limits,
several servers on one host); the default counts logical CPUs and has not been load-tested on a multi-core host.

**Workers**: keep more gunicorn workers than slots, or heavy runs can occupy every worker and small requests
wait for them. `gunicorn.conf.py` (loaded automatically from `backend/`) uses `max(4, slots + 2)` workers and
warns if `-w` sets fewer than slots + 1.

**State**: the slots are rows of a small SQLite file shared by the worker processes, by default in the temporary
directory; set `PROBSIM_SLOTS_DB` to put it elsewhere (a local disk, not a network share; all workers must see the
same file). A slot is released when the run ends in any way. If a process is killed, its slot is freed when the
lease (deadline + 15 s = 40 s) expires; until then `Retry-After` can be too short. A third-party plugin that
overruns the deadline by more than 15 s can lose its lease and let one extra run in.

## Asynchronous jobs

For experiments that should not keep a request open (the UI still uses `POST /api/v1/experiments`):

| request | answer |
|---|---|
| `POST /api/v1/jobs` (same body as `/experiments`) | 202, the job, `Location` header. Invalid or over-budget requests fail as they do directly |
| `GET /api/v1/jobs/<id>` | `status` (`queued`, `running`, `succeeded`, `failed`, `cancelled`), `progress`, `seed`, `error`, `expires` |
| `GET /api/v1/jobs/<id>/result` | the same payload as `/experiments`; 409 `job_not_finished` / `cancelled`; a failed job answers with its error |
| `DELETE /api/v1/jobs/<id>` | cancel: 200 if it was queued (or already finished, unchanged), 202 if running |

Errors: 404 `job_not_found`, 410 `job_expired` (a finished job is readable for `Limits.job_ttl_seconds`, 1 h),
429 `server_busy` when `Limits.max_queued_jobs` (20) are waiting.

Jobs are computed by separate processes (`python -m probsim.service.job_runner`) that the web app starts on
demand, at most one per heavy-run slot; each job holds a slot while it runs, under the same time budget and
deadline as a direct run. No extra service has to be started. The job table is a SQLite file
(`PROBSIM_JOBS_DB`, default in the temporary directory; a local disk, shared by all workers of one host).
Runner output goes to the server's log. A runner that is killed leaves its job `failed` (`job_interrupted`)
after 40 s; jobs are not re-run automatically. Runners finish the queue even if the web server stops.
There is no authentication: whoever knows a job id can read and cancel that job.

## Deadline and cancellation

The service stops a run or trace after `Limits.deadline_seconds` (default 25 s, `None` = off) and returns
HTTP 422 `deadline_exceeded` without any partial result. Keep it below gunicorn's `--timeout` (default 30 s).

In a script or worker, pass a `RunControl`:

    control = RunControl(timeout=10, on_progress=lambda done, total: ...)
    experiment.run(control=control)      # control.cancel() from another thread stops it

Stopping is cooperative: the engine checks before every logical block and before analysing the results.
A plugin whose single block can take seconds should call `probsim.core.checkpoint()` inside its loop;
one that does not can overrun the deadline by the length of a block. The HTTP API cannot cancel a running
request (closing the browser tab does not stop it); that needs the job API planned in P4.

## Layers (dependencies point downward only)

    web/       Flask: parse JSON, call service, map errors             (knows HTTP)
    service/   admission limits, seeds, caching, JSON payloads         (knows requests)
    builtin/   built-in generators, statistics, distributions, theory  (plugins)
    core/      Generator / Statistic / Experiment / results contracts  (pure NumPy, no I/O)

`core` has no dependency on anything above it, so `Experiment` runs unchanged in a notebook,
a test, or a background worker — not just behind Flask.

## Writing a plugin (no core changes)

```python
from dataclasses import dataclass
import numpy as np
from probsim.core import Statistic, PathBatch, Params, param
from probsim.registries import statistics

@statistics.register
class Median(Statistic):
    id, display_name, description = "median", "Median", "Middle value of the path."

    def compute(self, batch: PathBatch) -> np.ndarray:
        return np.median(batch.values, axis=1)
```

Rules plugins must follow:

* a **Generator** draws randomness only from the `rng` it is given (never global state), and
  `sample(n, trials, rng)` returns all `trials` paths in one batched call. Its result must depend only
  on `(n, trials, rng state)` and its parameters. A new generator needs nothing else: the defaults are
  the safe ones (see below and `docs/reproducibility.md`);
* a **Statistic** is row-wise: `Y[i]` may depend only on path `i`, since the engine processes
  trials in blocks and may recompute a single row later (`Experiment.trial`). It must also be
  bit-for-bit independent of how many rows are computed together (use per-row `axis=1` reductions);
* optional, for generators that know more about their sampling (**RNG layout**, `docs/reproducibility.md`):
  `rng_prefix_stable = True` if `sample(n, k, rng)` is the first `k` rows of `sample(n, B, rng)`
  (assert it with `probsim.core.check_prefix_stability` first; the default `False` is always correct,
  it only costs extra sampling for partial blocks), and `elements_per_trial(n)` (defaults to
  `work_per_trial(n)`) which fixes the logical block size. Changing `elements_per_trial` of an existing
  generator changes its results, so bump its `version`;
* parameters are declared as a frozen `Params` dataclass (see `core/params.py`); the JSON Schema
  used by the frontend's auto-generated form is derived from it automatically.

To ship a plugin as an installable package rather than editing `probsim.builtin`, declare entry
points — see `examples/probsim_extras/pyproject.toml`:

```toml
[project.entry-points."probsim.generators"]
random_walk = "probsim_extras:RandomWalk"
```

After `pip install`, `load_all_plugins()` discovers it automatically and it appears in
`GET /api/v1/catalog` — and therefore in the UI — with no other code changes.

## Optional: closed-form theory

A `(generator_id, statistic_id)` pair can register an exact or approximate law in
`builtin/theory.py` via `@theory.rule(...)`. This is the one place a generator and a statistic
are allowed to know about each other; neither plugin itself does. If no rule matches, the API
simply omits `theory` from the response and the UI shows the Monte Carlo estimate with its
uncertainty — the honest answer when no closed form is registered.
