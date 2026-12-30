# probsim

Browser-based probability simulation: **Generator → sample path → Statistic → Y → repeated trials → empirical distribution of Y**.

    backend/    Flask + NumPy engine, plugin system, tests   (Python >= 3.10)
    frontend/   React + Recharts, generated from the backend catalog

## Run

    cd backend
    pip install -e ".[dev]"            # add ".[dev,fast]" for the compiled Markov kernel (Numba)
    PYTHONPATH=src python -m unittest discover -s tests -v     # or: pytest
    FLASK_APP=probsim.web:create_app flask run --port 5000      # dev
    gunicorn 'wsgi:app'                                         # prod (install ".[prod,fast]", see below)

    cd ../frontend && npm install && npm run dev

Results are reproducible bit for bit for the same spec, seed, RNG layout and NumPy version, whatever the server's
chunking or number of workers: see `docs/reproducibility.md`.

**Markov chains in production: install `fast`.** With Numba the time loop is compiled (the largest Markov experiment
the server accepts takes about 1 s). Without it the NumPy version gives the same numbers but can take longer than
gunicorn's 30 s timeout.

An experiment predicted to take longer than 20 s (`Limits.max_seconds`) is rejected before it starts (422
`limit_exceeded`). The prediction uses coefficients measured on one machine; calibrate on the server and set
`PROBSIM_TIME_COEFFICIENTS` (`backend/README.md`). A run or trace that takes longer than 25 s (`Limits.deadline_seconds`) is stopped and answered with HTTP 422,
`{"error": {"code": "deadline_exceeded", ...}}`. Keep the deadline below the web server's request timeout.

Runs predicted to take more than 2 s ("heavy") are limited to CPUs − 1 (at least 1) at a time across all worker
processes; the others get HTTP 429 `server_busy` with a `Retry-After` header. CPUs means what the process may use
(affinity and cgroup quota); `PROBSIM_HEAVY_SLOTS` overrides the number. Use more gunicorn workers than slots:
`gunicorn 'wsgi:app'` from `backend/` does so (`gunicorn.conf.py`), an explicit `-w` overrides it.

## Layers (dependencies point downward only)

    web/       Flask: parse JSON, call service, map errors             (knows HTTP)
    service/   admission limits, seeds, caching, JSON payloads         (knows requests)
    builtin/   built-in generators, statistics, distributions, theory  (plugins)
    core/      Generator / Statistic / Experiment / results contracts  (pure NumPy)

`core` imports nothing from the layers above it, so the engine runs unchanged in a notebook or a job worker.

## Writing a plugin (no core changes)

    from dataclasses import dataclass
    from probsim.core import Statistic, PathBatch, Params, param
    from probsim.registries import statistics

    @statistics.register
    class Median(Statistic):
        id, display_name, description = "median", "Median", "Middle value of the path."
        def compute(self, batch: PathBatch):
            return np.median(batch.values, axis=1)

Package it with entry points (see `backend/examples/probsim_extras/pyproject.toml`) and it appears
in the catalog and UI after `pip install`.

Rules for plugins: generators use only the `rng` they are given; statistics are row-wise
(`Y[i]` depends only on path `i`); parameters are a frozen `Params` dataclass, from which the UI form is generated.

## Built-in plugins

| kind | ids |
|---|---|
| generators | `iid`, `without_replacement`, `markov` |
| distributions | `normal`, `exponential`, `uniform`, `poisson`, `bernoulli`, `finite_discrete`, `cauchy` |
| statistics | `sum`, `mean`, `variance`, `std`, `median`, `minimum`, `maximum`, `range`, `first_value`, `last_value`, `count_of`, `ci_covers_mean` |

Teaching highlights: `ci_covers_mean` with `sigma` left empty shows the z-interval under-covering for small n
(the average of Y *is* the coverage probability); `cauchy` + `mean` shows the law of large numbers failing;
`without_replacement` + `mean` shows the finite-population correction. When every Y is 0 or 1 the summary
also reports a Wilson 95% interval for P(Y=1), which stays inside [0, 1] for rare events.

## Tests

    backend:   253 tests (unittest/pytest) - statistics checked against exact formulas and SciPy;
               38 pin down bit-for-bit reproducibility (see docs/reproducibility.md);
               21 check every built-in distribution (moments, density, sampler fit) against SciPy;
               40 check all 11 theory rules against exact enumeration and Monte Carlo;
               5 keep the benchmark harness working;
               12 check that the NumPy and Numba Markov kernels return the numbers of the old loop
               (3 of them need Numba and are skipped without it);
               18 cover the deadline, cancellation and progress hooks;
               14 cover the run-time prediction and time-based admission;
               27 cover the limit on concurrent heavy runs;
               17 are contract tests of the job API

    benchmarks: `python backend/benchmarks/bench.py` (see docs/benchmarks.md; design decision: docs/adr/0002-compute-architecture.md)
    frontend:  not run in a browser; components were bundled with esbuild and server-rendered
               against real API responses (62 checks) using a stub for Recharts.

Verified environments (OS / Python / NumPy / Flask / SciPy / Node / npm / Vite): see `docs/environment.md`.
