"""Measure the coefficients of the run-time model and check its accuracy (P3-02).

    cd backend
    python benchmarks/calibrate.py --out coefficients.local.json --verify   # calibrate, then check (minutes)
    python benchmarks/calibrate.py --verify                                 # check the current coefficients
    python benchmarks/calibrate.py --write-defaults                         # maintainers: rewrite the defaults

A server uses the written file when ``PROBSIM_TIME_COEFFICIENTS`` names it. Run this on the machine
that serves requests, idle. ``PROBSIM_KERNEL`` does not matter for measuring
(both Markov kernels are measured if Numba is installed); for ``--verify`` it selects the kernel.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import pprint
import statistics as stdlib_statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]

import numpy as np  # noqa: E402

from probsim.builtin import load_builtin_plugins  # noqa: E402
from probsim.builtin.generators import markov_kernel  # noqa: E402
from probsim.core import ComponentRef, Experiment, rng_layout  # noqa: E402
from probsim.registries import generators, statistics, theory  # noqa: E402
from probsim.service import time_model  # noqa: E402

load_builtin_plugins()
TARGET = ROOT / "src" / "probsim" / "service" / "time_coefficients.py"
FLOOR = 0.1  # seconds: below this, admission does not depend on the prediction


def typical(fn, repeat=5):
    """Median, not minimum: a request is served at the machine's usual speed, not its best."""
    fn()  # warm-up
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return stdlib_statistics.median(times)


def gen(id_, **p):
    return generators.create(ComponentRef(id_, p))


def iid(dist, **p):
    return gen("iid", distribution={"id": dist, "params": p})


def stat(id_, **p):
    return statistics.create(ComponentRef(id_, p))


def markov(k):
    return gen("markov", transition_matrix=[[1 / k] * k] * k, state_values=list(range(k)))


def finite(m):
    return iid("finite_discrete", values=list(range(m)), probs=[1 / m] * m)


def sample_time(g, n, trials):
    return typical(lambda: g.sample(n, trials, rng_layout.block_rng(1, 0)))


def per_element(g, n=100, trials=20_000):
    return sample_time(g, n, trials) / (n * trials)


def markov_coefficients(kernel):
    os.environ[markov_kernel.ENV_VAR] = kernel
    markov_kernel.reset()
    n1, n2, b2, b3 = 100_000 if kernel == "numpy" else 1_000_000, 100, 10_000, 1_000
    one = sample_time(markov(2), n1, 1) / n1                # one trial: per-step overhead + one update
    wide = sample_time(markov(2), n2, b2) / (n2 - 1)        # many trials, 2 states
    states = sample_time(markov(20), n2, b3) / (n2 - 1)     # 20 states
    q2 = max((wide - one) / (b2 - 1), 1e-10)
    step = max(one - q2, 0.0)
    q20 = max((states - step) / b3, q2)
    per_state = (q20 - q2) / 18
    return {"step": step, "trial_step": max(q2 - 2 * per_state, 0.0), "trial_step_state": per_state}


def measure():
    c = {"unknown_element": 2e-8}
    c["iid"] = {d: per_element(iid(d)) for d in ("normal", "exponential", "uniform", "cauchy", "bernoulli")}
    p1, p9 = per_element(iid("poisson", rate=1.0)), per_element(iid("poisson", rate=9.0))
    c["poisson_per_rate"] = max((p9 - p1) / 8, 0.0)
    c["poisson_base"] = max(p1 - c["poisson_per_rate"], 0.0)
    c["poisson_large"] = per_element(iid("poisson", rate=100.0))
    f2, f1000 = per_element(finite(2)), per_element(finite(1000))
    c["finite_per_log2"] = max((f1000 - f2) / (np.log2(1001) - np.log2(3)), 0.0)
    c["finite_base"] = max(f2 - c["finite_per_log2"] * np.log2(3), 0.0)

    c["wo_item"] = sample_time(gen("without_replacement", range_size=1000), 1, 2000) / (2000 * 1000)
    c["wo_item_large"] = sample_time(gen("without_replacement", range_size=1_000_000), 1, 1) / 1_000_000
    full = sample_time(gen("without_replacement", range_size=1000), 1000, 1000) / 1000
    c["wo_draw"] = max(full / 1000 - c["wo_item"], 1e-10)

    # Integer paths are converted to float by some statistics, so they have their own table.
    batches = {"statistic": iid("normal"), "statistic_integer": iid("poisson", rate=4.0)}
    for table, source in batches.items():
        batch = source.sample(100, 20_000, rng_layout.block_rng(1, 0))
        c[table] = {}
        for sid in ("sum", "mean", "variance", "std", "median", "minimum", "maximum", "range", "first_value",
                    "last_value", "count_of", "ci_covers_mean"):
            s = stat(sid)
            c[table][sid] = typical(lambda: s.compute(batch)) / batch.values.size

    short = iid("normal").sample(100_000, 5, rng_layout.block_rng(1, 0))
    c["running_variance_step"] = typical(lambda: stat("variance").running(short), 3) / 100_000
    c["running_element"] = typical(lambda: stat("maximum").running(short)) / short.values.size

    g, s, trials = iid("normal"), stat("mean"), 1_000_000
    run = typical(lambda: Experiment(g, s, 1, trials, 1).run(n_examples=0))
    c["per_trial"] = max(run - sample_time(g, 1, trials) - trials * c["statistic"]["mean"], 0.0) / trials
    c["base"] = typical(lambda: Experiment(g, s, 1, 1, 1).run(n_examples=1))

    m = markov(2)
    steps = 200_000
    c["theory_markov_step"] = typical(lambda: theory.lookup(m, stat("mean"), steps), 3) / steps

    kernels = ["numpy"] + (["numba"] if importlib.util.find_spec("numba") else [])
    previous = os.environ.get(markov_kernel.ENV_VAR)
    c["markov"] = {k: markov_coefficients(k) for k in kernels}
    c["markov"].setdefault("numba", c["markov"]["numpy"])
    if previous is None:
        os.environ.pop(markov_kernel.ENV_VAR, None)
    else:
        os.environ[markov_kernel.ENV_VAR] = previous
    markov_kernel.reset()
    return _round(c)


def _round(v):
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    return float(f"{v:.3g}")


def write(c):
    head = ('"""Coefficients (seconds) of ``time_model``. Generated by ``benchmarks/calibrate.py --write``.\n\n'
            f"Machine: {platform.platform()}, {os.cpu_count()} logical CPU(s), Python {platform.python_version()}, "
            f"NumPy {np.__version__}.\n" '"""\n')
    TARGET.write_text(head + "\nCOEFFICIENTS = " + pprint.pformat(c, width=100, sort_dicts=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------- verification


def grid():
    """(label, generator, statistic, n, trials): all families and statistics, ordinary and extreme shapes."""
    cases = []
    add = lambda label, g, s, n, t: cases.append((label, g, s, n, t))
    for d, p in (("normal", {}), ("exponential", {}), ("uniform", {}), ("cauchy", {}), ("bernoulli", {}),
                 ("poisson", {"rate": 0.5}), ("poisson", {"rate": 8.0}), ("poisson", {"rate": 1000.0})):
        add(f"iid {d} {p}", iid(d, **p), stat("mean"), 100, 200_000)
    add("iid finite die", finite(6), stat("sum"), 100, 200_000)
    add("iid finite 1000", finite(1000), stat("sum"), 100, 100_000)
    for sid in ("sum", "variance", "std", "median", "minimum", "maximum", "range", "first_value", "last_value",
                "count_of", "ci_covers_mean"):
        add(f"statistic {sid}", iid("normal"), stat(sid), 200, 100_000)
    add("many short trials", iid("normal"), stat("mean"), 1, 2_000_000)
    add("many short trials median", iid("normal"), stat("median"), 5, 2_000_000)
    add("long paths", iid("normal"), stat("mean"), 1_000_000, 100)
    add("long paths running variance", iid("normal"), stat("variance"), 1_000_000, 10)
    for size, n, t in ((10, 10, 500_000), (1000, 500, 50_000), (100_000, 100, 2_000), (1_000_000, 100, 100), (100_000, 100_000, 500)):
        add(f"without replacement N={size}", gen("without_replacement", range_size=size), stat("mean"), n, t)
    for k, n, t in ((2, 30, 2_000_000), (2, 1000, 20_000), (2, 100_000, 100), (2, 100_000, 1000), (2, 1_000_000, 20),
                    (10, 1000, 10_000), (100, 1000, 1000), (100, 100_000, 10), (1, 10_000, 2000)):
        add(f"markov k={k}", markov(k), stat("count_of", target="0"), n, t)
    add("markov variance long", markov(2), stat("variance"), 500_000, 6)
    return cases


def measure_run(g, s, n, trials):
    """Median of three runs; a run longer than 2 s is measured once."""
    e = Experiment(g, s, n, trials, 1)
    times = []
    while len(times) < 3 and not (times and times[0] > 2):
        t = time.perf_counter()
        e.run(n_examples=5)
        theory.lookup(g, s, n)
        times.append(time.perf_counter() - t)
    return stdlib_statistics.median(times)


def verify(budget: float) -> float:
    kernel = markov_kernel.warm_up()
    print(f"kernel: {kernel}\n{'case':34s} {'n':>9s} {'trials':>9s} {'predicted':>10s} {'measured':>9s} {'ratio':>6s}")
    worst = 1.0
    for label, g, s, n, trials in grid():
        predicted = time_model.estimate_seconds(g, s, n, trials)
        if predicted > 2 * budget:  # the server rejects it: measuring would only take long
            print(f"{label:34s} {n:9d} {trials:9d} {predicted:10.3f}  (rejected, not measured)", flush=True)
            continue
        measured = measure_run(g, s, n, trials)
        ratio = max(predicted, FLOOR) / max(measured, FLOOR)
        ratio = max(ratio, 1 / ratio)
        worst = max(worst, ratio)
        print(f"{label:34s} {n:9d} {trials:9d} {predicted:10.3f} {measured:9.3f} {ratio:6.2f}{'  > 2' if ratio > 2 else ''}", flush=True)
    print(f"\nworst ratio (times below {FLOOR} s count as {FLOOR} s): {worst:.2f}")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", metavar="FILE", help="measure and write the coefficients as JSON")
    ap.add_argument("--write-defaults", action="store_true", help="measure and rewrite time_coefficients.py")
    ap.add_argument("--coefficients", metavar="FILE", help="verify this file instead of the current ones")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--budget", type=float, default=20.0)
    args = ap.parse_args(argv)
    if args.out or args.write_defaults or not args.verify:
        c = measure()
        if args.out:
            Path(args.out).write_text(json.dumps(c, indent=1) + "\n", encoding="utf-8")
            args.coefficients = args.out
            print(f"written: {args.out}")
        if args.write_defaults:
            write(c)
            print(f"written: {TARGET}")
        if not (args.out or args.write_defaults):
            pprint.pprint(c, width=100, sort_dicts=False)
    if not args.verify:
        return 0
    if args.coefficients:
        os.environ[time_model.ENV_VAR] = str(Path(args.coefficients).resolve())
    print(f"coefficients: {os.environ.get(time_model.ENV_VAR) or 'built-in defaults'}")
    return 0 if verify(args.budget) <= 2 else 1


if __name__ == "__main__":
    sys.exit(main())
