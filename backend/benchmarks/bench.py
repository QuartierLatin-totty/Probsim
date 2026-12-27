"""Probsim benchmark harness (P3-01).

Measures how long representative experiments take (and how much memory they need) so that
performance changes can be judged with numbers instead of impressions.

    cd backend
    python benchmarks/bench.py                       # quick tier (about 10 s)
    python benchmarks/bench.py --tier standard       # quick + standard (about 1-2 min)
    python benchmarks/bench.py --tier heavy          # + the cases near the admission limits (minutes)
    python benchmarks/bench.py --tier standard --out benchmarks/results/mine.json
    python benchmarks/bench.py --tier standard --compare benchmarks/baselines/<file>.json

No environment variables are needed (the script puts ``src`` and ``examples`` on the path itself),
so the same commands work in PowerShell, cmd and bash.

Read the numbers with care: absolute times depend on the machine. Compare two runs only when
they were taken on the same machine, one after the other, and look at ratios. Do not run this in CI
as a pass/fail gate (shared runners are too noisy); use ``--compare`` by hand before and after a change.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

import numpy as np  # noqa: E402

from probsim import __version__  # noqa: E402
from probsim.builtin import load_builtin_plugins  # noqa: E402
from probsim.builtin.generators import markov_kernel  # noqa: E402
from probsim.core import ComponentRef, Experiment, RNG_LAYOUT  # noqa: E402
from probsim.registries import generators, statistics as stat_registry  # noqa: E402

load_builtin_plugins()

WEATHER = {"transition_matrix": [[0.8, 0.2], [0.4, 0.6]], "states": ["sunny", "rainy"]}
MARKOV3 = {"transition_matrix": [[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]], "state_values": [1.5, 2.5, 7.0]}


def _markov_k(k: int) -> dict:
    rows = np.random.default_rng(0).random((k, k)) + 0.05
    return {"transition_matrix": (rows / rows.sum(1, keepdims=True)).tolist(), "states": [f"s{i}" for i in range(k)]}


def iid(dist: str, **p) -> tuple[str, dict]:
    return "iid", {"distribution": {"id": dist, "params": p}}


@dataclass(frozen=True)
class Case:
    id: str
    tier: str  # quick | standard | heavy
    title: str
    generator: tuple[str, dict]
    statistic: tuple[str, dict]
    n: int
    trials: int
    api: bool = False  # run through the Flask API (adds request parsing, summary, JSON)
    notes: str = field(default="", compare=False)


MEAN, MEDIAN, SUM = ("mean", {}), ("median", {}), ("sum", {})
COUNT_A = ("count_of", {"target": "sunny"})
CASES = [
    # ---- quick: interactive-sized requests (the things a person does in the UI)
    Case("Q01", "quick", "iid normal, mean (UI default)", iid("normal"), MEAN, 30, 10_000),
    Case("Q02", "quick", "iid normal, mean, through the API", iid("normal"), MEAN, 30, 10_000, api=True, notes="includes histogram, convergence, JSON"),
    Case("Q03", "quick", "iid exponential, variance", iid("exponential"), ("variance", {"ddof": 1}), 100, 50_000),
    Case("Q04", "quick", "without replacement N=1000, sum", ("without_replacement", {"range_size": 1000}), SUM, 100, 20_000),
    Case("Q05", "quick", "Markov 2 states, count (small)", ("markov", WEATHER), COUNT_A, 30, 10_000, notes="partial block: the whole block is drawn"),
    Case("Q06", "quick", "Markov 3 numeric states, mean", ("markov", MARKOV3), MEAN, 100, 10_000),
    Case("Q07", "quick", "Markov 2 states, count, through the API", ("markov", WEATHER), COUNT_A, 30, 10_000, api=True),
    # ---- standard: up to a few seconds
    Case("S01", "standard", "iid normal, mean, 1M trials", iid("normal"), MEAN, 30, 1_000_000),
    Case("S02", "standard", "iid normal, mean, n=1000 x 200k (2e8 elements, the admission limit)", iid("normal"), MEAN, 1000, 200_000),
    Case("S03", "standard", "iid normal, median, n=1000 x 200k", iid("normal"), MEDIAN, 1000, 200_000),
    Case("S04", "standard", "iid Poisson, sum, n=100 x 500k", iid("poisson", rate=4.0), SUM, 100, 500_000),
    Case("S05", "standard", "without replacement N=1000, n=500 x 100k", ("without_replacement", {"range_size": 1000}), MEAN, 500, 100_000),
    Case("S06", "standard", "without replacement N=1e6, n=100 x 100", ("without_replacement", {"range_size": 1_000_000}), MEAN, 100, 100),
    Case("S07", "standard", "Markov 2 states, n=1000 x 4,000", ("markov", WEATHER), COUNT_A, 1000, 4_000),
    Case("S08", "standard", "Markov 2 states, n=10,000 x 1,000", ("markov", WEATHER), COUNT_A, 10_000, 1_000),
    Case("S09", "standard", "Markov 10 states, n=1000 x 2,000", ("markov", _markov_k(10)), ("count_of", {"target": "s0"}), 1000, 2_000),
    Case("S10", "standard", "Markov 2 states, n=100,000 x 10 (long paths, few trials)", ("markov", WEATHER), COUNT_A, 100_000, 10),
    # ---- heavy: 2e8 elements (the admission limit before P3-02); opt in
    Case("H01", "heavy", "Markov 2 states, n=100,000 x 100", ("markov", WEATHER), COUNT_A, 100_000, 100),
    Case("H02", "heavy", "Markov 2 states, n=100,000 x 700 (longer than gunicorn's 30 s)", ("markov", WEATHER), COUNT_A, 100_000, 700),
    Case("H03", "heavy", "Markov 2 states, n=100,000 x 1,000 (at the admission limit)", ("markov", WEATHER), COUNT_A, 100_000, 1_000),
]
TIERS = {"quick": ("quick",), "standard": ("quick", "standard"), "heavy": ("quick", "standard", "heavy")}


def build(case: Case) -> Experiment:
    g = generators.create(ComponentRef(*case.generator))
    s = stat_registry.create(ComponentRef(*case.statistic))
    return Experiment(g, s, case.n, case.trials, seed=12345)


def runner(case: Case):
    if not case.api:
        exp = build(case)
        return lambda: exp.run(n_examples=5)
    from probsim.web import create_app

    client = create_app().test_client()
    body = {"generator": {"id": case.generator[0], "params": case.generator[1]}, "statistic": {"id": case.statistic[0], "params": case.statistic[1]},
            "n": case.n, "trials": case.trials, "seed": 12345, "examples": 5}
    counter = iter(range(10**9))  # a new seed per call so the result cache cannot answer

    def call():
        resp = client.post("/api/v1/experiments", json={**body, "seed": 12345 + next(counter)})
        assert resp.status_code == 200, resp.get_json()

    return call


def elements(case: Case) -> int:
    g = generators.create(ComponentRef(*case.generator))
    return int(g.work_per_trial(case.n)) * case.trials


def measure(case: Case, repeat: int, memory: bool) -> dict:
    call = runner(case)
    t0 = time.perf_counter()
    call()  # warm-up / first call
    first = time.perf_counter() - t0
    runs = []
    if first > 20:  # a very long case is measured once; repeating it would take minutes for no gain
        runs = [first]
    else:
        for _ in range(repeat):
            t = time.perf_counter()
            call()
            runs.append(time.perf_counter() - t)
    peak = None
    if memory and min(runs) < 20:
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
    work = elements(case)
    return {"id": case.id, "tier": case.tier, "title": case.title, "generator": case.generator[0], "statistic": case.statistic[0], "n": case.n,
            "trials": case.trials, "api": case.api, "work_elements": work, "first_call_s": round(first, 4), "best_s": round(min(runs), 4),
            "median_s": round(statistics.median(runs), 4), "runs": len(runs), "peak_mb": None if peak is None else round(peak, 1),
            "melements_per_s": round(work / min(runs) / 1e6, 2)}


def environment() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    return {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
            "cpu_count": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__, "probsim": __version__, "rng_layout": RNG_LAYOUT,
            "git_commit": commit, "markov_kernel": markov_kernel.warm_up()}


def print_table(rows: list[dict], base: dict[str, dict] | None, threshold: float) -> list[str]:
    head = f"{'id':4s} {'case':64s} {'best s':>9s} {'median s':>9s} {'Melem/s':>8s} {'peak MB':>8s}" + (f" {'vs base':>9s}" if base else "")
    print(head)
    print("-" * len(head))
    slower = []
    for r in rows:
        line = f"{r['id']:4s} {r['title'][:64]:64s} {r['best_s']:9.4f} {r['median_s']:9.4f} {r['melements_per_s']:8.1f} {'' if r['peak_mb'] is None else r['peak_mb']:>8}"
        if base:
            b = base.get(r["id"])
            if b:
                ratio = r["best_s"] / b["best_s"]
                flag = " SLOWER" if ratio > 1 + threshold else (" faster" if ratio < 1 - threshold else "")
                line += f" {ratio:6.2f}x{flag}"
                if flag == " SLOWER":
                    slower.append(r["id"])
            else:
                line += "       new"
        print(line, flush=True)
    return slower


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tier", choices=list(TIERS), default="quick")
    ap.add_argument("--cases", help="comma separated case ids (overrides --tier), e.g. Q01,S07")
    ap.add_argument("--repeat", type=int, default=3, help="timed runs per case after the warm-up (default 3)")
    ap.add_argument("--no-memory", action="store_true", help="skip the tracemalloc peak-memory run")
    ap.add_argument("--out", help="write the results as JSON")
    ap.add_argument("--compare", help="JSON written by a previous run; print ratios")
    ap.add_argument("--threshold", type=float, default=0.20, help="ratio change that is flagged (default 0.20 = 20 %%)")
    ap.add_argument("--fail-on-regression", action="store_true", help="exit with status 1 if a case is slower than the threshold")
    args = ap.parse_args(argv)

    wanted = set(args.cases.split(",")) if args.cases else None
    cases = [c for c in CASES if (c.id in wanted if wanted else c.tier in TIERS[args.tier])]
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2
    env = environment()
    print(f"Probsim benchmark  |  {env['platform']}  |  {env['cpu']} ({env['cpu_count']} logical CPUs)  |  Python {env['python']}, NumPy {env['numpy']}  |  layout {env['rng_layout']}  |  Markov kernel {env['markov_kernel']}")
    base = None
    if args.compare:
        base = {r["id"]: r for r in json.loads(Path(args.compare).read_text(encoding="utf-8"))["results"]}
    results = [measure(case, args.repeat, not args.no_memory) for case in cases]
    print()
    slower = print_table(results, base, args.threshold)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"environment": env, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nwritten: {args.out}")
    if slower:
        print(f"\nslower than {args.threshold:.0%} compared with the baseline: {', '.join(slower)}")
        return 1 if args.fail_on_regression else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
