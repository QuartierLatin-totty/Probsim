"""The benchmark harness (benchmarks/bench.py) must keep working: a benchmark nobody can run is worthless."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from probsim.service import Limits

MAX_CASE_ELEMENTS = 200_000_000
BENCH_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "bench.py"
_spec = importlib.util.spec_from_file_location("probsim_bench", BENCH_PATH)
bench = importlib.util.module_from_spec(_spec)
sys.modules["probsim_bench"] = bench  # dataclasses look the module up by name
_spec.loader.exec_module(bench)


def run_bench(*argv) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = bench.main(list(argv))
    return code, out.getvalue()


class BenchmarkCaseTests(unittest.TestCase):
    def test_case_ids_are_unique_and_tiers_valid(self):
        ids = [c.id for c in bench.CASES]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(c.tier in bench.TIERS["heavy"] for c in bench.CASES))
        for tier in ("quick", "standard", "heavy"):
            self.assertTrue([c for c in bench.CASES if c.tier == tier], tier)

    def test_every_case_is_a_valid_experiment_inside_the_admission_limits(self):
        lim = Limits()
        for case in bench.CASES:
            with self.subTest(case.id):
                exp = bench.build(case)  # raises if generator / statistic / n are invalid
                self.assertEqual(exp.trials, case.trials)
                work = bench.elements(case)
                self.assertGreater(work, 0)
                self.assertLessEqual(work, MAX_CASE_ELEMENTS, "a benchmark case larger than the heavy tier is meant to be")
                self.assertLessEqual(case.n, lim.max_path_length)
                self.assertLessEqual(case.trials, lim.max_trials)


class BenchmarkRunTests(unittest.TestCase):
    def test_runs_writes_json_and_compares(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.json"
            code, text = run_bench("--cases", "Q01,Q02,Q05", "--repeat", "1", "--no-memory", "--out", str(first))
            self.assertEqual(code, 0, text)
            data = json.loads(first.read_text(encoding="utf-8"))
            self.assertEqual({r["id"] for r in data["results"]}, {"Q01", "Q02", "Q05"})
            for key in ("platform", "cpu", "python", "numpy", "probsim", "rng_layout"):
                self.assertIn(key, data["environment"])
            self.assertTrue(all(r["best_s"] > 0 and r["melements_per_s"] > 0 for r in data["results"]))

            # a baseline that was impossibly fast makes the current run look slower
            fast = json.loads(first.read_text(encoding="utf-8"))
            for r in fast["results"]:
                r["best_s"] = 1e-9
            fast_path = Path(tmp) / "fast.json"
            fast_path.write_text(json.dumps(fast), encoding="utf-8")
            code, text = run_bench("--cases", "Q01", "--repeat", "1", "--no-memory", "--compare", str(fast_path), "--fail-on-regression")
            self.assertEqual(code, 1)
            self.assertIn("SLOWER", text)
            # a baseline that was impossibly slow: no regression
            slow = json.loads(first.read_text(encoding="utf-8"))
            for r in slow["results"]:
                r["best_s"] = 1e6
            slow_path = Path(tmp) / "slow.json"
            slow_path.write_text(json.dumps(slow), encoding="utf-8")
            code, text = run_bench("--cases", "Q01", "--repeat", "1", "--no-memory", "--compare", str(slow_path), "--fail-on-regression")
            self.assertEqual(code, 0)
            self.assertIn("faster", text)

    def test_unknown_case_selects_nothing(self):
        code, _ = run_bench("--cases", "NOPE")
        self.assertEqual(code, 2)

    def test_the_committed_baseline_covers_every_case(self):
        baselines = sorted((BENCH_PATH.parent / "baselines").glob("*.json"))
        self.assertTrue(baselines, "no committed baseline")
        for path in baselines:
            ids = {r["id"] for r in json.loads(path.read_text(encoding="utf-8"))["results"]}
            self.assertEqual(ids, {c.id for c in bench.CASES}, f"{path.name} is out of date: re-run the benchmark and commit the result")


if __name__ == "__main__":
    unittest.main()
