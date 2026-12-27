"""Run-time prediction and time-based admission (P3-02).

Admission tests fix the coefficients' consequences by choosing limits relative to the prediction, so
they do not depend on the machine. The factor-2 accuracy check needs a quiet, calibrated machine and is
``python benchmarks/calibrate.py --verify``; here only gross errors (a wrong unit, a lost term) are caught.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from probsim.builtin import load_builtin_plugins
from probsim.builtin.generators import markov_kernel
from probsim.core import ComponentRef, Experiment, LimitExceededError
from probsim.registries import distributions, generators, statistics, theory
from probsim.service import ExperimentRequest, ExperimentService, Limits, time_model
from probsim.service.time_coefficients import COEFFICIENTS
from probsim.web import create_app

load_builtin_plugins()


def gen(id_, **p):
    return generators.create(ComponentRef(id_, p))


def stat(id_, **p):
    return statistics.create(ComponentRef(id_, p))


def body(generator="iid", gparams=None, statistic="mean", sparams=None, n=1000, trials=10_000, **extra):
    return {"generator": {"id": generator, "params": gparams or {}},
            "statistic": {"id": statistic, "params": sparams or {}}, "n": n, "trials": trials, "seed": 1, **extra}


def service(**limits):
    return ExperimentService(generators, statistics, distributions, theory, Limits(**limits))


MARKOV = {"transition_matrix": [[0.8, 0.2], [0.4, 0.6]], "state_values": [0, 1]}


class CoefficientTableTests(unittest.TestCase):
    def test_every_builtin_has_a_coefficient(self):
        for table in ("statistic", "statistic_integer"):
            self.assertLessEqual({s.id for s in statistics if s.__module__.startswith("probsim.builtin")},
                                 set(COEFFICIENTS[table]), table)
        covered = set(COEFFICIENTS["iid"]) | {"poisson", "finite_discrete"}
        self.assertLessEqual({d.id for d in distributions if d.__module__.startswith("probsim.builtin")}, covered)
        self.assertEqual(set(COEFFICIENTS["markov"]), {"numpy", "numba"})

    def test_prediction_grows_with_the_work(self):
        cases = [(gen("iid"), "mean"), (gen("without_replacement", range_size=1000), "median"),
                 (gen("markov", **MARKOV), "variance")]
        for g, s in cases:
            for kernel in ("numpy", "numba"):
                with self.subTest(g.id, kernel=kernel):
                    estimate = lambda n, t: time_model.estimate_seconds(g, stat(s), n, t, kernel=kernel)
                    self.assertGreater(estimate(500, 100_000), estimate(500, 1000))
                    self.assertGreater(estimate(1000, 100_000), estimate(10, 100_000))

    def test_the_numpy_markov_kernel_is_predicted_to_be_slower(self):
        g, s = gen("markov", **MARKOV), stat("count_of", target="1")
        slow = time_model.estimate_seconds(g, s, 100_000, 1000, kernel="numpy")
        self.assertGreater(slow, 10 * time_model.estimate_seconds(g, s, 100_000, 1000, kernel="numba"))

    def test_third_party_components_are_estimated_from_their_work(self):
        class Odd:
            id, rng_prefix_stable = "odd", False

            def elements_per_trial(self, n):
                return n

            work_per_trial = elements_per_trial

            def path_space(self):
                return gen("iid").path_space()

        class Unknown:
            id, supports_running = "unknown", False

        seconds = time_model.estimate_seconds(Odd(), Unknown(), 1000, 1_000_000)
        self.assertGreater(seconds, 1_000_000 * 1000 * COEFFICIENTS["unknown_element"])

    def test_no_gross_error_on_this_machine(self):
        """Loose on purpose (shared CI runners): catches mistakes of an order of magnitude."""
        for g, s, n, trials in [(gen("iid"), stat("mean"), 300, 100_000),
                                (gen("without_replacement", range_size=1000), stat("sum"), 100, 30_000),
                                (gen("markov", **MARKOV), stat("count_of", target="1"), 2000, 5000)]:
            with self.subTest(g.id):
                predicted = time_model.estimate_seconds(g, s, n, trials)
                e = Experiment(g, s, n, trials, 1)
                started = time.perf_counter()
                e.run()
                measured = time.perf_counter() - started
                self.assertLess(max(predicted, 0.1) / max(measured, 0.1), 6)
                self.assertLess(max(measured, 0.1) / max(predicted, 0.1), 6)


class CoefficientFileTests(unittest.TestCase):
    """PROBSIM_TIME_COEFFICIENTS: coefficients of another machine, without editing the source."""

    def use(self, table) -> str:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "c.json"
        path.write_text(json.dumps(table), encoding="utf-8")
        patch = mock.patch.dict(os.environ, {time_model.ENV_VAR: str(path)})
        patch.start()
        self.addCleanup(patch.stop)
        return str(path)

    def test_the_file_replaces_the_defaults(self):
        table = copy.deepcopy(COEFFICIENTS)
        before = time_model.estimate_seconds(gen("iid"), stat("mean"), 1000, 100_000)
        table["iid"]["normal"] *= 10
        self.use(table)
        self.assertGreater(time_model.estimate_seconds(gen("iid"), stat("mean"), 1000, 100_000), 5 * before)

    def test_incomplete_or_invalid_files_stop_the_server_at_start_up(self):
        for name, damage in (("missing", lambda t: t["markov"].pop("numba")),
                             ("negative", lambda t: t.__setitem__("base", -1)),
                             ("text", lambda t: t["iid"].__setitem__("normal", "fast"))):
            with self.subTest(name):
                table = copy.deepcopy(COEFFICIENTS)
                damage(table)
                self.use(table)
                with self.assertRaises(ValueError):
                    create_app()


class AdmissionTests(unittest.TestCase):
    def predicted(self, request) -> float:
        return service(max_seconds=None).validate(ExperimentRequest.from_json(request))["predicted_seconds"]

    def test_over_budget_is_rejected_before_any_sampling(self):
        request = body()
        limit = self.predicted(request) / 2
        with mock.patch.object(Experiment, "run") as run, self.assertRaises(LimitExceededError) as cm:
            service(max_seconds=limit).run(ExperimentRequest.from_json(request))
        run.assert_not_called()
        self.assertIn("predicted to take about", cm.exception.message)
        self.assertEqual(cm.exception.details[0]["loc"], ["trials"])

    def test_within_budget_runs(self):
        request = body()
        result = service(max_seconds=self.predicted(request) * 2).run(ExperimentRequest.from_json(request))
        self.assertEqual(result["summary"]["count"], 10_000)

    def test_element_count_alone_no_longer_rejects(self):
        """200,200,000 elements were over the old max_work; they are about 2 s of work."""
        service().validate(ExperimentRequest.from_json(body(n=1001, trials=200_000)))

    def test_slow_markov_is_rejected_only_without_numba(self):
        request = ExperimentRequest.from_json(body("markov", MARKOV, "count_of", {"target": "1"}, 1_000_000, 100))
        with mock.patch.object(markov_kernel, "warm_up", return_value="numpy"):
            with self.assertRaises(LimitExceededError):
                service().validate(request)
        with mock.patch.object(markov_kernel, "warm_up", return_value="numba"):
            service().validate(request)

    def test_trace_of_an_admitted_run_is_admitted(self):
        request = body(statistic="variance", n=100_000, trials=50, examples=20)
        no_examples = self.predicted({**request, "examples": 0})
        with_examples = self.predicted(request)
        self.assertGreater(with_examples, no_examples)
        limited = service(max_seconds=(no_examples + with_examples) / 2)
        with self.assertRaises(LimitExceededError):
            limited.validate(ExperimentRequest.from_json(request))
        limited.trace(ExperimentRequest.from_json({**request, "index": 3}, require_seed=True, allow_index=True))

    def test_api(self):
        client = create_app().test_client()
        r = client.post("/api/v1/experiments", json=body(n=1_000_000, trials=2_000_000))
        self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (422, "limit_exceeded"))
        ok = client.post("/api/v1/experiments/validate", json=body())
        self.assertGreater(ok.get_json()["predicted_seconds"], 0)
        limits = client.get("/api/v1/catalog").get_json()["limits"]
        self.assertEqual(limits["max_seconds"], 20.0)
        self.assertNotIn("max_work", limits)

    def test_budget_is_below_the_deadline(self):
        self.assertLess(Limits().max_seconds, Limits().deadline_seconds)


if __name__ == "__main__":
    unittest.main()
