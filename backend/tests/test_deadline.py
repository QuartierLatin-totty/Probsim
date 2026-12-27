"""Cooperative deadline and cancellation (P3-03).

Time is faked wherever possible, so the tests do not depend on the speed of the machine.
"""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

import numpy as np

from probsim.builtin import load_builtin_plugins
from probsim.builtin.generators import markov_kernel
from probsim.core import (
    ComponentRef, DeadlineExceededError, Experiment, ExperimentCancelledError, RunControl, checkpoint,
)
from probsim.core.control import active
from probsim.registries import generators, statistics
from probsim.service import ExperimentRequest, Limits
from probsim.web import create_app

load_builtin_plugins()


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class TickingClock(Clock):
    """Advances one second every time it is read."""

    def __call__(self):
        self.now += 1.0
        return self.now


def experiment(n=1000, trials=10_000, **kw):
    """iid: blocks of 2,000 trials, so five blocks by default."""
    g = generators.create(ComponentRef("iid", {}))
    s = statistics.create(ComponentRef("mean", {}))
    return Experiment(g, s, n, trials, 7, **kw)


def markov(n, trials, statistic="last_value"):
    g = generators.create(ComponentRef("markov", {"state_values": [0, 1]}))
    s = statistics.create(ComponentRef(statistic, {}))
    return Experiment(g, s, n, trials, 7)


class RunControlTests(unittest.TestCase):
    def test_deadline(self):
        clock = Clock()
        c = RunControl(10, clock=clock)
        c.check()
        self.assertEqual(c.remaining(), 10)
        clock.now += 9.999
        c.check()
        clock.now += 0.001
        with self.assertRaises(DeadlineExceededError) as cm:
            c.check()
        self.assertEqual((cm.exception.code, cm.exception.http_status), ("deadline_exceeded", 422))
        self.assertIn("10 s", cm.exception.message)

    def test_cancel_from_another_thread(self):
        c = RunControl()
        self.assertIsNone(c.remaining())
        c.check()
        t = threading.Thread(target=c.cancel)
        t.start()
        t.join()
        self.assertTrue(c.cancelled)
        with self.assertRaises(ExperimentCancelledError) as cm:
            c.check()
        self.assertEqual(cm.exception.code, "cancelled")

    def test_invalid_timeouts(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(bad), self.assertRaises(ValueError):
                RunControl(bad)

    def test_checkpoint_only_acts_inside_an_active_run(self):
        c = RunControl()
        c.cancel()
        checkpoint()  # no active run: nothing happens
        with active(c), self.assertRaises(ExperimentCancelledError):
            checkpoint()
        checkpoint()  # and the control does not leak out of the block


class ExperimentControlTests(unittest.TestCase):
    def count_draws(self, e):
        return mock.patch.object(Experiment, "_draw", autospec=True, side_effect=Experiment._draw)

    def test_a_control_that_never_fires_changes_nothing(self):
        e = experiment()
        a = e.run(n_examples=3)
        b = e.run(n_examples=3, control=RunControl(1e6))
        np.testing.assert_array_equal(a.y, b.y)
        self.assertEqual(a.summary, b.summary)

    def test_progress_is_reported_per_block(self):
        seen = []
        experiment(trials=9_000).run(control=RunControl(on_progress=lambda done, total: seen.append((done, total))))
        self.assertEqual(seen, [(2000, 9000), (4000, 9000), (6000, 9000), (8000, 9000), (9000, 9000)])

    def test_cancel_stops_before_the_next_block_whatever_the_chunking(self):
        for chunk_elements in (1, 10**9):
            with self.subTest(chunk_elements=chunk_elements):
                e = experiment(chunk_elements=chunk_elements)
                c = RunControl(on_progress=lambda done, total: c.cancel())
                with self.count_draws(e) as draw, self.assertRaises(ExperimentCancelledError):
                    e.run(control=c)
                self.assertEqual(draw.call_count, 1)

    def test_deadline_stops_the_run(self):
        clock = Clock()

        def one_block_takes_a_second(done, total):
            clock.now += 1

        e = experiment()
        with self.count_draws(e) as draw, self.assertRaises(DeadlineExceededError):
            e.run(control=RunControl(2.5, on_progress=one_block_takes_a_second, clock=clock))
        self.assertEqual(draw.call_count, 3)

    def test_deadline_passed_during_the_last_block_still_raises(self):
        clock = Clock()

        def late(done, total):
            clock.now += 100 if done == total else 0

        with self.assertRaises(DeadlineExceededError):
            experiment().run(control=RunControl(5, on_progress=late, clock=clock))

    def test_parallel_run_can_be_cancelled_and_timed_out(self):
        seen = []

        def cancel_at_once(done, total):
            seen.append(done)
            c.cancel()

        c = RunControl(on_progress=cancel_at_once)
        with self.assertRaises(ExperimentCancelledError):
            experiment(trials=80_000, workers=2, chunk_elements=1).run(control=c)
        self.assertLess(len(seen), 40, "the run must stop early, not after all 40 chunks")
        with self.assertRaises(DeadlineExceededError):
            experiment(trials=40_000, workers=2).run(control=RunControl(1e-6))

    def test_parallel_run_with_a_control_is_unchanged(self):
        seen = []
        a = experiment().run(n_examples=3)
        b = experiment(workers=2, chunk_elements=1).run(
            n_examples=3, control=RunControl(600, on_progress=lambda d, t: seen.append(d)))
        np.testing.assert_array_equal(a.y, b.y)
        self.assertEqual([x.index for x in b.examples], [0, 1, 2])
        self.assertEqual(seen[-1], 10_000)

    def test_a_single_long_markov_block_is_interrupted(self):
        e = markov(n=1_000_000, trials=1)  # one block, many slabs of 65,536 steps
        calls = []
        real = markov_kernel.get_advance()
        c = RunControl()

        def advance(*args):
            calls.append(1)
            c.cancel()
            real(*args)

        with mock.patch.object(markov_kernel, "get_advance", return_value=advance):
            with self.assertRaises(ExperimentCancelledError):
                e.run(control=c)
        self.assertEqual(len(calls), 1)

    def test_long_running_variance_is_interrupted(self):
        s = statistics.create(ComponentRef("variance", {}))
        g = generators.create(ComponentRef("iid", {}))
        batch = g.sample(20_000, 1, np.random.default_rng(0))
        with active(RunControl(5, clock=TickingClock())), self.assertRaises(DeadlineExceededError):
            for _ in range(10):
                s.running(batch)

    def test_trial_accepts_a_control(self):
        c = RunControl()
        c.cancel()
        with self.assertRaises(ExperimentCancelledError):
            experiment().trial(3, control=c)
        self.assertEqual(experiment().trial(3, control=RunControl(600)).y, experiment().run().y[3])


class ApiDeadlineTests(unittest.TestCase):
    BODY = {"generator": {"id": "iid", "params": {}}, "statistic": {"id": "mean", "params": {}},
            "n": 100, "trials": 1000, "seed": 1}

    def test_default_is_below_the_gunicorn_timeout(self):
        self.assertLess(Limits().deadline_seconds, 30)
        self.assertNotIn("deadline_seconds", Limits().to_dict())

    def test_run_and_trace_answer_422_with_a_json_error_and_no_result(self):
        app = create_app({"PROBSIM_LIMITS": Limits(deadline_seconds=1e-9)})
        client = app.test_client()
        for path, body in (("/api/v1/experiments", self.BODY), ("/api/v1/experiments/trace", {**self.BODY, "index": 0})):
            with self.subTest(path):
                r = client.post(path, json=body)
                self.assertEqual(r.status_code, 422)
                self.assertEqual(set(r.get_json()), {"error"})
                self.assertEqual(r.get_json()["error"]["code"], "deadline_exceeded")
        self.assertEqual(client.post("/api/v1/experiments/validate", json=self.BODY).status_code, 200)

    def test_a_failed_run_is_not_cached(self):
        app = create_app({"PROBSIM_LIMITS": Limits(deadline_seconds=1e-9)})
        service = app.extensions["probsim.service"]
        with self.assertLogs("probsim.service.experiment_service", level="WARNING"):
            with self.assertRaises(DeadlineExceededError):
                service.run(ExperimentRequest.from_json(self.BODY))
        self.assertEqual(len(service._cache._data), 0)

    def test_deadline_can_be_switched_off(self):
        client = create_app({"PROBSIM_LIMITS": Limits(deadline_seconds=None)}).test_client()
        self.assertEqual(client.post("/api/v1/experiments", json=self.BODY).status_code, 200)


if __name__ == "__main__":
    unittest.main()
