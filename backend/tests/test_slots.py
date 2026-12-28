"""The limit on concurrently running heavy experiments (ADR 0003)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import probsim
from probsim.core import DeadlineExceededError, ServerBusyError
from probsim.service import ExperimentRequest, Limits
from probsim.service.slots import HeavySlots, available_cpus, default_capacity
from probsim.web import create_app


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "slots.sqlite3"
        self.clock = Clock()

    def slots(self, capacity=1, lease=40):
        return HeavySlots(self.path, capacity, lease, clock=self.clock)


class HeavySlotsTests(Base):
    def test_capacity_release_and_retry_after(self):
        s = self.slots(capacity=2)
        with s.hold(8.0), s.hold(3.5):
            with self.assertRaises(ServerBusyError) as cm:
                with s.hold(1):
                    self.fail("entered without a slot")
            self.assertEqual((cm.exception.code, cm.exception.http_status), ("server_busy", 429))
            self.assertEqual(cm.exception.retry_after, 4)  # when the first running one is expected to end
        with s.hold(1), s.hold(1):  # both were released
            pass

    def test_released_when_the_run_fails(self):
        s = self.slots()
        with self.assertRaises(KeyError):
            with s.hold(1):
                raise KeyError("boom")
        with s.hold(1):
            pass

    def test_shared_between_instances_as_between_worker_processes(self):
        with self.slots().hold(5):
            with self.assertRaises(ServerBusyError):
                with self.slots().hold(5):
                    pass

    def test_a_dead_process_blocks_only_until_its_lease_expires(self):
        code = ("import os, sys\n"
                "from probsim.service.slots import HeavySlots\n"
                "slot = HeavySlots(sys.argv[1], 1, 40, clock=lambda: 1000.0).hold(5)\n"
                "slot.__enter__()\n"
                "os._exit(0)\n")  # dies holding the slot: no cleanup runs
        env = {**os.environ, "PYTHONPATH": str(Path(probsim.__file__).parent.parent)}
        subprocess.run([sys.executable, "-c", code, str(self.path)], check=True, timeout=60, env=env)
        with self.assertRaises(ServerBusyError):
            with self.slots().hold(1):
                pass
        self.clock.now += 40
        with self.slots().hold(1):
            pass

    def test_never_more_than_capacity_under_contention(self):
        s = HeavySlots(self.path, 3, 40)
        inside, peak, entered, lock = [0], [0], [0], threading.Lock()
        go = threading.Barrier(12)

        def work():
            go.wait()
            try:
                with s.hold(1):
                    with lock:
                        inside[0] += 1
                        entered[0] += 1
                        peak[0] = max(peak[0], inside[0])
                    threading.Event().wait(0.5)
                    with lock:
                        inside[0] -= 1
            except ServerBusyError:
                pass

        threads = [threading.Thread(target=work) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(peak[0], 3)

    def test_unusable_database(self):
        with self.assertRaises(Exception):  # at start-up: stop
            HeavySlots(self.path.parent / "no" / "such" / "dir.sqlite3", 1, 40)
        s = self.slots()
        self.path.write_bytes(b"this is not a database" * 100)
        with self.assertLogs("probsim.service.slots", level="ERROR"):  # later: keep serving
            with s.hold(1):
                pass

    def test_defaults_and_invalid_values(self):
        self.assertEqual(default_capacity(), max(1, available_cpus() - 1))
        for capacity, lease in ((0, 10), (1, 0), (1, float("inf"))):
            with self.subTest(capacity=capacity, lease=lease), self.assertRaises(ValueError):
                HeavySlots(self.path, capacity, lease)


class ServiceSlotTests(Base):
    BODY = {"generator": {"id": "iid", "params": {}}, "statistic": {"id": "mean", "params": {}},
            "n": 100, "trials": 1000, "seed": 1}

    def app(self, **limits):
        limits.setdefault("heavy_seconds", 1e-9)  # every run counts as heavy
        limits.setdefault("heavy_slots", 1)
        return create_app({"PROBSIM_LIMITS": Limits(**limits), "PROBSIM_SLOTS_DB": str(self.path)})

    def occupy(self):
        held = HeavySlots(self.path, 1, 60).hold(7)
        held.__enter__()
        self.addCleanup(held.__exit__, None, None, None)

    def test_api_answers_429_with_retry_after_while_the_slot_is_taken(self):
        client = self.app().test_client()
        self.occupy()
        r = client.post("/api/v1/experiments", json=self.BODY)
        self.assertEqual(r.status_code, 429)
        self.assertEqual(r.get_json()["error"]["code"], "server_busy")
        self.assertTrue(1 <= int(r.headers["Retry-After"]) <= 7)
        # requests that do not run the experiment are not affected
        self.assertEqual(client.post("/api/v1/experiments/validate", json=self.BODY).status_code, 200)
        self.assertEqual(client.post("/api/v1/experiments/trace", json={**self.BODY, "index": 0}).status_code, 200)

    def test_light_runs_and_cached_results_do_not_need_a_slot(self):
        light = self.app(heavy_seconds=1000).test_client()
        heavy_app = self.app()
        heavy = heavy_app.test_client()
        self.assertEqual(heavy.post("/api/v1/experiments", json=self.BODY).status_code, 200)
        self.occupy()
        self.assertEqual(light.post("/api/v1/experiments", json=self.BODY).status_code, 200)
        self.assertEqual(heavy.post("/api/v1/experiments", json=self.BODY).status_code, 200)  # cache hit

    def test_a_run_stopped_at_the_deadline_frees_its_slot(self):
        service = self.app(deadline_seconds=1e-9).extensions["probsim.service"]
        with self.assertRaises(DeadlineExceededError):
            service.run(ExperimentRequest.from_json(self.BODY))
        with HeavySlots(self.path, 1, 60).hold(1):
            pass

    def test_the_run_holds_the_slot_while_it_computes(self):
        service = self.app().extensions["probsim.service"]
        real = service._compute

        def compute(*args):
            with self.assertRaises(ServerBusyError):
                with HeavySlots(self.path, 1, 60).hold(1):
                    pass
            return real(*args)

        with mock.patch.object(service, "_compute", side_effect=compute) as spy:
            service.run(ExperimentRequest.from_json(self.BODY))
        spy.assert_called_once()

    def test_the_limit_can_be_switched_off(self):
        self.assertIsNone(self.app(heavy_seconds=None).extensions["probsim.service"].slots)


if __name__ == "__main__":
    unittest.main()
