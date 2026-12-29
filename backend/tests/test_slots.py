"""The limit on concurrently running heavy experiments (ADR 0003)."""
from __future__ import annotations

import os
import runpy
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import probsim
from probsim.core import DeadlineExceededError, ServerBusyError
from probsim.service import ExperimentRequest, Limits
from probsim.service import slots as slots_module
from probsim.service.slots import (
    ENV_SLOTS, HeavySlots, available_cpus, cgroup_cpu_quota, default_capacity,
)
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


# --------------------------------------------------------------------------- CPU allowance
class CpuAllowanceTests(Base):
    """``docker --cpus`` / Kubernetes limits do not change affinity: the cgroup files must be read."""

    def tree(self, membership: str, files: dict[str, str]):
        root = self.path.parent / "cgroup"
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text + "\n")
        member = self.path.parent / "membership"
        member.write_text(membership + "\n")
        return cgroup_cpu_quota(member, root)

    def test_cgroup_v2_takes_the_tightest_limit_of_all_ancestors(self):
        self.assertEqual(self.tree("0::/pods/pod1/ctr", {
            "pods/cpu.max": "400000 100000", "pods/pod1/cpu.max": "max 100000",
            "pods/pod1/ctr/cpu.max": "250000 100000"}), 2.5)

    def test_cgroup_v2_inside_a_container_namespace(self):
        self.assertEqual(self.tree("0::/", {"cpu.max": "400000 100000"}), 4)

    def test_cgroup_v1_when_the_path_is_not_visible_below_the_mount(self):
        self.assertEqual(self.tree("4:cpu,cpuacct:/docker/abc\n2:memory:/docker/abc", {
            "cpu,cpuacct/cpu.cfs_quota_us": "200000", "cpu,cpuacct/cpu.cfs_period_us": "100000"}), 2)

    def test_no_limit_unreadable_or_not_linux(self):
        for membership, files in (("0::/", {"cpu.max": "max 100000"}), ("0::/", {"cpu.max": "nonsense"}),
                                  ("1:cpu:/", {"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}),
                                  ("1:cpu:/", {}), ("garbage", {})):
            with self.subTest(membership=membership, files=files):
                self.assertIsNone(self.tree(membership, files))
        self.assertIsNone(cgroup_cpu_quota(self.path.parent / "absent", self.path.parent))

    def test_slots_for_1_2_and_4_cpus_from_affinity_or_quota(self):
        cases = [  # (CPUs by affinity, cgroup quota, usable CPUs, slots)
            (1, None, 1, 1), (2, None, 2, 1), (4, None, 4, 3),
            (64, 1.0, 1, 1), (64, 2.0, 2, 1), (64, 4.0, 4, 3),
            (64, 2.5, 2, 1), (64, 0.5, 1, 1), (2, 8.0, 2, 1),
        ]
        for affinity, quota, cpus, expected in cases:
            with self.subTest(affinity=affinity, quota=quota), \
                    mock.patch.object(slots_module.os, "process_cpu_count", create=True, return_value=affinity), \
                    mock.patch.object(slots_module, "cgroup_cpu_quota", return_value=quota):
                self.assertEqual((available_cpus(), default_capacity()), (cpus, expected))


# --------------------------------------------------------------------- several processes
WORKER = """
import sys, time, uuid
from probsim.service import slots
from probsim.web import create_app

slots.available_cpus = lambda: int(sys.argv[2])          # a machine with this many CPUs
real = uuid.uuid4
def slow():                                               # widens the gap between counting and inserting:
    time.sleep(0.2)                                       # without the transaction every process gets in
    return real()
slots.uuid.uuid4 = slow
limit = create_app({"PROBSIM_SLOTS_DB": sys.argv[1]}).extensions["probsim.service"].slots
print("ready", flush=True)
sys.stdin.readline()
try:
    with limit.hold(5):
        print("in", flush=True)
        sys.stdin.readline()
except slots.ServerBusyError:
    print("busy", flush=True)
"""


class MultiProcessTests(Base):
    def start(self, cpus: int) -> subprocess.Popen:
        env = {**os.environ, "PYTHONPATH": str(Path(probsim.__file__).parent.parent)}
        env.pop(ENV_SLOTS, None)
        p = subprocess.Popen([sys.executable, "-c", WORKER, str(self.path), str(cpus)], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def stop():
            p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()

        self.addCleanup(stop)
        return p

    def admitted(self, cpus: int, workers: int = 6):
        processes = [self.start(cpus) for _ in range(workers)]
        for p in processes:
            self.assertEqual(p.stdout.readline().strip(), "ready")
        for p in processes:  # all ask at the same moment
            p.stdin.write("go\n")
            p.stdin.flush()
        answers = [p.stdout.readline().strip() for p in processes]
        return processes, answers

    def test_processes_asking_at_once_never_exceed_the_limit_of_1_2_or_4_cpus(self):
        for cpus, limit in ((1, 1), (2, 1), (4, 3)):
            with self.subTest(cpus=cpus):
                processes, answers = self.admitted(cpus)
                self.assertEqual(sorted(answers), ["busy"] * (6 - limit) + ["in"] * limit)
                for p, answer in zip(processes, answers):
                    if answer == "in":
                        p.stdin.write("done\n")
                        p.stdin.flush()
                for p in processes:
                    p.wait(timeout=30)
                with self.slots(capacity=1).hold(1):  # everything was released
                    pass

    def test_a_killed_process_frees_its_slot_when_the_lease_expires(self):
        processes, answers = self.admitted(1, workers=1)
        self.assertEqual(answers, ["in"])
        processes[0].kill()  # SIGKILL / TerminateProcess: no cleanup runs
        processes[0].wait()
        offset = [0.0]
        later = HeavySlots(self.path, 1, 40, clock=lambda: time.time() + offset[0])
        with self.assertRaises(ServerBusyError):
            with later.hold(1):
                pass
        offset[0] = 41.0
        with later.hold(1):
            pass


# ------------------------------------------------------------------- broken surroundings
class RobustnessTests(Base):
    def take(self, s):
        with s.hold(1):
            pass

    def test_the_limit_survives_deletion_of_the_database_file(self):
        s = self.slots()
        self.path.unlink()  # as a cleaner of the temporary directory would
        with s.hold(1):
            with self.assertRaises(ServerBusyError):
                self.take(s)

    def test_a_locked_database_refuses_instead_of_ignoring_the_limit(self):
        s = HeavySlots(self.path, 1, 40, busy_timeout=0.1)
        other = sqlite3.connect(self.path, isolation_level=None)
        self.addCleanup(other.close)
        other.execute("BEGIN IMMEDIATE")
        with self.assertRaises(ServerBusyError) as cm:
            self.take(s)
        self.assertEqual(cm.exception.retry_after, 1)
        other.execute("ROLLBACK")
        self.take(s)

    def test_setting_the_clock_back_does_not_block_a_slot_for_long(self):
        s = self.slots()
        held = s.hold(5)
        held.__enter__()  # never released by its owner
        self.addCleanup(held.__exit__, None, None, None)
        self.clock.now -= 30  # a small correction keeps the lease
        with self.assertRaises(ServerBusyError):
            self.take(s)
        self.clock.now -= 3600  # the clock was wrong by an hour
        self.take(s)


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

    def test_released_after_any_error_and_on_worker_shutdown(self):
        service = self.app().extensions["probsim.service"]
        for error in (RuntimeError("bug"), MemoryError(), SystemExit(1), KeyboardInterrupt()):
            with self.subTest(type(error).__name__), mock.patch.object(service, "_compute", side_effect=error):
                with self.assertRaises(type(error)):
                    service.run(ExperimentRequest.from_json(self.BODY))
                with HeavySlots(self.path, 1, 60).hold(1):
                    pass

    def test_429_is_distinct_from_the_two_422_refusals(self):
        self.occupy()
        over_budget = self.app().test_client().post("/api/v1/experiments", json={**self.BODY, "n": 10**6, "trials": 10**6})
        busy = self.app().test_client().post("/api/v1/experiments", json=self.BODY)
        late_app = self.app(deadline_seconds=1e-9, heavy_seconds=1000)  # light: reaches the deadline check
        late = late_app.test_client().post("/api/v1/experiments", json={**self.BODY, "seed": 2})
        got = [(r.status_code, r.get_json()["error"]["code"], "Retry-After" in r.headers)
               for r in (over_budget, busy, late)]
        self.assertEqual(got, [(422, "limit_exceeded", False), (429, "server_busy", True),
                               (422, "deadline_exceeded", False)])
        self.assertRegex(busy.headers["Retry-After"], r"^[1-9][0-9]*$")

    def test_exactly_two_seconds_is_still_light_and_touches_no_slot(self):
        service = self.app(heavy_seconds=2.0).extensions["probsim.service"]
        for seed, predicted, calls in ((1, 0.001, 0), (2, 2.0, 0), (3, 2.001, 1)):
            with self.subTest(predicted=predicted), \
                    mock.patch.object(service, "predict_seconds", return_value=predicted), \
                    mock.patch.object(service.slots, "hold", wraps=service.slots.hold) as hold:
                service.run(ExperimentRequest.from_json({**self.BODY, "seed": seed}))
                self.assertEqual(hold.call_count, calls)

    def test_operator_setting_of_the_number_of_slots(self):
        def capacity(**limits):
            app = create_app({"PROBSIM_LIMITS": Limits(**limits), "PROBSIM_SLOTS_DB": str(self.path)})
            return app.extensions["probsim.service"].slots.capacity

        with mock.patch.dict(os.environ, {ENV_SLOTS: "5"}):
            self.assertEqual(capacity(), 5)
            self.assertEqual(capacity(heavy_slots=2), 2)  # set in code: wins
        for bad in ("0", "-1", "two"):
            with self.subTest(bad), mock.patch.dict(os.environ, {ENV_SLOTS: bad}), self.assertRaises(ValueError):
                capacity()
        with self.assertRaises(ValueError):
            capacity(heavy_slots=0)

    def test_gunicorn_starts_more_workers_than_slots(self):
        config = Path(__file__).resolve().parent.parent / "gunicorn.conf.py"
        for slots, workers in (("1", 4), ("2", 4), ("3", 5), ("15", 17)):
            with self.subTest(slots=slots), mock.patch.dict(os.environ, {ENV_SLOTS: slots}):
                self.assertEqual(runpy.run_path(str(config))["workers"], workers)

    def test_the_limit_can_be_switched_off(self):
        self.assertIsNone(self.app(heavy_seconds=None).extensions["probsim.service"].slots)


if __name__ == "__main__":
    unittest.main()
