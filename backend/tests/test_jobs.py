"""Contract tests of the job API (P4-02, ADR 0003).

Most tests run the queue inside the test process (``drain``), so they are deterministic;
``RealRunnerTests`` starts the real runner processes.
"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from probsim.service import Limits
from probsim.service.job_runner import run_queue
from probsim.service.slots import HeavySlots
from probsim.web import create_app

BODY = {"generator": {"id": "iid", "params": {}}, "statistic": {"id": "mean", "params": {}},
        "n": 1000, "trials": 9000, "seed": 5}  # five blocks of 2,000 trials


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class Base(unittest.TestCase):
    LIMITS: dict = {}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.slots_path = str(Path(folder.name) / "slots.db")
        limits = Limits(**{"heavy_slots": 1, **self.LIMITS})
        self.app = create_app({"PROBSIM_LIMITS": limits, "PROBSIM_SLOTS_DB": self.slots_path,
                               "PROBSIM_JOBS_DB": str(Path(folder.name) / "jobs.db")})
        self.c = self.app.test_client()
        self.service = self.app.extensions["probsim.service"]
        self.manager = self.app.extensions["probsim.jobs"]
        self.store = self.manager.store

    def submit(self, **over):
        r = self.c.post("/api/v1/jobs", json={**BODY, **over})
        self.assertEqual(r.status_code, 202, r.get_json())
        return r.get_json()["id"]

    def status(self, job_id):
        r = self.c.get(f"/api/v1/jobs/{job_id}")
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def error(self, response):
        return response.status_code, response.get_json()["error"]["code"]


class InlineBase(Base):
    def setUp(self):
        super().setUp()
        self.spawned: list = []
        self.manager._spawn = self.spawned.append  # record instead of starting a process

    def drain(self, sleep=time.sleep):
        import json
        tokens = [json.loads(cmd[-1])["token"] for cmd in self.spawned] or ["manual"]
        slots = HeavySlots(self.slots_path, self.manager.capacity, 60)
        run_queue(self.store, self.service, slots, tokens[-1], sleep=sleep)
        self.spawned.clear()


class NormalFlowTests(InlineBase):
    def test_submit_poll_and_fetch_the_same_result_as_a_direct_run(self):
        r = self.c.post("/api/v1/jobs", json=BODY)
        self.assertEqual(r.status_code, 202)
        job = r.get_json()
        self.assertEqual(r.headers["Location"], f"/api/v1/jobs/{job['id']}")
        self.assertEqual((job["status"], job["progress"], job["seed"], job["error"], job["expires"]),
                         ("queued", {"done": 0, "total": 9000}, 5, None, None))
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.error(self.c.get(f"/api/v1/jobs/{job['id']}/result")), (409, "job_not_finished"))
        self.drain()
        done = self.status(job["id"])
        self.assertEqual((done["status"], done["progress"]), ("succeeded", {"done": 9000, "total": 9000}))
        self.assertEqual(done["expires"], done["finished"] + 3600)
        a = self.c.get(f"/api/v1/jobs/{job['id']}/result").get_json()
        b = self.c.post("/api/v1/experiments", json=BODY).get_json()
        for d in (a, b):
            d["meta"].pop("elapsed_seconds")
        self.assertEqual(a, b)

    def test_a_seed_is_chosen_at_submission(self):
        job_id = self.submit(seed=None)
        seed = self.status(job_id)["seed"]
        self.drain()
        self.assertEqual(self.c.get(f"/api/v1/jobs/{job_id}/result").get_json()["spec"]["seed"], seed)

    def test_jobs_run_in_order_of_submission_and_progress_only_grows(self):
        ids = [self.submit(seed=s) for s in (1, 2, 3)]
        order, seen = [], []
        real_claim, real_progress = self.store.claim, self.store.progress

        def claim():
            claimed = real_claim()
            order.extend([claimed[0]] if claimed else [])
            return claimed

        def progress(job_id, token, done, total):
            seen.append((job_id, done))
            return real_progress(job_id, token, done, total)

        self.store.claim, self.store.progress = claim, progress
        self.drain()
        self.assertEqual(order, ids)
        for job_id in ids:
            values = [d for j, d in seen if j == job_id]
            self.assertEqual(values, sorted(values))
            self.assertEqual(values[-1], 9000)

    def test_a_job_that_fails_reports_the_error_of_a_direct_run(self):
        job_id = self.submit()
        self.service.limits = Limits(deadline_seconds=1e-9, heavy_slots=1)
        self.drain()
        job = self.status(job_id)
        self.assertEqual((job["status"], job["error"]["code"]), ("failed", "deadline_exceeded"))
        self.assertEqual(self.error(self.c.get(f"/api/v1/jobs/{job_id}/result")), (422, "deadline_exceeded"))

    def test_the_runner_waits_while_the_heavy_slot_is_taken(self):
        job_id = self.submit()
        held = HeavySlots(self.slots_path, 1, 60).hold(5)
        held.__enter__()
        waits = []

        def sleep(seconds):
            waits.append(self.status(job_id)["status"])
            if len(waits) == 3:
                held.__exit__(None, None, None)

        self.drain(sleep=sleep)
        self.assertEqual(waits, ["queued"] * 3)
        self.assertEqual(self.status(job_id)["status"], "succeeded")


class UseJobHintTests(InlineBase):
    def test_validate_says_which_experiments_to_run_as_jobs(self):
        def use_job(**over):
            return self.c.post("/api/v1/experiments/validate", json={**BODY, **over}).get_json()["use_job"]

        self.assertFalse(use_job())
        self.assertTrue(use_job(n=1000, trials=600_000))
        self.service.limits = Limits(heavy_seconds=None)
        self.assertFalse(use_job(n=1000, trials=600_000))


class InvalidInputTests(InlineBase):
    def test_same_refusals_as_a_direct_run_and_nothing_is_queued(self):
        cases = [
            ({**BODY, "n": 0}, (422, "invalid_parameters")),
            ({**BODY, "bogus": 1}, (422, "invalid_parameters")),
            ({**BODY, "generator": {"id": "ghost", "params": {}}}, (422, "unknown_plugin")),
            ({**BODY, "statistic": {"id": "count_of", "params": {"target": "x"}}}, (422, "invalid_parameters")),
            ({**BODY, "n": 1_000_000, "trials": 2_000_000}, (422, "limit_exceeded")),
        ]
        for body, expected in cases:
            with self.subTest(expected=expected, body=body):
                self.assertEqual(self.error(self.c.post("/api/v1/jobs", json=body)), expected)
        r = self.c.post("/api/v1/jobs", data="not json", content_type="application/json")
        self.assertEqual(self.error(r), (400, "malformed_request"))
        self.assertEqual(self.spawned, [])
        self.assertIsNone(self.store.claim())


class QueueLimitTests(InlineBase):
    LIMITS = {"max_queued_jobs": 2}

    def test_full_queue_answers_429(self):
        self.submit(seed=1)
        self.submit(seed=2)
        r = self.c.post("/api/v1/jobs", json=BODY)
        self.assertEqual(self.error(r), (429, "server_busy"))
        self.assertEqual(r.headers["Retry-After"], "10")
        self.drain()
        self.submit(seed=3)


class CancelTests(InlineBase):
    def test_queued_job(self):
        job_id = self.submit()
        r = self.c.delete(f"/api/v1/jobs/{job_id}")
        self.assertEqual((r.status_code, r.get_json()["status"]), (200, "cancelled"))
        self.drain()
        self.assertEqual(self.status(job_id)["status"], "cancelled")
        self.assertEqual(self.error(self.c.get(f"/api/v1/jobs/{job_id}/result")), (409, "cancelled"))

    def test_running_job_stops_at_the_next_block(self):
        job_id = self.submit()
        real = self.store.progress
        calls, answers = [], []

        def progress(j, token, done, total):
            calls.append(done)
            r = self.c.delete(f"/api/v1/jobs/{job_id}")
            answers.append((r.status_code, r.get_json()["status"], r.get_json()["cancel_requested"]))
            return real(j, token, done, total)

        self.store.progress = progress
        self.drain()
        self.assertEqual(answers, [(202, "running", True)])
        self.assertEqual(calls, [2000])  # stopped after the first of five blocks
        job = self.status(job_id)
        self.assertEqual((job["status"], job["progress"]["done"]), ("cancelled", 2000))

    def test_cancelling_a_finished_job_changes_nothing(self):
        job_id = self.submit()
        self.drain()
        r = self.c.delete(f"/api/v1/jobs/{job_id}")
        self.assertEqual((r.status_code, r.get_json()["status"]), (200, "succeeded"))
        self.assertEqual(self.c.get(f"/api/v1/jobs/{job_id}/result").status_code, 200)


class UnknownAndExpiredTests(InlineBase):
    def check_all(self, job_id, expected):
        for method, path in (("get", ""), ("get", "/result"), ("delete", "")):
            with self.subTest(method=method, path=path):
                self.assertEqual(self.error(getattr(self.c, method)(f"/api/v1/jobs/{job_id}{path}")), expected)

    def test_unknown_and_malformed_ids(self):
        for job_id in ("0" * 32, "abc", "x" * 32, "1' OR '1'='1"):
            with self.subTest(job_id=job_id):
                self.check_all(job_id, (404, "job_not_found"))

    def test_finished_job_expires_and_is_later_forgotten(self):
        clock = self.store.clock = Clock()
        job_id = self.submit()
        self.drain()
        clock.now += 3599
        self.assertEqual(self.status(job_id)["status"], "succeeded")
        clock.now += 2
        self.check_all(job_id, (410, "job_expired"))
        clock.now += 3600
        self.check_all(job_id, (404, "job_not_found"))

    def test_a_job_nobody_could_start_expires(self):
        clock = self.store.clock = Clock()
        job_id = self.submit()
        clock.now += 3601
        self.check_all(job_id, (410, "job_expired"))


class RunnerFailureTests(InlineBase):
    def test_a_job_whose_runner_died_is_reported_as_interrupted(self):
        clock = self.store.clock = Clock()
        job_id = self.submit()
        self.store.claim()  # a runner takes the job ... and is killed
        clock.now += self.store.stale_after + 1
        job = self.status(job_id)
        self.assertEqual((job["status"], job["error"]["code"]), ("failed", "job_interrupted"))
        self.assertEqual(self.error(self.c.get(f"/api/v1/jobs/{job_id}/result")), (500, "job_interrupted"))

    def test_a_late_runner_cannot_overwrite_a_job_already_given_up(self):
        clock = self.store.clock = Clock()
        job_id = self.submit()
        self.store.claim()
        clock.now += self.store.stale_after + 1
        self.status(job_id)  # marked as interrupted
        self.assertTrue(self.store.progress(job_id, "old", 4000, 9000), "the late runner is told to stop")
        self.store.finish(job_id, "succeeded", result="{}")
        job = self.status(job_id)
        self.assertEqual((job["status"], job["error"]["code"]), ("failed", "job_interrupted"))

    def test_polling_starts_a_new_runner_if_the_first_one_vanished(self):
        clock = self.store.clock = Clock()
        job_id = self.submit()
        self.assertEqual(len(self.spawned), 1)
        self.status(job_id)
        self.assertEqual(len(self.spawned), 1)  # one runner per slot
        clock.now += self.store.stale_after + 1  # it never reported
        self.status(job_id)
        self.assertEqual(len(self.spawned), 2)


class RealRunnerTests(Base):
    """The real thing: ``python -m probsim.service.job_runner``."""

    def wait(self, job_id, timeout=90):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            job = self.status(job_id)
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.1)
        self.fail("the job did not finish")

    def tearDown(self):
        for child in self.manager._children:
            try:
                child.wait(timeout=30)
            except Exception:
                child.kill()
                child.wait()

    def test_two_jobs_are_computed_by_a_runner_process(self):
        a, b = self.submit(seed=1), self.submit(seed=2)
        self.assertEqual([self.wait(a)["status"], self.wait(b)["status"]], ["succeeded", "succeeded"])
        direct = self.c.post("/api/v1/experiments", json={**BODY, "seed": 2}).get_json()
        self.assertEqual(self.c.get(f"/api/v1/jobs/{b}/result").get_json()["summary"], direct["summary"])


if __name__ == "__main__":
    unittest.main()
