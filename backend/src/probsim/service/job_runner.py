"""The process that computes queued jobs (started by ``JobManager``; see ``jobs``)."""
from __future__ import annotations

import json
import logging
import sys
import time

from ..core.control import RunControl
from ..core.errors import ExperimentCancelledError, ProbSimError, ServerBusyError
from ..plugins import load_all_plugins
from ..registries import distributions, generators, statistics, theory
from .experiment_service import ExperimentRequest, ExperimentService, Limits
from .jobs import JobStore
from .slots import HeavySlots

log = logging.getLogger("probsim.service.job_runner")
_PROGRESS_EVERY = 0.2  # seconds between writes of progress (and looks at the cancel flag)


def run_job(store: JobStore, service: ExperimentService, token: str, job_id: str, request: dict) -> None:
    """Compute one claimed job and record its outcome. Never raises for a failing experiment."""
    last = [float("-inf")]

    def on_progress(done: int, total: int) -> None:
        now = time.monotonic()
        if done >= total or now - last[0] >= _PROGRESS_EVERY:
            last[0] = now
            if store.progress(job_id, token, done, total):
                control.cancel()

    try:
        control = RunControl(service.limits.deadline_seconds, on_progress=on_progress)
        req = ExperimentRequest.from_json(request)
        payload = service.compute(req, request["seed"], control)
        store.finish(job_id, "succeeded", result=json.dumps(payload, allow_nan=False))
    except ExperimentCancelledError:
        store.finish(job_id, "cancelled")
    except ProbSimError as exc:
        store.finish(job_id, "failed", error=exc.to_dict(), http_status=exc.http_status)
    except Exception:
        log.exception("job %s failed", job_id)
        store.finish(job_id, "failed", http_status=500,
                     error={"code": "internal_error", "message": "unexpected server error", "details": []})


def run_queue(store: JobStore, service: ExperimentService, slots: HeavySlots, token: str,
              sleep=time.sleep) -> None:
    """Take jobs until none is queued. A job is claimed only while a heavy-run slot is held."""
    while store.waiting(token):
        try:
            with slots.hold(service.limits.heavy_seconds or 1.0):
                claimed = store.claim()
                if claimed is not None:
                    run_job(store, service, token, *claimed)
        except ServerBusyError:  # direct heavy requests occupy the slots: wait for one
            sleep(0.2)


def main(argv: list[str]) -> int:
    config = json.loads(argv[0])
    load_all_plugins()
    limits = Limits(**config["limits"])
    store = JobStore(config["jobs"], ttl=config["ttl"], stale_after=config["stale_after"])
    service = ExperimentService(generators, statistics, distributions, theory, limits=limits)
    slots = HeavySlots(config["slots"], config["capacity"], (limits.deadline_seconds or 300) + 15)
    try:
        run_queue(store, service, slots, config["token"])
    finally:
        store.drop_runner(config["token"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
