"""Asynchronous experiments (P4-02, ADR 0003): a job table in SQLite and runner processes.

``submit`` stores the request and returns at once. A *runner* (``job_runner``, a separate Python
process) takes queued jobs one by one, computing each while holding a heavy-run slot, and exits when
the queue is empty. Every web worker process sees the same table, so any of them can answer for any
job. Runners are started on demand; at most ``capacity`` of them exist.

States: ``queued`` -> ``running`` -> ``succeeded`` | ``failed`` | ``cancelled``; a finished job is
readable for ``ttl`` seconds, then answers ``job_expired`` and is later forgotten.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterator

from ..core.errors import JobExpiredError, JobNotFinishedError, JobNotFoundError, ServerBusyError

_ID = re.compile(r"^[0-9a-f]{32}$")
ACTIVE, FINISHED = ("queued", "running"), ("succeeded", "failed", "cancelled")

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, status TEXT, request TEXT, created REAL, "
    "finished REAL, heartbeat REAL, done INTEGER, total INTEGER, cancel INTEGER, result TEXT, "
    "error TEXT, http_status INTEGER)",
    "CREATE TABLE IF NOT EXISTS runners (token TEXT PRIMARY KEY, heartbeat REAL)",
)


def default_jobs_path() -> Path:
    owner = os.getuid() if hasattr(os, "getuid") else "user"
    return Path(tempfile.gettempdir()) / f"probsim-jobs-{owner}.sqlite3"


class JobStore:
    """All state changes are single transactions, so processes cannot see half of one."""

    def __init__(self, path: str | os.PathLike, *, ttl: float = 3600, stale_after: float = 40,
                 max_queued: int = 20, clock: Callable[[], float] = time.time):
        self.path, self.ttl, self.stale_after, self.max_queued = str(path), ttl, stale_after, max_queued
        self.clock = clock
        with self._transaction():
            pass
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)  # results and job ids are not for other users of the machine

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with contextlib.closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            try:
                for statement in _SCHEMA:
                    db.execute(statement)
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _sweep(self, db: sqlite3.Connection, now: float) -> None:
        """Fail jobs whose runner died, expire old queued ones, forget long-finished ones."""
        lost = json.dumps({"code": "job_interrupted", "message": "the process computing this job stopped; "
                           "submit it again", "details": []})
        db.execute("UPDATE jobs SET status='failed', finished=?, error=?, http_status=500 "
                   "WHERE status='running' AND heartbeat <= ?", (now, lost, now - self.stale_after))
        db.execute("UPDATE jobs SET status='cancelled', finished=? WHERE status='queued' AND created <= ?",
                   (now - self.ttl, now - self.ttl))  # nobody could start it for a whole ttl: expired
        db.execute("DELETE FROM jobs WHERE finished <= ?", (now - 2 * self.ttl,))
        db.execute("UPDATE jobs SET result=NULL WHERE finished <= ?", (now - self.ttl,))
        db.execute("DELETE FROM runners WHERE heartbeat <= ?", (now - self.stale_after,))

    def _row(self, db: sqlite3.Connection, job_id: str, now: float) -> sqlite3.Row:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone() if _ID.match(job_id) else None
        if row is None:
            raise JobNotFoundError("no such job")
        if row["finished"] is not None and row["finished"] <= now - self.ttl:
            raise JobExpiredError("this job's result has expired; submit the experiment again")
        return row

    def _view(self, row: sqlite3.Row) -> dict[str, Any]:
        finished = row["finished"]
        return {
            "id": row["id"], "status": row["status"],
            "progress": {"done": row["done"], "total": row["total"]},
            "seed": json.loads(row["request"])["seed"],
            "cancel_requested": bool(row["cancel"]),
            "created": row["created"], "finished": finished,
            "expires": None if finished is None else finished + self.ttl,
            "error": None if row["error"] is None else json.loads(row["error"]),
        }

    # -- used by the web processes ------------------------------------------------
    def add(self, request: dict[str, Any]) -> str:
        now, job_id = self.clock(), uuid.uuid4().hex
        with self._transaction() as db:
            self._sweep(db, now)
            queued = db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued'").fetchone()[0]
            if queued >= self.max_queued:
                raise ServerBusyError(f"{queued} experiments are already waiting; try again later", retry_after=10)
            db.execute("INSERT INTO jobs (id, status, request, created, done, total, cancel) "
                       "VALUES (?, 'queued', ?, ?, 0, ?, 0)",
                       (job_id, json.dumps(request), now, request["trials"]))
        return job_id

    def get(self, job_id: str) -> dict[str, Any]:
        now = self.clock()
        with self._transaction() as db:
            self._sweep(db, now)
            return self._view(self._row(db, job_id, now))

    def result(self, job_id: str) -> tuple[str | None, dict | None, int]:
        """(result JSON, None, 200) or, for a failed or cancelled job, (None, error, HTTP status)."""
        now = self.clock()
        with self._transaction() as db:
            self._sweep(db, now)
            row = self._row(db, job_id, now)
        if row["status"] in ACTIVE:
            raise JobNotFinishedError(f"the job is {row['status']}; poll its status until it has finished")
        if row["status"] == "succeeded":
            return row["result"], None, 200
        if row["status"] == "cancelled":
            return None, {"code": "cancelled", "message": "the job was cancelled", "details": []}, 409
        return None, json.loads(row["error"]), row["http_status"]

    def cancel(self, job_id: str) -> dict[str, Any]:
        """A queued job is cancelled now; a running one at its next block; a finished one is unchanged."""
        now = self.clock()
        with self._transaction() as db:
            self._sweep(db, now)
            self._row(db, job_id, now)
            db.execute("UPDATE jobs SET status='cancelled', finished=? WHERE id=? AND status='queued'", (now, job_id))
            db.execute("UPDATE jobs SET cancel=1 WHERE id=? AND status='running'", (job_id,))
            return self._view(self._row(db, job_id, now))

    def reserve_runner(self, capacity: int) -> str | None:
        """A token for a new runner if jobs wait and fewer than ``capacity`` runners are alive."""
        now = self.clock()
        with self._transaction() as db:
            self._sweep(db, now)
            queued = db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued'").fetchone()[0]
            alive = db.execute("SELECT COUNT(*) FROM runners").fetchone()[0]
            if not queued or alive >= capacity:
                return None
            token = secrets.token_hex(8)
            db.execute("INSERT INTO runners VALUES (?, ?)", (token, now))
            return token

    # -- used by runners ------------------------------------------------------------
    def waiting(self, token: str) -> bool:
        """Keep the runner alive; if nothing is queued, deregister it in the same transaction."""
        now = self.clock()
        with self._transaction() as db:
            self._sweep(db, now)
            if db.execute("SELECT 1 FROM jobs WHERE status='queued'").fetchone() is None:
                db.execute("DELETE FROM runners WHERE token=?", (token,))
                return False
            db.execute("INSERT OR REPLACE INTO runners VALUES (?, ?)", (token, now))
            return True

    def drop_runner(self, token: str) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM runners WHERE token=?", (token,))

    def claim(self) -> tuple[str, dict[str, Any]] | None:
        now = self.clock()
        with self._transaction() as db:
            row = db.execute("SELECT id, request FROM jobs WHERE status='queued' ORDER BY created, rowid").fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='running', heartbeat=? WHERE id=?", (now, row["id"]))
            return row["id"], json.loads(row["request"])

    def progress(self, job_id: str, token: str, done: int, total: int) -> bool:
        """Record progress; returns True if the job should stop."""
        now = self.clock()
        with self._transaction() as db:
            db.execute("UPDATE runners SET heartbeat=? WHERE token=?", (now, token))
            db.execute("UPDATE jobs SET done=?, total=?, heartbeat=? WHERE id=? AND status='running'",
                       (done, total, now, job_id))
            row = db.execute("SELECT status, cancel FROM jobs WHERE id=?", (job_id,)).fetchone()
            return row is None or row["status"] != "running" or bool(row["cancel"])

    def finish(self, job_id: str, status: str, *, result: str | None = None,
               error: dict | None = None, http_status: int | None = None) -> None:
        with self._transaction() as db:
            db.execute("UPDATE jobs SET status=?, finished=?, result=?, error=?, http_status=?, "
                       "done=CASE WHEN ?='succeeded' THEN total ELSE done END WHERE id=? AND status='running'",
                       (status, self.clock(), result, None if error is None else json.dumps(error),
                        http_status, status, job_id))


class JobManager:
    """What a web process needs: validate and store a job, answer about jobs, start runners."""

    def __init__(self, store: JobStore, service, slots_path: str | os.PathLike, capacity: int,
                 spawn: Callable[[list[str]], Any] | None = None):
        self.store, self.service = store, service
        self.slots_path, self.capacity = str(slots_path), capacity
        self._spawn = spawn or self._popen
        self._children: list[subprocess.Popen] = []
        self._lock = threading.Lock()

    def submit(self, req) -> dict[str, Any]:
        seed = req.seed if req.seed is not None else secrets.randbits(52)
        self.service.build(req, seed)  # invalid or over-budget requests fail here, as in a direct run
        job_id = self.store.add({
            "generator": req.generator.to_dict(), "statistic": req.statistic.to_dict(), "n": req.n,
            "trials": req.trials, "seed": seed, "examples": req.examples,
            **({"rng_layout": req.rng_layout} if req.rng_layout else {}),
        })
        self.kick()
        return self.store.get(job_id)

    def status(self, job_id: str) -> dict[str, Any]:
        view = self.store.get(job_id)
        if view["status"] == "queued":
            self.kick()  # recovers if a runner died
        else:
            self._reap()
        return view

    def kick(self) -> None:
        self._reap()
        token = self.store.reserve_runner(self.capacity)
        if token is None:
            return
        config = json.dumps({"jobs": self.store.path, "slots": self.slots_path, "capacity": self.capacity,
                             "token": token, "ttl": self.store.ttl, "stale_after": self.store.stale_after,
                             "limits": asdict(self.service.limits)})
        try:
            self._spawn([sys.executable, "-m", "probsim.service.job_runner", config])
        except OSError:
            self.store.drop_runner(token)
            raise

    def _popen(self, command: list[str]) -> None:
        package_root = str(Path(__file__).resolve().parents[2])  # so the child finds this very probsim
        path = os.pathsep.join(p for p in (package_root, os.environ.get("PYTHONPATH")) if p)
        child = subprocess.Popen(command, env={**os.environ, "PYTHONPATH": path}, stdin=subprocess.DEVNULL)
        with self._lock:
            self._children.append(child)

    def _reap(self) -> None:
        with self._lock:
            self._children = [c for c in self._children if c.poll() is None]
