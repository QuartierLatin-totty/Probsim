"""A limit on how many heavy experiments run at the same time (ADR 0003).

Admission looks at one experiment at a time; several accepted ones that arrive together share the
CPU and all miss the deadline. A heavy run therefore has to hold one of ``capacity`` slots. The slots
are rows of a small SQLite table, so all worker processes of a server share them (also on Windows).
Every slot is a lease: a process that dies without releasing it only blocks it until the lease expires.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path
from typing import Callable, Iterator

from ..core.errors import ServerBusyError

log = logging.getLogger(__name__)


def available_cpus() -> int:
    """CPUs this process may use (respects affinity limits where the platform reports them)."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def default_capacity() -> int:
    return max(1, available_cpus() - 1)  # leave one CPU for the small requests


def default_path() -> Path:
    """One file per operating-system user: servers of one user on one machine share the CPU anyway."""
    owner = os.getuid() if hasattr(os, "getuid") else "user"  # Windows: the temp directory is per user
    return Path(tempfile.gettempdir()) / f"probsim-slots-{owner}.sqlite3"


class HeavySlots:
    def __init__(self, path: str | os.PathLike, capacity: int, lease_seconds: float,
                 clock: Callable[[], float] = time.time):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not (math.isfinite(lease_seconds) and lease_seconds > 0):
            raise ValueError("lease_seconds must be positive")
        self.path, self.capacity, self.lease_seconds = str(path), capacity, lease_seconds
        self._clock = clock
        with self._transaction() as db:  # fail at start-up if the file cannot be used
            db.execute("CREATE TABLE IF NOT EXISTS slots (token TEXT PRIMARY KEY, expires REAL, ready REAL)")

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """A short write transaction on a fresh connection (safe across threads and processes)."""
        with contextlib.closing(sqlite3.connect(self.path, timeout=5, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")  # one writer at a time: counting and inserting cannot race
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _take(self, expected_seconds: float) -> str | None:
        now = self._clock()
        with self._transaction() as db:
            db.execute("DELETE FROM slots WHERE expires <= ?", (now,))
            held, ready = db.execute("SELECT COUNT(*), MIN(ready) FROM slots").fetchone()
            if held < self.capacity:
                token = uuid.uuid4().hex
                db.execute("INSERT INTO slots VALUES (?, ?, ?)", (token, now + self.lease_seconds, now + expected_seconds))
                return token
        wait = max(1, math.ceil(ready - now))
        raise ServerBusyError(
            f"the server is busy with other large experiments; try again in about {wait} s",
            retry_after=wait,
        )

    @contextlib.contextmanager
    def hold(self, expected_seconds: float) -> Iterator[None]:
        """Occupy a slot for the block, or raise ``ServerBusyError`` at once (no waiting)."""
        try:
            token = self._take(expected_seconds)
        except sqlite3.Error:  # keep serving: the deadline still bounds every run
            log.exception("cannot use the slot database %s; running without the limit", self.path)
            token = None
        try:
            yield
        finally:
            if token is not None:
                try:
                    with self._transaction() as db:
                        db.execute("DELETE FROM slots WHERE token = ?", (token,))
                except sqlite3.Error:
                    log.exception("cannot release a slot in %s; it expires by itself", self.path)
