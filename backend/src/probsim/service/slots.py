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


ENV_SLOTS = "PROBSIM_HEAVY_SLOTS"
_CLOCK_SLACK = 60.0  # a lease "taken" further in the future than this means the clock was set back


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _quota_of(directory: Path, version: int) -> float | None:
    """CPUs allowed by the bandwidth limit of one cgroup directory, or ``None`` if it sets none."""
    try:
        if version == 2:
            quota, period = (_read(directory / "cpu.max") or "max 0").split()
        else:
            quota, period = _read(directory / "cpu.cfs_quota_us"), _read(directory / "cpu.cfs_period_us")
        if quota is None or quota == "max" or int(quota) <= 0:
            return None
        return int(quota) / int(period)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def cgroup_cpu_quota(membership: str | os.PathLike = "/proc/self/cgroup",
                     root: str | os.PathLike = "/sys/fs/cgroup") -> float | None:
    """The tightest CPU bandwidth limit on this process (``docker --cpus``, Kubernetes limits).

    Affinity does not show such a limit: a container restricted to 2 CPUs still sees all of the host's.
    Looks at the process's cgroup and every ancestor, for cgroup v2 and v1. ``None`` if there is none
    (or not on Linux).
    """
    root = Path(root)
    limits = []
    for line in (_read(Path(membership)) or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and not controllers:
            version, bases = 2, [root, root / "unified"]
        elif "cpu" in controllers.split(","):
            version, bases = 1, [root / "cpu", root / "cpu,cpuacct"]
        else:
            continue
        for base in bases:
            directory = base / path.lstrip("/")
            while True:  # inside a container the path may not exist below the mount; its ancestors do
                quota = _quota_of(directory, version)
                if quota is not None:
                    limits.append(quota)
                if directory == base:
                    break
                directory = directory.parent
    return min(limits, default=None)


def available_cpus() -> int:
    """CPUs this process can actually use: affinity (cpuset) and cgroup quota, rounded down."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13+, also honours affinity on Windows
        cpus = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count()
    cpus = cpus or 1
    quota = cgroup_cpu_quota()
    if quota is not None:
        cpus = min(cpus, int(quota))
    return max(1, cpus)


def default_capacity() -> int:
    return max(1, available_cpus() - 1)  # leave one CPU for the small requests


def configured_capacity() -> int:
    """``PROBSIM_HEAVY_SLOTS`` if the operator set it, else what the CPUs allow."""
    override = os.environ.get(ENV_SLOTS, "").strip()
    if not override:
        return default_capacity()
    if not override.isdigit() or int(override) < 1:
        raise ValueError(f"{ENV_SLOTS} must be an integer >= 1 (got {override!r})")
    return int(override)


def default_path() -> Path:
    """One file per operating-system user: servers of one user on one machine share the CPU anyway."""
    owner = os.getuid() if hasattr(os, "getuid") else "user"  # Windows: the temp directory is per user
    return Path(tempfile.gettempdir()) / f"probsim-slots-{owner}.sqlite3"


class HeavySlots:
    def __init__(self, path: str | os.PathLike, capacity: int, lease_seconds: float,
                 clock: Callable[[], float] = time.time, busy_timeout: float = 5.0):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if not (math.isfinite(lease_seconds) and lease_seconds > 0):
            raise ValueError("lease_seconds must be positive")
        self.path, self.capacity, self.lease_seconds = str(path), capacity, lease_seconds
        self._clock, self.busy_timeout = clock, busy_timeout
        with self._transaction():  # fail at start-up if the file cannot be used
            pass

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """A short write transaction on a fresh connection (safe across threads and processes)."""
        with contextlib.closing(sqlite3.connect(self.path, timeout=self.busy_timeout, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")  # one writer at a time: counting and inserting cannot race
            try:
                # Every time, not only at start-up: cleaners of temporary directories may delete the file.
                db.execute("CREATE TABLE IF NOT EXISTS slots "
                           "(token TEXT PRIMARY KEY, expires REAL, ready REAL, taken REAL)")
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _take(self, expected_seconds: float) -> str | None:
        now = self._clock()
        with self._transaction() as db:
            db.execute("DELETE FROM slots WHERE expires <= ? OR taken > ?", (now, now + _CLOCK_SLACK))
            held, ready = db.execute("SELECT COUNT(*), MIN(ready) FROM slots").fetchone()
            if held < self.capacity:
                token = uuid.uuid4().hex
                db.execute("INSERT INTO slots VALUES (?, ?, ?, ?)",
                           (token, now + self.lease_seconds, now + expected_seconds, now))
                return token
        wait = max(1, math.ceil(ready - now))
        raise ServerBusyError(
            f"the server is busy with other large experiments; try again in about {wait} s",
            retry_after=wait,
        )

    @contextlib.contextmanager
    def hold(self, expected_seconds: float) -> Iterator[None]:
        """Occupy a slot for the block, or raise ``ServerBusyError`` at once (no waiting)."""
        token = None
        try:
            token = self._take(expected_seconds)
        except sqlite3.Error as exc:
            if "locked" in str(exc) or "busy" in str(exc):  # contention: the limit must still hold
                raise ServerBusyError("the server is busy; try again in a moment", retry_after=1) from exc
            # The database is broken: keep serving, the deadline still bounds every run.
            log.exception("cannot use the slot database %s; running without the limit", self.path)
        try:
            yield
        finally:
            if token is not None:
                try:
                    with self._transaction() as db:
                        db.execute("DELETE FROM slots WHERE token = ?", (token,))
                except sqlite3.Error:
                    log.exception("cannot release a slot in %s; it expires by itself", self.path)
