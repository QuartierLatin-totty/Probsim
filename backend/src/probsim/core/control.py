"""Cooperative deadline, cancellation and progress for one experiment run (P3-03).

Nothing is interrupted from outside. The engine calls ``RunControl.check`` before every logical
block and before the analysis of the results; code whose single block can take seconds (the Markov
time loop, long ``running`` statistics, third-party plugins that care) calls :func:`checkpoint`.
When the deadline has passed or ``cancel`` was called, an error is raised and whatever had been
computed is discarded. Checking never changes a result.
"""
from __future__ import annotations

import contextlib
import math
import threading
import time
from contextvars import ContextVar
from typing import Callable, Iterator

from .errors import DeadlineExceededError, ExperimentCancelledError


class RunControl:
    """Use one instance per run.

    ``timeout``      seconds from now; ``None`` = no deadline.
    ``on_progress``  called as ``on_progress(done_trials, total_trials)`` when blocks finish.
    ``cancel()``     may be called from another thread (or from ``on_progress``).
    """

    def __init__(self, timeout: float | None = None, *, on_progress: Callable[[int, int], None] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
            raise ValueError("timeout must be a positive number of seconds, or None")
        self.timeout = timeout
        self._clock = clock
        self._deadline = None if timeout is None else clock() + timeout
        self._cancelled = threading.Event()
        self._on_progress = on_progress
        self._done = 0

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def remaining(self) -> float | None:
        """Seconds left before the deadline (may be negative), or ``None``."""
        return None if self._deadline is None else self._deadline - self._clock()

    def check(self) -> None:
        if self.cancelled:
            raise ExperimentCancelledError("the experiment was cancelled; no partial result is returned")
        if self._deadline is not None and self._clock() >= self._deadline:
            raise DeadlineExceededError(
                f"the experiment did not finish within {self.timeout:g} s and was stopped; "
                "no partial result is returned. Reduce n or trials."
            )

    def advance(self, trials: int, total: int) -> None:
        """Record finished trials (called by the engine)."""
        self._done += trials
        if self._on_progress is not None:
            self._on_progress(self._done, total)


_current: ContextVar[RunControl | None] = ContextVar("probsim_run_control", default=None)


@contextlib.contextmanager
def active(control: RunControl | None) -> Iterator[None]:
    """Make ``control`` the one that :func:`checkpoint` consults inside this block."""
    token = _current.set(control)
    try:
        yield
    finally:
        _current.reset(token)


def checkpoint() -> None:
    """Stop here if the running experiment is cancelled or out of time. No-op otherwise."""
    control = _current.get()
    if control is not None:
        control.check()
