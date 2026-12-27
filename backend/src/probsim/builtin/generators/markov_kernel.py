"""The Markov chain's time loop, in two interchangeable backends (ADR 0002, P3-04).

For every step ``t`` and trial ``j`` both backends compute::

    out[t, j] = number of states c with cum[previous state of j, c] <= u[t, j]

from uniforms that the caller has already drawn with NumPy. A backend only does integer
bookkeeping and comparisons (no random numbers, no ``log`` / ``exp``), so the two return the
same integers on every platform and the RNG layout does not depend on which one is used.

Which backend is used is decided once per process, by ``PROBSIM_KERNEL``:

``auto`` (default)
    Numba if it can be imported and compiled, otherwise NumPy.
``numpy``
    Never use Numba.
``numba``
    Require Numba and fail loudly if it cannot be used (CI uses this, so that a broken
    install cannot silently test the NumPy path twice).

Numba is an optional dependency: ``pip install "probsim[fast]"``.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

ENV_VAR = "PROBSIM_KERNEL"
CHOICES = ("auto", "numpy", "numba")

#: ``advance(cum, x, u, out)``: ``cum`` (k, k) float64, ``x`` (trials,) int64 states before the
#: first step, ``u`` (steps, trials) float64, ``out`` (steps, trials) int64, filled in place.
#: All arrays are C-contiguous.
Advance = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None]

_lock = threading.Lock()
_loaded: tuple[str, Advance] | None = None


def advance_numpy(cum: np.ndarray, x: np.ndarray, u: np.ndarray, out: np.ndarray) -> None:
    """Reference backend: one vectorised NumPy step per time step."""
    for t in range(u.shape[0]):
        x = np.count_nonzero(cum[x] <= u[t][:, None], axis=1)
        out[t] = x


def _advance_loops(cum, x, u, out):
    """The same definition as ``advance_numpy`` written as plain loops, for Numba to compile."""
    steps, trials = u.shape
    k = cum.shape[1]
    previous = x
    for t in range(steps):
        current = out[t]
        for j in range(trials):
            row = previous[j]
            v = u[t, j]
            state = 0
            for c in range(k):
                state += cum[row, c] <= v
            current[j] = state
        previous = current


def _compile_numba() -> Advance:
    """Compile (or load from Numba's on-disk cache) and run once, so no request pays for it."""
    import numba

    def build(cache: bool) -> Advance:
        fn = numba.njit(cache=cache, nogil=True)(_advance_loops)
        # The argument types and memory layouts must be those of real calls: this is the warm-up.
        fn(np.ones((1, 1)), np.zeros(1, dtype=np.int64), np.zeros((1, 1)), np.empty((1, 1), dtype=np.int64))
        return fn

    try:
        return build(cache=True)
    except Exception as exc:  # no writable cache directory, or writing the cache failed
        log.warning("Numba: compiling the Markov kernel without an on-disk cache (%s)", exc)
        return build(cache=False)


def _load() -> tuple[str, Advance]:
    choice = os.environ.get(ENV_VAR, "").strip().lower() or "auto"
    if choice not in CHOICES:
        raise ValueError(f"{ENV_VAR} must be one of {', '.join(CHOICES)} (got {choice!r})")
    if choice != "numpy":
        try:
            return "numba", _compile_numba()
        except Exception as exc:
            if choice == "numba":
                raise RuntimeError(f"{ENV_VAR}=numba, but the Numba kernel cannot be used: {exc}") from exc
            if isinstance(exc, ModuleNotFoundError) and exc.name == "numba":
                log.info("Numba is not installed: using the NumPy Markov kernel")
            else:
                log.warning("Numba cannot be used, falling back to the NumPy Markov kernel: %s", exc)
    return "numpy", advance_numpy


def _get() -> tuple[str, Advance]:
    global _loaded
    if _loaded is None:
        with _lock:
            if _loaded is None:
                _loaded = _load()
    return _loaded


def get_advance() -> Advance:
    return _get()[1]


def warm_up() -> str:
    """Select (and compile) the backend now; return its name, ``"numba"`` or ``"numpy"``."""
    return _get()[0]


def reset() -> None:
    """Forget the selected backend, so that the next use reads ``PROBSIM_KERNEL`` again (tests)."""
    global _loaded
    with _lock:
        _loaded = None
