"""Finite-state, time-homogeneous Markov chain.

Convention: X_1 ~ initial distribution, and P(X_{t+1} = j | X_t = i) = P[i, j].
Row-stochastic ``transition_matrix`` P; state i is labelled ``states[i]``.

If ``state_values`` is given the path is numeric (so mean, variance, max ... make sense);
otherwise it is categorical and only label-based statistics (count_of, ...) apply.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...core.control import checkpoint
from ...core.errors import ParameterError
from ...core.generator import Generator
from ...core.params import Params, param
from ...core.plugin import Preset
from ...core.types import PathBatch, PathSpace, ValueKind
from ...registries import generators
from . import markov_kernel

MAX_STATES = 100
_TOL = 1e-8
#: Uniforms drawn per kernel call. Bounds the extra memory (512 KB); it never changes results,
#: because NumPy fills ``random((steps, trials))`` in the same order as ``steps`` separate calls.
_SLAB_ELEMENTS = 65_536


def _is_distribution(v: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(v)) and np.all(v >= 0) and abs(v.sum() - 1.0) <= _TOL)


@generators.register
class MarkovGenerator(Generator):
    id = "markov"
    display_name = "Markov chain"
    description = (
        "A finite-state chain: the next state depends only on the current one. "
        "Rows of the transition matrix must sum to 1."
    )

    @dataclass(frozen=True)
    class Params(Params):
        transition_matrix: list[list[float]] = param(
            default_factory=lambda: [[0.8, 0.2], [0.4, 0.6]],
            min_items=1, max_items=MAX_STATES,
            description="Row-stochastic matrix P[i][j] = P(next = j | now = i)",
        )
        states: list[str] | None = param(None, max_items=MAX_STATES, description="State labels (default '0', '1', ...)")
        state_values: list[float] | None = param(
            None, max_items=MAX_STATES,
            description="Numeric value of each state. Omit for a categorical path.",
        )
        initial_distribution: list[float] | None = param(
            None, max_items=MAX_STATES, description="P(X_1 = i). Default: start in state 0."
        )
        start_stationary: bool = param(False, description="Start from the stationary distribution instead")

        def check(self):
            k = len(self.transition_matrix)
            if any(len(row) != k for row in self.transition_matrix):
                raise ValueError(f"transition_matrix must be square ({k}x{k})")
            P = np.asarray(self.transition_matrix, dtype=float)
            if np.any(P < 0):
                raise ValueError("transition probabilities must be non-negative")
            bad = np.flatnonzero(np.abs(P.sum(axis=1) - 1.0) > _TOL)
            if bad.size:
                raise ValueError(f"row(s) {bad.tolist()} of transition_matrix do not sum to 1")
            if self.states is not None and (len(self.states) != k or len(set(self.states)) != k):
                raise ValueError(f"states must be {k} distinct labels")
            if self.state_values is not None and len(self.state_values) != k:
                raise ValueError(f"state_values must have {k} entries")
            if self.initial_distribution is not None:
                if self.start_stationary:
                    raise ValueError("give either initial_distribution or start_stationary, not both")
                if len(self.initial_distribution) != k or not _is_distribution(np.asarray(self.initial_distribution)):
                    raise ValueError(f"initial_distribution must be a probability vector of length {k}")

    presets = (
        Preset("Weather (sunny / rainy)", {
            "transition_matrix": [[0.8, 0.2], [0.4, 0.6]],
            "states": ["sunny", "rainy"], "state_values": None,
            "initial_distribution": None, "start_stationary": False,
        }),
        Preset("Sticky 0/1 chain (numeric)", {
            "transition_matrix": [[0.9, 0.1], [0.1, 0.9]],
            "states": None, "state_values": [0, 1],
            "initial_distribution": None, "start_stationary": True,
        }),
        Preset("Reflecting walk on {0..4}", {
            "transition_matrix": [
                [0, 1, 0, 0, 0], [.5, 0, .5, 0, 0], [0, .5, 0, .5, 0], [0, 0, .5, 0, .5], [0, 0, 0, 1, 0],
            ],
            "states": None, "state_values": [0, 1, 2, 3, 4],
            "initial_distribution": None, "start_stationary": False,
        }),
    )

    def __init__(self, params):
        super().__init__(params)
        P = np.asarray(params.transition_matrix, dtype=float)
        k = P.shape[0]
        self._P = P
        self._k = k
        self._cum = np.cumsum(P, axis=1)
        self._cum[:, -1] = 1.0  # rounding guard: inverse-CDF lookup can never fall off the end

        self.labels = tuple(params.states) if params.states is not None else tuple(str(i) for i in range(k))
        if params.state_values is None:
            self._state_values = None
            self._space = PathSpace(ValueKind.CATEGORICAL, self.labels)
        else:
            sv = np.asarray(params.state_values, dtype=float)
            if np.all(sv == np.round(sv)):
                self._state_values = sv.astype(np.int64)
                self._space = PathSpace(ValueKind.INTEGER)
            else:
                self._state_values = sv
                self._space = PathSpace(ValueKind.REAL)

        if params.start_stationary:
            self._init = self._stationary(P)
        elif params.initial_distribution is not None:
            self._init = np.asarray(params.initial_distribution, dtype=float)
        else:
            self._init = np.zeros(k)
            self._init[0] = 1.0
        self._init_cum = np.cumsum(self._init)
        self._init_cum[-1] = 1.0

    @staticmethod
    def _stationary(P: np.ndarray) -> np.ndarray:
        k = P.shape[0]
        A = P.T - np.eye(k)
        if np.linalg.matrix_rank(A) != k - 1:
            raise ParameterError(
                "the chain has no unique stationary distribution (it is reducible); "
                "give an explicit initial_distribution instead",
                [{"loc": ["start_stationary"], "message": "no unique stationary distribution"}],
            )
        pi, *_ = np.linalg.lstsq(np.vstack([A, np.ones(k)]), np.r_[np.zeros(k), 1.0], rcond=None)
        pi = np.clip(pi, 0.0, None)
        pi /= pi.sum()
        if not np.allclose(pi @ P, pi, atol=1e-9):
            raise ParameterError("could not compute a stationary distribution for this matrix")
        return pi

    # exposed for the theory layer -------------------------------------------------
    @property
    def n_states(self) -> int:
        return self._k

    @property
    def state_values(self) -> np.ndarray | None:
        return self._state_values

    @property
    def initial(self) -> np.ndarray:
        return self._init

    def state_marginals(self, n: int) -> np.ndarray:
        """Row t (0-based) is the exact law of X_{t+1}: pi_1 P^t. Shape (n, k)."""
        out = np.empty((n, self._k))
        dist = self._init
        for t in range(n):
            out[t] = dist
            dist = dist @ self._P
        return out

    # Generator contract -----------------------------------------------------------
    def path_space(self) -> PathSpace:
        return self._space

    # NOT prefix stable: time is the outer loop and every step draws one uniform for *each* trial, so
    # the stream position of trial j depends on how many trials are sampled together. The whole
    # block is therefore always drawn (core/rng_layout.py) and the needed rows are sliced.
    rng_prefix_stable = False

    def elements_per_trial(self, n: int) -> int:
        return n * self._k  # frozen: part of the RNG layout

    def work_per_trial(self, n: int) -> int:
        return n * self._k  # the inverse-CDF lookup compares against k cumulative probabilities

    def sample(self, n: int, trials: int, rng: np.random.Generator) -> PathBatch:
        # The recursion over time is inherently sequential: it runs in a kernel (markov_kernel.py),
        # fed with a slab of uniforms at a time. Same uniforms, same order as one draw per step.
        codes = np.empty((n, trials), dtype=np.int64)  # (time, trial): contiguous writes per step
        codes[0] = np.searchsorted(self._init_cum, rng.random(trials), side="right")
        advance = markov_kernel.get_advance()
        steps = max(1, _SLAB_ELEMENTS // max(1, trials))
        for t in range(1, n, steps):
            checkpoint()  # one block of long paths can take seconds
            u = rng.random((min(steps, n - t), trials))
            # inverse CDF: next state = number of cumulative probabilities <= u
            advance(self._cum, codes[t - 1], u, codes[t : t + u.shape[0]])
        codes = np.ascontiguousarray(codes.T)
        values = codes if self._state_values is None else self._state_values[codes]
        return PathBatch(values, self._space)
