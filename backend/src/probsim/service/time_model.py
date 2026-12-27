"""Predicted run time of an experiment, used for admission control (P3-02, ADR 0002).

The prediction is a sum of parts (sampling, statistic, per-trial analysis, example paths, theory),
each a measured coefficient times the amount of work. The coefficients live in
``time_coefficients.py``, which ``benchmarks/calibrate.py --write`` regenerates on the machine
that will serve requests. The prediction is rough (factor 2 on the calibration machine); the
deadline (``Limits.deadline_seconds``) is what actually guarantees an upper bound.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from ..builtin import theory as builtin_theory
from ..builtin.generators import markov_kernel
from ..core import rng_layout
from ..core.generator import Generator
from ..core.statistic import Statistic
from ..core.types import ValueKind
from .time_coefficients import COEFFICIENTS

_LARGE_POPULATION = 100_000  # above this a permutation no longer fits the CPU cache
_POISSON_SWITCH = 10.0       # NumPy changes its Poisson algorithm at this rate


def _sampling(c: Mapping[str, Any], g: Generator, n: int, trials: int, block: int, kernel: str) -> float:
    blocks = -(-trials // block)
    drawn = trials if g.rng_prefix_stable else blocks * block
    if g.id == "iid":
        p = g.distribution.params
        dist = g.distribution.id
        if dist == "poisson":
            per = (c["poisson_base"] + c["poisson_per_rate"] * p.rate) if p.rate < _POISSON_SWITCH else c["poisson_large"]
        elif dist == "finite_discrete":
            per = c["finite_base"] + c["finite_per_log2"] * math.log2(len(p.values) + 1)
        else:
            per = c["iid"].get(dist, c["unknown_element"])
        return drawn * n * per
    if g.id == "without_replacement":
        size = g.population_size
        per_item = c["wo_item_large"] if size > _LARGE_POPULATION else c["wo_item"]
        return drawn * (size * per_item + n * c["wo_draw"])
    if g.id == "markov":
        m = c["markov"][kernel]
        return (n - 1) * (blocks * m["step"] + drawn * (m["trial_step"] + m["trial_step_state"] * g.n_states))
    return drawn * g.work_per_trial(n) * c["unknown_element"]  # third-party generator


def estimate_seconds(g: Generator, s: Statistic, n: int, trials: int, examples: int = 5, *,
                     kernel: str | None = None, coefficients: Mapping[str, Any] = COEFFICIENTS) -> float:
    """Seconds one in-process run is expected to take (parallel workers are not credited)."""
    c = coefficients
    kernel = kernel or markov_kernel.warm_up()
    block = rng_layout.block_trials(g.elements_per_trial(n))
    table = c["statistic" if g.path_space().kind is ValueKind.REAL else "statistic_integer"]
    per_element = table.get(s.id, c["unknown_element"])
    total = c["base"] + _sampling(c, g, n, trials, block, kernel) + trials * (n * per_element + c["per_trial"])

    shown = min(examples, trials)
    if shown and s.supports_running:  # f(X_1..X_k) for the example paths
        if s.id in ("variance", "std"):  # a Python loop over k, once per block that holds examples
            total += min(shown, -(-shown // block)) * n * c["running_variance_step"]
        total += shown * n * c["running_element"]

    if g.id == "markov" and s.id in ("mean", "count_of") and n * g.n_states**2 <= builtin_theory.MAX_MARKOV_THEORY_WORK:
        total += n * c["theory_markov_step"]  # exact expectation: a Python loop over n
    return total
