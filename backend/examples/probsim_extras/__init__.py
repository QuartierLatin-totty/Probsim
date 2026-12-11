"""Example third-party plugin package: one Generator and one Statistic.

Nothing in probsim's core changes. Install this package (``pip install -e .``) and the
entry points in pyproject.toml make both plugins appear in the catalog and the UI.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probsim.core import Generator, Params, PathBatch, PathSpace, Preset, Statistic, ValueKind, param
from probsim.registries import generators, statistics


@generators.register
class RandomWalk(Generator):
    id = "random_walk"
    display_name = "Simple random walk"
    description = "X_t = S_t, the position after t steps of +1 (prob p_up) or -1. Starts at 0 before X_1."
    presets = (Preset("Symmetric walk", {"p_up": 0.5}), Preset("Drift upward", {"p_up": 0.6}))

    @dataclass(frozen=True)
    class Params(Params):
        p_up: float = param(0.5, ge=0, le=1, description="Probability of a +1 step")

    def path_space(self) -> PathSpace:
        return PathSpace(ValueKind.INTEGER)

    def sample(self, n, trials, rng) -> PathBatch:
        steps = np.where(rng.random((trials, n)) < self.params.p_up, 1, -1).astype(np.int64)
        return PathBatch(np.cumsum(steps, axis=1), self.path_space())


@statistics.register
class MeanAbsDeviation(Statistic):
    id = "mean_abs_deviation"
    display_name = "Mean absolute deviation"
    description = "(1/n) * sum |X_i - mean|: a spread measure less sensitive to outliers than the variance."

    def compute(self, batch: PathBatch) -> np.ndarray:
        v = batch.values.astype(np.float64, copy=False)
        return np.abs(v - v.mean(axis=1, keepdims=True)).mean(axis=1)
