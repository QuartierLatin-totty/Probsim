"""X_1, ..., X_n independent and identically distributed from any registered Distribution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.errors import ParameterError
from ...core.generator import Generator
from ...core.params import ComponentRef, Params, param
from ...core.plugin import Preset
from ...core.types import PathBatch, PathSpace
from ...registries import distributions, generators


def _dist(id_: str, **params) -> dict:
    return {"distribution": {"id": id_, "params": params}}


@generators.register
class IIDGenerator(Generator):
    id = "iid"
    display_name = "Independent draws (iid)"
    description = (
        "X_1..X_n are independent copies of one distribution: coin flips, dice, "
        "Normal, Exponential, Poisson, ..."
    )

    @dataclass(frozen=True)
    class Params(Params):
        distribution: ComponentRef = param(
            default_factory=lambda: ComponentRef("normal", {"mu": 0.0, "sigma": 1.0}),
            description="Which distribution each X_t follows",
            plugin_kind="distribution",
        )

    presets = (
        Preset("Standard normal", _dist("normal", mu=0, sigma=1)),
        Preset("Exponential (rate 1)", _dist("exponential", rate=1)),
        Preset("Poisson (rate 3)", _dist("poisson", rate=3)),
        Preset("Fair coin", _dist("bernoulli", p=0.5)),
        Preset("Fair die", _dist("finite_discrete", values=[1, 2, 3, 4, 5, 6], probs=[1 / 6] * 6)),
        Preset("Cauchy (LLN fails)", _dist("cauchy", loc=0, scale=1)),
    )

    def __init__(self, params):
        super().__init__(params)
        try:
            self.distribution = distributions.create(params.distribution)
        except ParameterError as exc:
            raise exc.with_prefix("distribution", "params") from exc
        self._space = PathSpace(self.distribution.kind)

    # RNG layout contract (core/rng_layout.py). Rows are drawn one after another from a single
    # distribution call, so drawing fewer rows is a prefix of drawing more; guarded by a test.
    rng_prefix_stable = True

    def elements_per_trial(self, n: int) -> int:
        return n  # frozen: part of the RNG layout, do not change without a new layout / version

    def path_space(self) -> PathSpace:
        return self._space

    def sample(self, n: int, trials: int, rng: np.random.Generator) -> PathBatch:
        return PathBatch(self.distribution.sample(rng, (trials, n)), self._space)
