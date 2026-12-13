"""Simple random sampling WITHOUT replacement from a finite population.

The path (X_1, ..., X_n) is the first n entries of a uniformly random permutation of the
population, so X_t are *exchangeable but not independent*. That is the whole point: the
variance of the sample mean shrinks by the finite-population correction (N-n)/(N-1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.errors import ParameterError
from ...core.generator import Generator
from ...core.params import Params, param
from ...core.plugin import Preset
from ...core.types import PathBatch, PathSpace, ValueKind
from ...registries import generators

MAX_POPULATION = 1_000_000


@generators.register
class WithoutReplacementGenerator(Generator):
    id = "without_replacement"
    display_name = "Sampling without replacement"
    description = (
        "Draw n items one by one from a finite population and never put them back "
        "(lottery tickets, cards, an urn of coloured balls). Give exactly one of: "
        "range_size, values, or urn."
    )

    @dataclass(frozen=True)
    class Params(Params):
        range_size: int | None = param(None, ge=1, le=MAX_POPULATION, description="Population is the integers 1..N")
        values: list[float] | None = param(None, max_items=100_000, description="Explicit numeric population (repeats allowed)")
        urn: dict[str, int] | None = param(None, max_items=1000, description='Categorical population, e.g. {"red": 5, "blue": 3}')

        def check(self):
            given = [name for name in ("range_size", "values", "urn") if getattr(self, name) is not None]
            if len(given) != 1:
                raise ValueError(f"give exactly one of range_size, values, urn (got {given or 'none'})")
            if self.values is not None and not self.values:
                raise ValueError("values must not be empty")
            if self.urn is not None:
                if not self.urn or any(c < 1 for c in self.urn.values()):
                    raise ValueError("urn needs at least one label and every count must be >= 1")
                if sum(self.urn.values()) > MAX_POPULATION:
                    raise ValueError(f"urn holds more than {MAX_POPULATION} items")

    presets = (
        Preset("Tickets numbered 1-10", {"range_size": 10, "values": None, "urn": None}),
        Preset("Urn: 5 red, 5 blue", {"range_size": None, "values": None, "urn": {"red": 5, "blue": 5}}),
        Preset("Lottery 1-49", {"range_size": 49, "values": None, "urn": None}),
    )

    def __init__(self, params):
        super().__init__(params)
        p = params
        if p.urn is not None:
            labels = tuple(p.urn)
            self._population = np.repeat(np.arange(len(labels), dtype=np.int64), list(p.urn.values()))
            self._space = PathSpace(ValueKind.CATEGORICAL, labels)
        elif p.values is not None:
            arr = np.asarray(p.values, dtype=np.float64)
            if np.all(arr == np.round(arr)) and np.all(np.abs(arr) < 2**53):
                self._population = arr.astype(np.int64)
                self._space = PathSpace(ValueKind.INTEGER)
            else:
                self._population = arr
                self._space = PathSpace(ValueKind.REAL)
        else:
            self._population = np.arange(1, p.range_size + 1, dtype=np.int64)
            self._space = PathSpace(ValueKind.INTEGER)

    # exposed for the theory layer -------------------------------------------------
    @property
    def population(self) -> np.ndarray:
        """Population values (or category codes for an urn)."""
        return self._population

    @property
    def population_size(self) -> int:
        return int(self._population.size)

    # Generator contract -----------------------------------------------------------
    def path_space(self) -> PathSpace:
        return self._space

    def check_length(self, n: int) -> None:
        if n > self.population_size:
            raise ParameterError(
                f"cannot draw n={n} items without replacement from a population of {self.population_size}",
                [{"loc": ["n"], "message": f"must be <= {self.population_size}"}],
            )

    # RNG layout contract (core/rng_layout.py). ``rng.permuted(axis=1)`` shuffles row after row, so
    # drawing fewer rows is a prefix of drawing more. This relies on NumPy's implementation and is
    # guarded by a test (``check_prefix_stability``); the guarantee is scoped to one NumPy version.
    rng_prefix_stable = True

    def elements_per_trial(self, n: int) -> int:
        return self.population_size + n  # frozen: part of the RNG layout (one shuffled index row per trial)

    def work_per_trial(self, n: int) -> int:
        return self.population_size + n  # one shuffled index row of length N per trial

    def sample(self, n: int, trials: int, rng: np.random.Generator) -> PathBatch:
        big_n = self.population_size
        # Row i is an independent uniform random permutation of 0..N-1 (Fisher-Yates per row);
        # its first n entries are an ordered simple random sample without replacement.
        idx = np.tile(np.arange(big_n, dtype=np.int64), (trials, 1))
        rng.permuted(idx, axis=1, out=idx)
        return PathBatch(self._population[idx[:, :n]], self._space)
