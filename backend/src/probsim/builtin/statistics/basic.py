"""Built-in statistics. Every one is row-wise: Y[i] depends only on path i.

Adding a new statistic is ~10 lines: subclass ``Statistic``, declare ``requires``,
implement ``compute`` (vectorised over rows), and decorate with ``@statistics.register``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np

from ...core.control import checkpoint
from ...core.errors import ParameterError
from ...core.params import Params, param
from ...core.plugin import Preset
from ...core.statistic import Statistic
from ...core.types import PathBatch, PathSpace, ValueKind
from ...registries import statistics

_ALL_KINDS = frozenset(ValueKind)
_NUMERIC = frozenset({ValueKind.REAL, ValueKind.INTEGER})


@statistics.register
class Sum(Statistic):
    id = "sum"
    display_name = "Sum"
    description = "X_1 + ... + X_n."
    supports_running = True

    def output_kind(self, space: PathSpace) -> ValueKind:
        return space.kind  # a sum of integers is an integer

    def compute(self, batch: PathBatch) -> np.ndarray:
        return batch.values.sum(axis=1, dtype=np.float64 if batch.space.kind is ValueKind.REAL else np.int64).astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        return np.cumsum(batch.values, axis=1).astype(np.float64)


@statistics.register
class Mean(Statistic):
    id = "mean"
    display_name = "Sample mean"
    description = "The average (X_1 + ... + X_n) / n."
    supports_running = True

    def compute(self, batch: PathBatch) -> np.ndarray:
        return batch.values.mean(axis=1, dtype=np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        v = batch.values.astype(np.float64, copy=False)
        return np.cumsum(v, axis=1) / np.arange(1, v.shape[1] + 1)


@statistics.register
class Variance(Statistic):
    id = "variance"
    display_name = "Sample variance"
    description = (
        "Spread of the path around its own mean. ddof=1 divides by n-1 (unbiased for sigma^2); "
        "ddof=0 divides by n (biased low by the factor (n-1)/n)."
    )
    supports_running = True

    @dataclass(frozen=True)
    class Params(Params):
        ddof: Literal[0, 1] = param(1, description="Divisor is n - ddof")

    presets = (
        Preset("Unbiased (divide by n-1)", {"ddof": 1}),
        Preset("Plug-in (divide by n)", {"ddof": 0}),
    )

    def check_length(self, n: int) -> None:
        if n <= self.params.ddof:
            raise ParameterError(
                f"sample variance with ddof={self.params.ddof} needs n >= {self.params.ddof + 1}",
                [{"loc": ["n"], "message": f"must be >= {self.params.ddof + 1}"}],
            )

    def compute(self, batch: PathBatch) -> np.ndarray:
        # np.var is two-pass (subtracts the row mean first): stable, unlike E[X^2] - E[X]^2.
        return np.var(batch.values, axis=1, ddof=self.params.ddof, dtype=np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        """Welford's online update, vectorised over rows."""
        v = batch.values.astype(np.float64, copy=False)
        rows, n = v.shape
        ddof = self.params.ddof
        mean = np.zeros(rows)
        m2 = np.zeros(rows)
        out = np.full((rows, n), np.nan)
        for k in range(n):
            if k % 4096 == 0:
                checkpoint()  # a Python loop over the path: seconds for very long paths
            x = v[:, k]
            delta = x - mean
            mean += delta / (k + 1)
            m2 += delta * (x - mean)
            if k + 1 > ddof:
                out[:, k] = m2 / (k + 1 - ddof)
        return out


@statistics.register
class StdDev(Variance):
    id = "std"
    display_name = "Sample standard deviation"
    description = (
        "Square root of the sample variance. Even with ddof=1 it is BIASED for sigma "
        "(Jensen: E[sqrt(S^2)] < sqrt(E[S^2])) -- a classic thing to see in the histogram."
    )

    def compute(self, batch: PathBatch) -> np.ndarray:
        return np.sqrt(super().compute(batch))

    def running(self, batch: PathBatch) -> np.ndarray:
        return np.sqrt(super().running(batch))


@statistics.register
class CountOf(Statistic):
    id = "count_of"
    display_name = "Count of a value"
    description = "How many of X_1..X_n equal the target (a state label, or a number). Y is an integer."
    requires = _ALL_KINDS
    supports_running = True

    @dataclass(frozen=True)
    class Params(Params):
        target: str = param("1", description="A state label (categorical paths) or a number (numeric paths)")

    def resolve_target(self, space: PathSpace) -> float | int:
        if space.kind is ValueKind.CATEGORICAL:
            return space.encode(self.params.target)
        try:
            return float(self.params.target)
        except ValueError:
            raise ParameterError(
                f"target {self.params.target!r} is not a number",
                [{"loc": ["target"], "message": "must be a number for numeric paths"}],
            ) from None

    def check_compatible(self, space: PathSpace) -> None:
        super().check_compatible(space)
        self.resolve_target(space)  # fail early on an unknown state label

    def output_kind(self, space: PathSpace) -> ValueKind:
        return ValueKind.INTEGER

    def _indicator(self, batch: PathBatch) -> np.ndarray:
        return batch.values == self.resolve_target(batch.space)

    def compute(self, batch: PathBatch) -> np.ndarray:
        return np.count_nonzero(self._indicator(batch), axis=1).astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        return np.cumsum(self._indicator(batch), axis=1).astype(np.float64)


@statistics.register
class Maximum(Statistic):
    id = "maximum"
    display_name = "Maximum"
    description = "max(X_1, ..., X_n)."
    supports_running = True

    def output_kind(self, space: PathSpace) -> ValueKind:
        return space.kind

    def compute(self, batch: PathBatch) -> np.ndarray:
        return batch.values.max(axis=1).astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        return np.maximum.accumulate(batch.values, axis=1).astype(np.float64)


@statistics.register
class LastValue(Statistic):
    id = "last_value"
    display_name = "Last value X_n"
    description = "Only the final entry. For a Markov chain this is where it is at time n."
    supports_running = True

    def output_kind(self, space: PathSpace) -> ValueKind:
        return space.kind

    def compute(self, batch: PathBatch) -> np.ndarray:
        return batch.values[:, -1].astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        return batch.values.astype(np.float64)


@statistics.register
class Minimum(Statistic):
    id = "minimum"
    display_name = "Minimum"
    description = "min(X_1, ..., X_n)."
    supports_running = True

    def output_kind(self, space: PathSpace) -> ValueKind:
        return space.kind

    def compute(self, batch: PathBatch) -> np.ndarray:
        return batch.values.min(axis=1).astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        return np.minimum.accumulate(batch.values, axis=1).astype(np.float64)


@statistics.register
class Range(Statistic):
    id = "range"
    display_name = "Range (max - min)"
    description = "max(X_1..X_n) - min(X_1..X_n): a simple measure of spread that grows with n."
    supports_running = True

    def output_kind(self, space: PathSpace) -> ValueKind:
        return space.kind

    def compute(self, batch: PathBatch) -> np.ndarray:
        v = batch.values
        return (v.max(axis=1) - v.min(axis=1)).astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        v = batch.values
        return (np.maximum.accumulate(v, axis=1) - np.minimum.accumulate(v, axis=1)).astype(np.float64)


@statistics.register
class Median(Statistic):
    id = "median"
    display_name = "Sample median"
    description = "Middle value of the sorted path (average of the two middle values if n is even). Robust to outliers."

    def compute(self, batch: PathBatch) -> np.ndarray:
        return np.median(batch.values, axis=1).astype(np.float64)


@statistics.register
class FirstValue(Statistic):
    id = "first_value"
    display_name = "First value X_1"
    description = "Only the first entry. Compare its distribution with the mean's to see what averaging buys you."
    supports_running = True

    def output_kind(self, space: PathSpace) -> ValueKind:
        return space.kind

    def compute(self, batch: PathBatch) -> np.ndarray:
        return batch.values[:, 0].astype(np.float64)

    def running(self, batch: PathBatch) -> np.ndarray:
        return np.repeat(batch.values[:, :1].astype(np.float64), batch.length, axis=1)


@statistics.register
class CICoversMean(Statistic):
    """Indicator that a z-interval for the mean contains the true mean. Y is Bernoulli(coverage).

    * sigma given  -> interval xbar +/- z * sigma / sqrt(n): exact 95% for Normal data.
    * sigma = null -> plug in the sample sd s but keep the normal critical value z. This UNDER-covers
      for small n (the reason the t distribution exists): watch the mean of Y fall below 0.95.
    """

    id = "ci_covers_mean"
    display_name = "Confidence interval covers the true mean"
    description = (
        "1 if the z-interval for the mean contains the true mean, else 0. The average of Y over "
        "trials is the interval's actual coverage probability."
    )

    @dataclass(frozen=True)
    class Params(Params):
        true_mean: float = param(0.0, description="The true mean the interval should capture")
        confidence: float = param(0.95, gt=0, lt=1, description="Nominal confidence level")
        sigma: float | None = param(None, gt=0, description="Known population sd; leave empty to use the sample sd")

    presets = (
        Preset("Known sigma = 1 (exact)", {"true_mean": 0.0, "confidence": 0.95, "sigma": 1.0}),
        Preset("Estimated sigma (z-interval, under-covers)", {"true_mean": 0.0, "confidence": 0.95, "sigma": None}),
    )

    def check_length(self, n: int) -> None:
        if self.params.sigma is None and n < 2:
            raise ParameterError("estimating sigma from the sample needs n >= 2", [{"loc": ["n"], "message": "must be >= 2"}])

    def output_kind(self, space: PathSpace) -> ValueKind:
        return ValueKind.INTEGER

    def compute(self, batch: PathBatch) -> np.ndarray:
        v = batch.values.astype(np.float64, copy=False)
        n = v.shape[1]
        z = NormalDist().inv_cdf(0.5 + self.params.confidence / 2.0)
        sd = self.params.sigma if self.params.sigma is not None else np.std(v, axis=1, ddof=1)
        half = z * sd / math.sqrt(n)
        return (np.abs(v.mean(axis=1) - self.params.true_mean) <= half).astype(np.float64)
