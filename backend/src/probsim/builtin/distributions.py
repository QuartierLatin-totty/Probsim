"""Built-in univariate distributions for the iid generator.

Each class is a self-contained plugin: sampler + exact mean / variance / excess kurtosis
+ pdf/pmf. Adding the Gamma law means adding one class here (or in a third-party
package); the iid generator, statistics and UI do not change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.distribution import Distribution
from ..core.mathutil import cauchy_pdf, lgamma, normal_pdf
from ..core.params import Params, param
from ..core.plugin import Preset
from ..core.types import ValueKind
from ..registries import distributions


@distributions.register
class Normal(Distribution):
    id = "normal"
    display_name = "Normal"
    description = "Bell curve N(mu, sigma^2). Parametrised by the standard deviation sigma."
    kind = ValueKind.REAL

    @dataclass(frozen=True)
    class Params(Params):
        mu: float = param(0.0, description="Mean")
        sigma: float = param(1.0, gt=0, description="Standard deviation")

    def sample(self, rng, size):
        return rng.normal(self.params.mu, self.params.sigma, size)

    def mean(self):
        return self.params.mu

    def variance(self):
        return self.params.sigma**2

    def excess_kurtosis(self):
        return 0.0

    def density(self, x):
        return normal_pdf(x, self.params.mu, self.params.sigma)


@distributions.register
class Exponential(Distribution):
    id = "exponential"
    display_name = "Exponential"
    description = "Waiting time with constant hazard. Parametrised by the RATE lambda (mean = 1/lambda)."
    kind = ValueKind.REAL

    @dataclass(frozen=True)
    class Params(Params):
        rate: float = param(1.0, gt=0, description="Rate lambda; the mean is 1/lambda")

    def sample(self, rng, size):
        return rng.exponential(1.0 / self.params.rate, size)

    def mean(self):
        return 1.0 / self.params.rate

    def variance(self):
        return 1.0 / self.params.rate**2

    def excess_kurtosis(self):
        return 6.0

    def density(self, x):
        x = np.asarray(x, dtype=float)
        r = self.params.rate
        return np.where(x >= 0, r * np.exp(-r * np.clip(x, 0, None)), 0.0)


@distributions.register
class Uniform(Distribution):
    id = "uniform"
    display_name = "Uniform"
    description = "Equally likely anywhere in [low, high]."
    kind = ValueKind.REAL

    @dataclass(frozen=True)
    class Params(Params):
        low: float = param(0.0)
        high: float = param(1.0)

        def check(self):
            if not self.high > self.low:
                raise ValueError("high must be greater than low")

    def sample(self, rng, size):
        return rng.uniform(self.params.low, self.params.high, size)

    def mean(self):
        return (self.params.low + self.params.high) / 2

    def variance(self):
        return (self.params.high - self.params.low) ** 2 / 12

    def excess_kurtosis(self):
        return -1.2

    def density(self, x):
        x = np.asarray(x, dtype=float)
        lo, hi = self.params.low, self.params.high
        return np.where((x >= lo) & (x <= hi), 1.0 / (hi - lo), 0.0)


@distributions.register
class Poisson(Distribution):
    id = "poisson"
    display_name = "Poisson"
    description = "Count of rare events with average rate lambda; mean = variance = lambda."
    kind = ValueKind.INTEGER

    @dataclass(frozen=True)
    class Params(Params):
        rate: float = param(3.0, gt=0, le=1e6, description="Rate lambda (mean and variance)")

    def sample(self, rng, size):
        return rng.poisson(self.params.rate, size).astype(np.int64)

    def mean(self):
        return self.params.rate

    def variance(self):
        return self.params.rate

    def excess_kurtosis(self):
        return 1.0 / self.params.rate

    def density(self, x):
        x = np.asarray(x, dtype=float)
        ok = (x >= 0) & (x == np.round(x))
        k = np.where(ok, x, 0.0)
        logp = k * math.log(self.params.rate) - self.params.rate - lgamma(k + 1.0)
        return np.where(ok, np.exp(logp), 0.0)


@distributions.register
class Bernoulli(Distribution):
    id = "bernoulli"
    display_name = "Bernoulli (coin flip)"
    description = "1 with probability p, otherwise 0."
    kind = ValueKind.INTEGER

    @dataclass(frozen=True)
    class Params(Params):
        p: float = param(0.5, ge=0, le=1, description="P(X = 1)")

    def sample(self, rng, size):
        return (rng.random(size) < self.params.p).astype(np.int64)

    def mean(self):
        return self.params.p

    def variance(self):
        p = self.params.p
        return p * (1 - p)

    def excess_kurtosis(self):
        p = self.params.p
        q = p * (1 - p)
        return (1 - 6 * q) / q if q > 0 else math.nan

    def density(self, x):
        x = np.asarray(x, dtype=float)
        p = self.params.p
        return np.where(x == 1, p, np.where(x == 0, 1 - p, 0.0))


@distributions.register
class FiniteDiscrete(Distribution):
    id = "finite_discrete"
    display_name = "Custom integer pmf (dice, ...)"
    description = "P(X = values[i]) = probs[i] on a finite set of integers, e.g. a loaded die."
    kind = ValueKind.INTEGER

    @dataclass(frozen=True)
    class Params(Params):
        values: list[int] = param(default_factory=lambda: [1, 2, 3, 4, 5, 6], min_items=1, max_items=1000)
        probs: list[float] = param(default_factory=lambda: [1 / 6] * 6, min_items=1, max_items=1000)

        def check(self):
            if len(self.values) != len(self.probs):
                raise ValueError("values and probs must have the same length")
            if len(set(self.values)) != len(self.values):
                raise ValueError("values must be distinct")
            if any(p < 0 for p in self.probs):
                raise ValueError("probs must be non-negative")
            if abs(sum(self.probs) - 1.0) > 1e-9:
                raise ValueError(f"probs must sum to 1 (got {sum(self.probs):.12g})")

    def __init__(self, params):
        super().__init__(params)
        self._values = np.asarray(params.values, dtype=np.int64)
        self._probs = np.asarray(params.probs, dtype=float)
        self._cum = np.cumsum(self._probs)
        self._cum[-1] = 1.0  # guard against rounding so the inverse CDF never overruns

    def sample(self, rng, size):
        idx = np.searchsorted(self._cum, rng.random(size), side="right")
        return self._values[idx]

    def mean(self):
        return float(self._values @ self._probs)

    def variance(self):
        return float(((self._values - self.mean()) ** 2) @ self._probs)

    def excess_kurtosis(self):
        var = self.variance()
        if var == 0:
            return math.nan
        return float(((self._values - self.mean()) ** 4) @ self._probs / var**2 - 3.0)

    def density(self, x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        for v, p in zip(self._values, self._probs):
            out[x == v] += p
        return out


@distributions.register
class Cauchy(Distribution):
    id = "cauchy"
    display_name = "Cauchy (no mean!)"
    description = (
        "Heavy-tailed law with no mean and infinite variance. The law of large numbers FAILS: "
        "the average of n Cauchy variables has exactly the same distribution as one."
    )
    kind = ValueKind.REAL

    @dataclass(frozen=True)
    class Params(Params):
        loc: float = param(0.0, description="Location (median)")
        scale: float = param(1.0, gt=0, description="Scale")

    def sample(self, rng, size):
        return self.params.loc + self.params.scale * rng.standard_cauchy(size)

    def mean(self):
        return math.nan

    def variance(self):
        return math.inf

    def excess_kurtosis(self):
        return math.nan

    def density(self, x):
        return cauchy_pdf(x, self.params.loc, self.params.scale)
