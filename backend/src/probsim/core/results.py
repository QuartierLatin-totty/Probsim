"""Immutable result objects produced by an Experiment."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .rng_layout import BLOCK_ELEMENTS, RNG_LAYOUT
from .types import ValueKind


@dataclass(frozen=True)
class TrialResult:
    """One trial: the path X_1..X_n, the value Y = f(path), and optionally f(X_1..X_k) for all k."""

    index: int
    path: np.ndarray
    y: float
    running: np.ndarray | None = None


@dataclass(frozen=True)
class RunningMoments:
    """Count, mean and sum of squared deviations, mergeable across chunks or workers.

    Uses Chan et al.'s parallel update, which is numerically stable (unlike
    ``E[Y^2] - E[Y]^2``) and lets independent workers report partial results.
    """

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    @classmethod
    def from_array(cls, y: np.ndarray) -> "RunningMoments":
        if y.size == 0:
            return cls()
        m = float(np.mean(y))
        return cls(int(y.size), m, float(np.sum((y - m) ** 2)))

    def merge(self, other: "RunningMoments") -> "RunningMoments":
        if other.count == 0:
            return self
        if self.count == 0:
            return other
        n = self.count + other.count
        delta = other.mean - self.mean
        mean = self.mean + delta * other.count / n
        m2 = self.m2 + other.m2 + delta * delta * self.count * other.count / n
        return RunningMoments(n, mean, m2)

    def variance(self, ddof: int = 1) -> float:
        return self.m2 / (self.count - ddof) if self.count > ddof else math.nan


@dataclass(frozen=True)
class YSummary:
    """Empirical description of Y over the trials.

    ``variance`` is the *unbiased* variance of Y across trials (ddof=1). It is a
    different object from the ``variance`` Statistic, which is a function of one path.
    """

    count: int
    mean: float
    variance: float
    std: float
    mcse: float  # Monte Carlo standard error of the mean: sqrt(variance / count)
    ci95: tuple[float, float]
    minimum: float
    maximum: float
    quantiles: dict[str, float]
    #: Wilson 95% interval for P(Y=1), present only when every Y is 0 or 1.
    proportion_ci: tuple[float, float] | None = None


@dataclass(frozen=True)
class DiscreteHistogram:
    """Exact empirical pmf on the observed support (integer-valued or constant Y)."""

    support: np.ndarray
    counts: np.ndarray
    probabilities: np.ndarray
    type: str = field(default="discrete", init=False)

    @property
    def positions(self) -> np.ndarray:
        return self.support


@dataclass(frozen=True)
class ContinuousHistogram:
    """Binned empirical density. ``density`` integrates to (1 - clipped fraction)."""

    edges: np.ndarray
    counts: np.ndarray
    density: np.ndarray
    n_below: int = 0  # observations left of the first edge (heavy-tail clipping)
    n_above: int = 0
    type: str = field(default="continuous", init=False)

    @property
    def positions(self) -> np.ndarray:
        return (self.edges[:-1] + self.edges[1:]) / 2.0


Histogram = DiscreteHistogram | ContinuousHistogram


@dataclass(frozen=True)
class ConvergenceCurve:
    """Running mean of Y over the first k trials, at geometrically spaced k, with a 95% band."""

    k: np.ndarray
    mean: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


@dataclass(frozen=True)
class ExperimentResult:
    y: np.ndarray
    summary: YSummary
    histogram: Histogram
    convergence: ConvergenceCurve
    examples: tuple[TrialResult, ...]
    output_kind: ValueKind
    chunk_size: int  # trials per processing chunk; scheduling only, never affects results
    elapsed_seconds: float
    rng_layout: str = RNG_LAYOUT  # which random-number layout produced y (part of the result's identity)
    block_trials: int = 0  # trials per logical block under that layout
    block_elements: int = BLOCK_ELEMENTS
