"""Turn the raw sample Y_1..Y_T into the things a student should look at."""
from __future__ import annotations

import math

import numpy as np

from .results import (
    ContinuousHistogram,
    ConvergenceCurve,
    DiscreteHistogram,
    Histogram,
    RunningMoments,
    YSummary,
)
from .types import ValueKind

Z95 = 1.959963984540054
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def wilson_interval(successes: int, trials: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Unlike the textbook p +/- z*sqrt(p(1-p)/n), it stays inside [0, 1] and behaves sensibly
    when p is near 0 or 1 (e.g. estimating a rare-event probability by Monte Carlo).
    """
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    # At the boundaries the interval touches 0 (or 1) exactly; cancellation in centre -/+ half
    # would otherwise leave ~1e-18 of floating-point noise.
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == trials else min(1.0, centre + half)
    return lo, hi


def summarize(y: np.ndarray, moments: RunningMoments | None = None) -> YSummary:
    """Describe ``y``. Moments default to a direct two-pass computation over ``y`` itself, which is
    independent of how the trials were chunked (merging per-chunk moments is not: rounding differs)."""
    if moments is None:
        moments = RunningMoments.from_array(y)
    var = moments.variance(ddof=1)
    std = math.sqrt(var) if math.isfinite(var) else math.nan
    mcse = math.sqrt(var / moments.count) if math.isfinite(var) else math.nan
    ci = (moments.mean - Z95 * mcse, moments.mean + Z95 * mcse)
    qs = np.quantile(y, QUANTILES)
    binary = bool(np.all((y == 0.0) | (y == 1.0)))
    return YSummary(
        count=moments.count,
        mean=moments.mean,
        variance=var,
        std=std,
        mcse=mcse,
        ci95=ci,
        minimum=float(y.min()),
        maximum=float(y.max()),
        quantiles={str(q): float(v) for q, v in zip(QUANTILES, qs)},
        proportion_ci=wilson_interval(int(np.count_nonzero(y)), y.size) if binary else None,
    )


# ------------------------------------------------------------------------ histogram
def build_histogram(
    y: np.ndarray,
    kind: ValueKind,
    *,
    max_discrete_support: int = 250,
    max_bins: int = 100,
) -> Histogram:
    """Histogram that respects the nature of Y.

    * integer-valued Y  -> exact pmf bars (binning integers produces aliasing artefacts);
    * constant Y        -> a single point mass (guards against 1e-16 floating-point "spread");
    * real Y            -> density histogram; heavy-tailed samples are clipped to the
                           central 99% window and the clipped counts are reported.
    """
    total = y.size
    lo, hi = float(y.min()), float(y.max())

    if hi - lo <= 1e-12 * max(1.0, abs(lo), abs(hi)):
        v = float(np.median(y))
        return DiscreteHistogram(np.array([v]), np.array([total]), np.array([1.0]))

    if kind is ValueKind.INTEGER:
        support, counts = np.unique(y, return_counts=True)
        if support.size <= max_discrete_support:
            return DiscreteHistogram(support, counts, counts / total)
        width = math.ceil((hi - lo + 1) / max_bins)  # integer-aligned bins
        n_bins = math.ceil((hi - lo + 1) / width)
        edges = lo - 0.5 + width * np.arange(n_bins + 1)
    else:
        edges = _real_edges(y, max_bins)

    counts, edges = np.histogram(y, bins=edges)
    density = counts / (total * np.diff(edges))
    return ContinuousHistogram(
        edges=edges,
        counts=counts,
        density=density,
        n_below=int(np.count_nonzero(y < edges[0])),
        n_above=int(np.count_nonzero(y > edges[-1])),
    )


def _real_edges(y: np.ndarray, max_bins: int) -> np.ndarray:
    lo, hi = float(y.min()), float(y.max())
    q1, q3 = np.quantile(y, [0.25, 0.75])
    iqr = float(q3 - q1)
    data = y
    if iqr > 0 and (hi - lo) > 50 * iqr:  # heavy tails: a few outliers would flatten the plot
        lo, hi = (float(v) for v in np.quantile(y, [0.005, 0.995]))
        data = y[(y >= lo) & (y <= hi)]
    n_bins = len(np.histogram_bin_edges(data, bins="auto", range=(lo, hi))) - 1
    n_bins = int(np.clip(n_bins, 10, max_bins))
    return np.linspace(lo, hi, n_bins + 1)


# ---------------------------------------------------------------------- convergence
def running_mean_curve(y: np.ndarray, max_points: int = 300) -> ConvergenceCurve:
    """Running mean of Y_1..Y_k with a 95% band, evaluated at ~max_points geometric k.

    The band is mean_k +/- 1.96 * s_k / sqrt(k); it shrinks like 1/sqrt(k), which is the
    Monte Carlo error rate the student should see.
    """
    total = y.size
    ks = np.unique(np.round(np.geomspace(1, total, num=min(max_points, total))).astype(np.int64))
    shift = float(np.mean(y))  # variance is shift-invariant; centring avoids cancellation
    c = y - shift
    s1 = np.cumsum(c)[ks - 1]
    s2 = np.cumsum(c * c)[ks - 1]
    k = ks.astype(np.float64)
    mean = shift + s1 / k
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.maximum((s2 - s1 * s1 / k) / (k - 1.0), 0.0)
        var = np.where(k > 1, var, np.nan)
    half = Z95 * np.sqrt(var / k)
    return ConvergenceCurve(k=ks, mean=mean, lo=mean - half, hi=mean + half)


def downsample_indices(n: int, max_points: int) -> np.ndarray:
    """Indices 0..n-1 thinned to at most ~max_points, always keeping the last one."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(np.int64))
