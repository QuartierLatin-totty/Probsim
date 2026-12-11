"""Small numerical helpers (no SciPy dependency)."""
from __future__ import annotations

import math

import numpy as np

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def lgamma(x) -> np.ndarray:
    return np.vectorize(math.lgamma, otypes=[float])(np.asarray(x, dtype=float))


def log_comb(n, k) -> np.ndarray:
    """log C(n, k) for real arguments with 0 <= k <= n (caller masks the rest)."""
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    return lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0)


def normal_pdf(x, mu: float, sigma: float) -> np.ndarray:
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return np.exp(-0.5 * z * z) / (sigma * _SQRT_2PI)


def cauchy_pdf(x, loc: float, scale: float) -> np.ndarray:
    z = (np.asarray(x, dtype=float) - loc) / scale
    return 1.0 / (math.pi * scale * (1.0 + z * z))


def binomial_pmf(k, n: int, p: float) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    out = np.zeros_like(k)
    ok = (k >= 0) & (k <= n) & (k == np.round(k))
    if p <= 0.0:
        out[ok & (k == 0)] = 1.0
    elif p >= 1.0:
        out[ok & (k == n)] = 1.0
    else:
        kk = k[ok]
        out[ok] = np.exp(log_comb(n, kk) + kk * math.log(p) + (n - kk) * math.log1p(-p))
    return out
