"""Built-in theory rules: closed-form facts about specific (generator, statistic) pairs.

Each rule returns a ``TheoreticalLaw`` or ``None`` ("no closed form here -- use Monte Carlo").
Rules are the *only* place where a generator and a statistic are allowed to know about each
other, which keeps both plugin kinds independent.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.mathutil import binomial_pmf, cauchy_pdf, lgamma, log_comb, normal_pdf
from ..core.theory import TheoreticalLaw
from ..core.types import ValueKind
from ..registries import theory
from .distributions import Cauchy, Normal
from .generators.iid import IIDGenerator
from .generators.markov import MarkovGenerator
from .generators.without_replacement import WithoutReplacementGenerator

MAX_MARKOV_THEORY_WORK = 50_000_000  # n * k^2 flops we are willing to spend on an exact expectation


# =============================================================================== iid
def _iid_linear(gen: IIDGenerator, n: int, factor: float, name: str) -> TheoreticalLaw:
    """Law of ``factor * (X_1 + ... + X_n)`` for iid X: factor=1 is the sum, factor=1/n the mean."""
    d = gen.distribution
    if isinstance(d, Cauchy):
        # Stable law: the sum of n Cauchy(loc, s) is Cauchy(n*loc, n*s); the mean is Cauchy(loc, s).
        loc, scale = factor * n * d.params.loc, abs(factor) * n * d.params.scale
        return TheoreticalLaw(
            description=f"The {name} of Cauchy variables is again Cauchy: no mean exists, and averaging does not help.",
            density=lambda x: cauchy_pdf(x, loc, scale),
            notes="The law of large numbers requires a finite mean; the Cauchy law has none.",
        )
    mu, var = d.mean(), d.variance()
    if not (math.isfinite(mu) and math.isfinite(var)):
        return TheoreticalLaw(description=f"E[X] or Var[X] is not finite for this distribution, so the {name} has no simple law.")
    mean, variance = factor * n * mu, factor * factor * n * var
    if isinstance(d, Normal):
        sd = math.sqrt(variance)
        return TheoreticalLaw(
            description=f"A linear combination of independent Normals is exactly Normal: N({mean:.4g}, {variance:.4g}).",
            mean=mean, variance=variance,
            density=lambda x: normal_pdf(x, mean, sd),
        )
    sd = math.sqrt(variance)
    approx = (lambda x: normal_pdf(x, mean, sd)) if d.kind is ValueKind.REAL or n > 1 else None
    return TheoreticalLaw(
        description=f"Exact mean and variance; the dashed curve is the Central Limit Theorem normal approximation N({mean:.4g}, {variance:.4g}).",
        mean=mean, variance=variance, density=approx, exact=False,
        notes="Approximation improves as n grows; skewed or heavy-tailed laws need larger n.",
    )


@theory.rule("iid", "mean")
def iid_mean(gen, stat, n):
    return _iid_linear(gen, n, 1.0 / n, "sample mean")


@theory.rule("iid", "sum")
def iid_sum(gen, stat, n):
    return _iid_linear(gen, n, 1.0, "sum")


@theory.rule("iid", "variance")
def iid_variance(gen: IIDGenerator, stat, n: int) -> TheoreticalLaw | None:
    """Sample variance S^2_d = (1/(n-d)) sum (X_i - Xbar)^2 for d in {0, 1}.

    E[S^2_1] = sigma^2 and Var[S^2_1] = sigma^4 (kappa/n + 2/(n-1)) with kappa the excess
    kurtosis, so the *spread* of S^2 depends on the fourth moment, not just sigma^2.
    S^2_d = c * S^2_1 with c = (n-1)/(n-d).  For Normal data, (n-1) S^2_1 / sigma^2 ~ chi^2_{n-1}.
    """
    d, ddof = gen.distribution, stat.params.ddof
    sigma2 = d.variance()
    if not math.isfinite(sigma2):
        return TheoreticalLaw(description="Infinite variance: the sample variance does not settle down.")
    if n == 1:  # only possible for ddof=0: a single point has zero spread
        return TheoreticalLaw(description="With n=1 and ddof=0 the sample variance is identically 0.", mean=0.0, variance=0.0)
    c = (n - 1) / (n - ddof)
    mean = c * sigma2
    kappa = d.excess_kurtosis()
    variance = c * c * sigma2**2 * (kappa / n + 2.0 / (n - 1)) if math.isfinite(kappa) else None
    density = None
    if isinstance(d, Normal):
        nu, scale = n - 1, sigma2 / (n - ddof)  # Y = scale * chi^2_nu

        def density(y, nu=nu, scale=scale):
            y = np.asarray(y, dtype=float)
            w = np.where(y > 0, y / scale, 1.0)
            logpdf = (nu / 2 - 1) * np.log(w) - w / 2 - (nu / 2) * math.log(2) - lgamma(nu / 2)
            return np.where(y > 0, np.exp(logpdf) / scale, 0.0)

    note = "ddof=1 is unbiased for sigma^2; ddof=0 is biased low by (n-1)/n." if ddof in (0, 1) else ""
    return TheoreticalLaw(
        description="Exact mean" + (" and variance" if variance is not None else "") + (
            "; for Normal data Y is a scaled chi-square." if density else "."),
        mean=mean, variance=variance, density=density, notes=note,
    )


@theory.rule("iid", "count_of")
def iid_count(gen: IIDGenerator, stat, n: int) -> TheoreticalLaw | None:
    """Number of X_t equal to a target is Binomial(n, p) with p = P(X = target)."""
    d = gen.distribution
    target = stat.resolve_target(gen.path_space())
    p = float(d.density(np.array([target]))[0]) if d.kind is ValueKind.INTEGER else 0.0
    return TheoreticalLaw(
        description=f"Count of X_t = {target:g}: Binomial(n={n}, p={p:.4g}), because trials are independent.",
        mean=n * p, variance=n * p * (1 - p),
        density=lambda x: binomial_pmf(x, n, p), density_kind="pmf",
    )


# ================================================================ without replacement
def _wo_linear(gen: WithoutReplacementGenerator, n: int, factor: float, name: str) -> TheoreticalLaw:
    """Law moments of ``factor * (X_1 + ... + X_n)`` for simple random sampling without replacement.

    Var[sum] = n * sigma2 * (N - n)/(N - 1), sigma2 = population variance with divisor N:
    the extra factor (N-n)/(N-1) is the finite population correction (fpc).
    """
    pop = gen.population.astype(float)
    big_n, mu, sigma2 = pop.size, float(pop.mean()), float(pop.var())
    fpc = (big_n - n) / (big_n - 1) if big_n > 1 else 0.0
    return TheoreticalLaw(
        description=f"Exact {name} moments with the finite population correction (N-n)/(N-1) = {fpc:.4g}.",
        mean=factor * n * mu, variance=factor * factor * n * sigma2 * fpc,
        notes="Sampling without replacement varies LESS than iid sampling; at n = N the result is deterministic.",
    )


@theory.rule("without_replacement", "mean")
def wo_mean(gen, stat, n):
    return _wo_linear(gen, n, 1.0 / n, "sample mean")


@theory.rule("without_replacement", "sum")
def wo_sum(gen, stat, n):
    return _wo_linear(gen, n, 1.0, "sum")


@theory.rule("without_replacement", "variance")
def wo_variance(gen: WithoutReplacementGenerator, stat, n: int) -> TheoreticalLaw | None:
    """E[S^2_1] = N/(N-1) * sigma2_pop  (the population variance with divisor N-1)."""
    pop = gen.population.astype(float)
    big_n = pop.size
    if big_n < 2:
        return None
    ddof = stat.params.ddof
    s2_pop = float(pop.var()) * big_n / (big_n - 1)
    c = (n - 1) / (n - ddof) if n > 1 else 0.0
    return TheoreticalLaw(
        description="Exact expectation: the unbiased sample variance is unbiased for the population variance S^2 (divisor N-1).",
        mean=c * s2_pop,
        notes="No simple closed form for the full distribution: use the Monte Carlo histogram.",
    )


@theory.rule("without_replacement", "count_of")
def wo_count(gen: WithoutReplacementGenerator, stat, n: int) -> TheoreticalLaw | None:
    """Hypergeometric(N, K, n): K population items equal the target."""
    target = stat.resolve_target(gen.path_space())
    big_n = gen.population_size
    k_succ = int(np.count_nonzero(gen.population == target))
    p = k_succ / big_n
    fpc = (big_n - n) / (big_n - 1) if big_n > 1 else 0.0
    lo, hi = max(0, n - (big_n - k_succ)), min(n, k_succ)

    def pmf(x):
        x = np.asarray(x, dtype=float)
        ok = (x >= lo) & (x <= hi) & (x == np.round(x))
        xx = np.where(ok, x, lo)
        logp = log_comb(k_succ, xx) + log_comb(big_n - k_succ, n - xx) - log_comb(big_n, n)
        return np.where(ok, np.exp(logp), 0.0)

    return TheoreticalLaw(
        description=f"Hypergeometric(N={big_n}, K={k_succ}, n={n}): the count of the target among the draws.",
        mean=n * p, variance=n * p * (1 - p) * fpc, density=pmf, density_kind="pmf",
    )


# ==================================================================== Markov chain
def _markov_ok(gen: MarkovGenerator, n: int) -> bool:
    return n * gen.n_states**2 <= MAX_MARKOV_THEORY_WORK


@theory.rule("markov", "mean")
def markov_mean(gen: MarkovGenerator, stat, n: int) -> TheoreticalLaw | None:
    """E[mean] = (1/n) sum_t (pi_1 P^(t-1)) . v -- exact, from matrix powers (no simulation)."""
    if gen.state_values is None or not _markov_ok(gen, n):
        return None
    m = gen.state_marginals(n)
    return TheoreticalLaw(
        description="Exact expectation from the chain's marginal laws pi_1 P^(t-1).",
        mean=float((m @ gen.state_values.astype(float)).mean()),
        notes="Variance involves all lagged covariances and depends on how fast the chain mixes; estimate it by Monte Carlo.",
    )


@theory.rule("markov", "count_of")
def markov_count(gen: MarkovGenerator, stat, n: int) -> TheoreticalLaw | None:
    """E[#visits to target] = sum_t P(X_t = target)."""
    if not _markov_ok(gen, n):
        return None
    space = gen.path_space()
    target = stat.resolve_target(space)
    m = gen.state_marginals(n)
    if space.kind is ValueKind.CATEGORICAL:
        expected = float(m[:, target].sum())
    else:
        expected = float(m[:, gen.state_values == target].sum())
    return TheoreticalLaw(
        description="Exact expected number of visits: the sum of P(X_t = target) over t.",
        mean=expected,
        notes="The full distribution of visit counts has no simple closed form.",
    )


# ===================================================================== CI coverage
@theory.rule("iid", "ci_covers_mean")
def iid_ci_coverage(gen: IIDGenerator, stat, n: int) -> TheoreticalLaw | None:
    """Known sigma + Normal data: the interval is a pivot, so coverage equals the nominal level exactly.

    With estimated sigma the exact coverage is P(|t_{n-1}| <= z), which needs a t-distribution
    CDF; we deliberately return None so the student discovers the shortfall by simulation.
    """
    d, p = gen.distribution, stat.params
    if not (isinstance(d, Normal) and p.sigma is not None):
        return None
    if abs(p.sigma - d.params.sigma) > 1e-12 or abs(p.true_mean - d.params.mu) > 1e-12:
        return None
    c = p.confidence
    return TheoreticalLaw(
        description=f"Known sigma and Normal data: the interval is an exact pivot, so coverage is exactly {c:g}.",
        mean=c, variance=c * (1 - c),
        density=lambda x: np.where(np.asarray(x) == 1, c, np.where(np.asarray(x) == 0, 1 - c, 0.0)),
        density_kind="pmf",
    )
