"""Built-in theory rules (``builtin/theory.py``) against the truth (P2-05).

Three independent kinds of evidence for each of the 11 registered rules:

1. **Exact enumeration** (no randomness at all). For small settings every possible outcome of the
   generator is listed with its exact probability, the *real* statistic implementation is applied to
   each outcome, and the exact mean / variance / pmf of Y is compared with what the rule claims.
   Available for without-replacement sampling, a finite-discrete iid generator, and Markov chains.
2. **Monte Carlo agreement**: run the real experiment and check that the sample mean, the sample
   variance and (where the rule gives one) the distribution agree with the rule, using z-values and
   Kolmogorov-Smirnov / chi-square tests with fixed seeds.
3. **Branches**: the cases in which a rule must decline (return ``None``) or describe a law without
   a mean.

``RuleCoverageTests`` fails when a rule is registered that this file does not cover, so a new rule
cannot be added without a test.
"""
from __future__ import annotations

import itertools
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from probsim.builtin import load_builtin_plugins
from probsim.builtin import theory as theory_module
from probsim.core import ComponentRef, Experiment, PathBatch
from probsim.registries import generators, statistics, theory

try:
    from scipy import stats
except ImportError:  # pragma: no cover
    stats = None

load_builtin_plugins()

Z_MAX = 5.0       # |z| bound for Monte Carlo agreement (fixed seeds, so deterministic)
P_MIN = 1e-5      # goodness-of-fit p-values below this fail
TRIALS = 200_000

COVERED_RULES = {
    ("iid", "mean"), ("iid", "sum"), ("iid", "variance"), ("iid", "count_of"), ("iid", "ci_covers_mean"),
    ("without_replacement", "mean"), ("without_replacement", "sum"), ("without_replacement", "variance"),
    ("without_replacement", "count_of"), ("markov", "mean"), ("markov", "count_of"),
}


def gen(id_, **params):
    return generators.create(ComponentRef(id_, params))


def iid(dist_id, **p):
    return gen("iid", distribution={"id": dist_id, "params": p})


def stat(id_, **params):
    return statistics.create(ComponentRef(id_, params))


def law(g, s, n):
    found = theory.lookup(g, s, n)
    assert found is not None, f"no theory for ({g.id}, {s.id}) n={n}"
    return found


def simulate(g, s, n, trials=TRIALS, seed=1) -> np.ndarray:
    return Experiment(g, s, n, trials, seed).run(n_examples=0).y


# ------------------------------------------------------------------------------ exact enumeration
class Exact:
    """The exact law of Y: every outcome ``y_i`` with probability ``p_i``."""

    def __init__(self, g, s, paths: np.ndarray, probs: np.ndarray):
        assert abs(probs.sum() - 1) < 1e-12, probs.sum()
        self.y = np.asarray(s.compute(PathBatch(paths, g.path_space())), dtype=float)
        self.p = probs
        self.mean = float(probs @ self.y)
        self.variance = float(probs @ (self.y - self.mean) ** 2)

    def pmf(self, k: float) -> float:
        return float(self.p[self.y == k].sum())


def enumerate_finite_iid(g, values, probs, n) -> tuple[np.ndarray, np.ndarray]:
    idx = np.array(list(itertools.product(range(len(values)), repeat=n)))
    pr = np.prod(np.asarray(probs)[idx], axis=1)
    return np.asarray(values)[idx], pr


def enumerate_without_replacement(g, n) -> tuple[np.ndarray, np.ndarray]:
    pop = g.population
    idx = np.array(list(itertools.permutations(range(pop.size), n)))
    return pop[idx], np.full(len(idx), 1.0 / len(idx))


def enumerate_markov(g, n) -> tuple[np.ndarray, np.ndarray]:
    codes = np.array(list(itertools.product(range(g.n_states), repeat=n)))
    init = g.state_marginals(1)[0]
    probs = init[codes[:, 0]]
    P = np.asarray(g.params.transition_matrix, dtype=float)
    for t in range(n - 1):
        probs = probs * P[codes[:, t], codes[:, t + 1]]
    values = codes if g.state_values is None else g.state_values[codes]
    return values, probs


def assert_law_equals_exact(tc, L, ex: Exact, label: str, variance: bool = True):
    np.testing.assert_allclose(L.mean, ex.mean, rtol=1e-12, atol=1e-12, err_msg=f"{label}: mean")
    if variance:
        np.testing.assert_allclose(L.variance, ex.variance, rtol=1e-12, atol=1e-12, err_msg=f"{label}: variance")


class IidExactTests(unittest.TestCase):
    """iid with a finite-discrete distribution: all k^n outcomes can be listed."""

    VALUES, PROBS = [0, 1, 3], [0.2, 0.5, 0.3]

    def setUp(self):
        self.g = iid("finite_discrete", values=self.VALUES, probs=self.PROBS)

    def exact(self, s, n):
        paths, probs = enumerate_finite_iid(self.g, self.VALUES, self.PROBS, n)
        return Exact(self.g, s, paths.astype(np.int64), probs)

    def test_sum_and_mean_moments_are_exact(self):
        for n in (1, 2, 4, 6):
            for s in (stat("sum"), stat("mean")):
                with self.subTest(statistic=s.id, n=n):
                    assert_law_equals_exact(self, law(self.g, s, n), self.exact(s, n), f"{s.id} n={n}")

    def test_sample_variance_moments_are_exact_including_the_kurtosis_term(self):
        for ddof in (1, 0):
            for n in (2, 3, 5, 7):
                with self.subTest(ddof=ddof, n=n):
                    s = stat("variance", ddof=ddof)
                    assert_law_equals_exact(self, law(self.g, s, n), self.exact(s, n), f"variance ddof={ddof} n={n}")

    def test_n_equal_one_and_ddof_zero_is_identically_zero(self):
        s = stat("variance", ddof=0)
        L = law(self.g, s, 1)
        self.assertEqual((L.mean, L.variance), (0.0, 0.0))
        ex = self.exact(s, 1)
        self.assertEqual((ex.mean, ex.variance), (0.0, 0.0))

    def test_count_of_is_exactly_binomial(self):
        for target in ("0", "1", "3", "2"):  # "2" is not in the support: p = 0
            for n in (1, 3, 6):
                with self.subTest(target=target, n=n):
                    s = stat("count_of", target=target)
                    L, ex = law(self.g, s, n), self.exact(s, n)
                    assert_law_equals_exact(self, L, ex, f"count {target}")
                    for k in range(n + 1):
                        self.assertAlmostEqual(float(L.density(np.array([k]))[0]), ex.pmf(k), places=13)
                    self.assertEqual(L.density_kind, "pmf")

    def test_bernoulli_count_matches_enumeration(self):
        g = iid("bernoulli", p=0.3)
        paths, probs = enumerate_finite_iid(g, [0, 1], [0.7, 0.3], 7)
        s = stat("count_of", target="1")
        ex = Exact(g, s, paths.astype(np.int64), probs)
        assert_law_equals_exact(self, law(g, s, 7), ex, "bernoulli count")

    def test_a_continuous_distribution_never_hits_the_target(self):
        g, s = iid("normal"), stat("count_of", target="0")
        L = law(g, s, 10)
        self.assertEqual((L.mean, L.variance), (0.0, 0.0))
        self.assertEqual(float(L.density(np.array([0]))[0]), 1.0)
        self.assertTrue(np.all(simulate(g, s, 10, 20_000) == 0))


class WithoutReplacementExactTests(unittest.TestCase):
    """Sampling without replacement: every ordered sample is equally likely and can be listed."""

    def exact(self, g, s, n):
        paths, probs = enumerate_without_replacement(g, n)
        return Exact(g, s, paths, probs)

    def test_sum_and_mean_moments_include_the_finite_population_correction(self):
        g = gen("without_replacement", values=[1.5, 2.5, 2.5, 9, 10, 11, 3])
        for n in (1, 2, 4, 7):
            for s in (stat("sum"), stat("mean")):
                with self.subTest(statistic=s.id, n=n):
                    assert_law_equals_exact(self, law(g, s, n), self.exact(g, s, n), f"wo {s.id} n={n}")

    def test_taking_the_whole_population_is_deterministic(self):
        g = gen("without_replacement", range_size=6)
        L = law(g, stat("sum"), 6)
        self.assertEqual((L.mean, L.variance), (21.0, 0.0))

    def test_expected_sample_variance_is_exact_for_both_divisors(self):
        g = gen("without_replacement", values=[1.5, 2.5, 2.5, 9, 10, 11, 3])
        for ddof in (1, 0):
            for n in (2, 3, 5, 7):
                with self.subTest(ddof=ddof, n=n):
                    s = stat("variance", ddof=ddof)
                    L = law(g, s, n)
                    assert_law_equals_exact(self, L, self.exact(g, s, n), f"wo variance ddof={ddof} n={n}", variance=False)
                    self.assertIsNone(L.variance, "the rule only claims the mean; no variance is promised")

    def test_variance_of_a_single_draw_with_ddof_zero_is_zero(self):
        g = gen("without_replacement", values=[1.0, 4.0, 9.0])
        self.assertEqual(law(g, stat("variance", ddof=0), 1).mean, 0.0)

    def test_population_of_one_has_no_variance_rule(self):
        g = gen("without_replacement", values=[5.0])
        self.assertIsNone(theory.lookup(g, stat("variance", ddof=0), 1))
        self.assertIsNone(theory_module.wo_variance(g, stat("variance", ddof=0), 1), "must decline, not divide by N-1 = 0")

    def test_count_is_exactly_hypergeometric(self):
        for g, target in ((gen("without_replacement", urn={"r": 3, "b": 4}), "r"),
                          (gen("without_replacement", urn={"r": 1, "b": 6}), "r"),
                          (gen("without_replacement", urn={"r": 2, "g": 2, "b": 3}), "g")):
            s = stat("count_of", target=target)
            for n in range(1, g.population_size + 1):
                with self.subTest(urn=str(g.params.urn), n=n):
                    L, ex = law(g, s, n), self.exact(g, s, n)
                    assert_law_equals_exact(self, L, ex, f"hypergeometric n={n}")
                    for k in range(n + 1):
                        self.assertAlmostEqual(float(L.density(np.array([k]))[0]), ex.pmf(k), places=13)

    def test_numeric_population_count_matches_exact_with_repeated_values(self):
        g = gen("without_replacement", values=[1.5, 2.5, 2.5, 9, 10, 11, 3])
        s = stat("count_of", target="2.5")
        for n in (1, 3, 7):
            assert_law_equals_exact(self, law(g, s, n), self.exact(g, s, n), f"count 2.5 n={n}")


class MarkovExactTests(unittest.TestCase):
    P3 = [[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]]
    INIT = [0.2, 0.5, 0.3]

    def exact(self, g, s, n):
        paths, probs = enumerate_markov(g, n)
        return Exact(g, s, paths.astype(np.int64) if g.path_space().kind.value != "real" else paths, probs)

    def test_expected_mean_of_numeric_states(self):
        for sv in ([1.5, 2.5, 7.0], [-1.0, 0.0, 4.0]):
            g = gen("markov", transition_matrix=self.P3, state_values=sv, initial_distribution=self.INIT)
            for n in (1, 2, 5, 7):
                with self.subTest(state_values=sv, n=n):
                    L = law(g, stat("mean"), n)
                    assert_law_equals_exact(self, L, self.exact(g, stat("mean"), n), "markov mean", variance=False)
                    self.assertIsNone(L.variance)

    def test_expected_visits_categorical_integer_and_real_states(self):
        cases = [
            (gen("markov", transition_matrix=self.P3, states=["a", "b", "c"], initial_distribution=self.INIT), "b"),   # categorical
            (gen("markov", transition_matrix=self.P3, state_values=[1, 2, 3], initial_distribution=self.INIT), "2"),   # integer
            (gen("markov", transition_matrix=self.P3, state_values=[1.5, 2.5, 7.0], initial_distribution=self.INIT), "7"),  # real
            (gen("markov", transition_matrix=self.P3, state_values=[1, 2, 1], initial_distribution=self.INIT), "1"),   # two states share a value
        ]
        for g, target in cases:
            for n in (1, 3, 6):
                with self.subTest(space=g.path_space().kind.value, target=target, n=n):
                    s = stat("count_of", target=target)
                    assert_law_equals_exact(self, law(g, s, n), self.exact(g, s, n), "markov count", variance=False)

    def test_start_from_the_stationary_distribution(self):
        g = gen("markov", transition_matrix=self.P3, state_values=[1.5, 2.5, 7.0], start_stationary=True)
        pi = g.state_marginals(1)[0]
        np.testing.assert_allclose(pi @ np.asarray(self.P3), pi, atol=1e-12)  # it really is stationary
        for n in (2, 6):
            assert_law_equals_exact(self, law(g, stat("mean"), n), self.exact(g, stat("mean"), n), "stationary", variance=False)
            self.assertAlmostEqual(law(g, stat("mean"), n).mean, float(pi @ np.array([1.5, 2.5, 7.0])), places=12)

    def test_two_state_weather_chain(self):
        g = gen("markov", transition_matrix=[[0.8, 0.2], [0.4, 0.6]], states=["sun", "rain"], initial_distribution=[1.0, 0.0])
        s = stat("count_of", target="rain")
        for n in (1, 2, 10):
            paths, probs = enumerate_markov(g, n)
            assert_law_equals_exact(self, law(g, s, n), Exact(g, s, paths.astype(np.int64), probs), "weather", variance=False)

    def test_rule_declines_when_exact_computation_is_too_expensive_or_impossible(self):
        g = gen("markov", transition_matrix=self.P3, state_values=[1.5, 2.5, 7.0], initial_distribution=self.INIT)
        with mock.patch.object(theory_module, "MAX_MARKOV_THEORY_WORK", 10):  # n * k^2 = 9 * 5 > 10
            self.assertIsNone(theory.lookup(g, stat("mean"), 5))
            self.assertIsNone(theory.lookup(g, stat("count_of", target="2"), 5))
        self.assertIsNotNone(theory.lookup(g, stat("mean"), 5))
        cat = gen("markov", transition_matrix=self.P3, states=["a", "b", "c"], initial_distribution=self.INIT)
        self.assertIsNone(theory.lookup(cat, stat("mean"), 5), "categorical states have no numeric values")


# --------------------------------------------------------------------------- Monte Carlo agreement
def z_of_mean(y: np.ndarray, mean: float) -> float:
    return (float(y.mean()) - mean) / (float(y.std(ddof=1)) / math.sqrt(y.size))


def check_moments(tc, y: np.ndarray, L, label: str, z_max: float = Z_MAX):
    n = y.size
    if L.mean is not None:
        tc.assertLess(abs(z_of_mean(y, L.mean)), z_max, f"{label}: mean {y.mean()} vs {L.mean}")
    if L.variance is not None and L.variance > 0:
        kurt = float(stats.kurtosis(y)) if stats is not None else 0.0
        se = L.variance * math.sqrt(max(kurt, -1.9) / n + 2.0 / (n - 1))
        tc.assertLess(abs(float(y.var(ddof=1)) - L.variance), z_max * se, f"{label}: variance {y.var(ddof=1)} vs {L.variance}")
    elif L.variance == 0:
        tc.assertEqual(float(y.var()), 0.0, f"{label}: variance should be exactly 0")


def pmf_pvalue(y: np.ndarray, pmf) -> float:
    k = np.arange(int(y.min()) - 3, int(y.max()) + 4)
    exp = np.asarray(pmf(k.astype(float)), dtype=float) * y.size
    obs = np.array([(y == v).sum() for v in k], dtype=float)
    bo, be, ao, ae = [], [], 0.0, 0.0
    for o, e in zip(obs, exp):  # pool neighbouring values until the expected count is at least 5
        ao, ae = ao + o, ae + e
        if ae >= 5:
            bo.append(ao); be.append(ae); ao = ae = 0.0
    if ae > 0:
        bo[-1] += ao; be[-1] += ae
    bo, be = np.array(bo), np.array(be)
    return float(stats.chi2.sf(((bo - be) ** 2 / be).sum(), df=len(bo) - 1))


@unittest.skipIf(stats is None, "SciPy is the reference implementation")
class MonteCarloAgreementTests(unittest.TestCase):
    # ---------------------------------------------------------------- iid
    def test_iid_mean_normal_is_exactly_normal(self):
        g, s, n = iid("normal", mu=1, sigma=2), stat("mean"), 25
        L, y = law(g, s, n), simulate(g, s, n, seed=11)
        self.assertTrue(L.exact)
        check_moments(self, y, L, "iid mean normal")
        self.assertGreater(stats.kstest(y, stats.norm(L.mean, math.sqrt(L.variance)).cdf).pvalue, P_MIN)
        xs = np.linspace(-1, 3, 41)
        np.testing.assert_allclose(L.density(xs), stats.norm(1, math.sqrt(4 / 25)).pdf(xs), rtol=1e-10)

    def test_iid_mean_exponential_clt_approximation_has_exact_moments(self):
        g, s, n = iid("exponential", rate=2.0), stat("mean"), 30
        L, y = law(g, s, n), simulate(g, s, n, seed=12)
        self.assertFalse(L.exact, "the normal curve is only an approximation here")
        self.assertAlmostEqual(L.mean, 0.5)
        self.assertAlmostEqual(L.variance, 0.25 / 30)
        check_moments(self, y, L, "iid mean exponential")

    def test_iid_mean_and_sum_of_cauchy_are_cauchy(self):
        for s, n, factor in ((stat("mean"), 40, 1), (stat("sum"), 40, 40)):
            with self.subTest(s.id):
                g = iid("cauchy", loc=2.0, scale=0.5)
                L, y = law(g, s, n), simulate(g, s, n, seed=13)
                self.assertIsNone(L.mean)
                self.assertIsNone(L.variance)
                ref = stats.cauchy(2.0 * factor, 0.5 * factor)
                xs = np.linspace(-5, 5, 41) * factor
                np.testing.assert_allclose(L.density(xs), ref.pdf(xs), rtol=1e-10)
                self.assertGreater(stats.kstest(y, ref.cdf).pvalue, P_MIN)

    def test_iid_sum_of_normals_is_exactly_normal(self):
        g, s, n = iid("normal", mu=-1, sigma=3), stat("sum"), 20
        L, y = law(g, s, n), simulate(g, s, n, seed=14)
        self.assertAlmostEqual(L.mean, -20.0)
        self.assertAlmostEqual(L.variance, 180.0)
        check_moments(self, y, L, "iid sum normal")
        self.assertGreater(stats.kstest(y, stats.norm(-20, math.sqrt(180)).cdf).pvalue, P_MIN)

    def test_iid_sum_of_integer_laws(self):
        for g, mean, var in ((iid("poisson", rate=4.0), 15 * 4.0, 15 * 4.0), (iid("bernoulli", p=0.3), 15 * 0.3, 15 * 0.21)):
            with self.subTest(g.params.distribution.id):
                s, n = stat("sum"), 15
                L, y = law(g, s, n), simulate(g, s, n, seed=15)
                self.assertAlmostEqual(L.mean, mean)
                self.assertAlmostEqual(L.variance, var)
                self.assertFalse(L.exact)
                check_moments(self, y, L, "iid sum")

    def test_iid_sample_variance_moments_for_several_distributions(self):
        for dist, params, n in (("exponential", {"rate": 1.0}, 10), ("uniform", {"low": 0.0, "high": 3.0}, 8), ("normal", {"sigma": 1.5}, 6)):
            for ddof in (1, 0):
                with self.subTest(dist, ddof=ddof):
                    g, s = iid(dist, **params), stat("variance", ddof=ddof)
                    L, y = law(g, s, n), simulate(g, s, n, seed=20 + ddof)
                    check_moments(self, y, L, f"iid variance {dist} ddof={ddof}")

    def test_iid_sample_variance_of_normals_is_a_scaled_chi_square(self):
        n, sigma, ddof = 8, 1.5, 1
        g, s = iid("normal", sigma=sigma), stat("variance", ddof=ddof)
        L, y = law(g, s, n), simulate(g, s, n, seed=23)
        ref = stats.chi2(df=n - 1, scale=sigma**2 / (n - ddof))
        ys = np.linspace(0.05, 12, 60)
        np.testing.assert_allclose(L.density(ys), ref.pdf(ys), rtol=1e-10)
        self.assertGreater(stats.kstest(y, ref.cdf).pvalue, P_MIN)

    def test_iid_count_is_binomial(self):
        g, s, n = iid("poisson", rate=2.0), stat("count_of", target="3"), 10
        L, y = law(g, s, n), simulate(g, s, n, seed=24)
        p = stats.poisson(2.0).pmf(3)
        self.assertAlmostEqual(L.mean, 10 * p)
        ks = np.arange(11)
        np.testing.assert_allclose(L.density(ks), stats.binom(10, p).pmf(ks), atol=1e-13)
        check_moments(self, y, L, "iid count")
        self.assertGreater(pmf_pvalue(y, L.density), P_MIN)

    def test_ci_coverage_with_known_sigma_is_exactly_nominal(self):
        for conf in (0.95, 0.80, 0.99):
            with self.subTest(confidence=conf):
                g = iid("normal", mu=3.0, sigma=2.0)
                s = stat("ci_covers_mean", true_mean=3.0, confidence=conf, sigma=2.0)
                L, y = law(g, s, 12), simulate(g, s, 12, seed=25)
                self.assertEqual((L.mean, L.density_kind), (conf, "pmf"))
                self.assertAlmostEqual(L.variance, conf * (1 - conf))
                np.testing.assert_allclose(L.density(np.array([0, 1, 2])), [1 - conf, conf, 0.0])
                check_moments(self, y, L, "ci coverage")

    # ------------------------------------------------------- without replacement
    def test_without_replacement_mean_and_sum(self):
        g = gen("without_replacement", range_size=30)
        for s, n in ((stat("mean"), 5), (stat("sum"), 5), (stat("sum"), 29)):
            with self.subTest(s.id, n=n):
                L, y = law(g, s, n), simulate(g, s, n, seed=30)
                check_moments(self, y, L, f"wo {s.id}")

    def test_without_replacement_sum_of_a_population_with_repeats(self):
        g = gen("without_replacement", values=[1.5, 2.5, 2.5, 9, 10, 11, 3, 3, 8, 0.25])
        s, n = stat("sum"), 4
        L, y = law(g, s, n), simulate(g, s, n, seed=31)
        pop = g.population
        self.assertAlmostEqual(L.mean, n * pop.mean())
        self.assertAlmostEqual(L.variance, n * pop.var() * (pop.size - n) / (pop.size - 1))
        check_moments(self, y, L, "wo sum repeats")

    def test_without_replacement_expected_sample_variance(self):
        g = gen("without_replacement", values=[1.5, 2.5, 2.5, 9, 10, 11, 3, 3, 8, 0.25])
        for ddof in (1, 0):
            s, n = stat("variance", ddof=ddof), 5
            L, y = law(g, s, n), simulate(g, s, n, seed=32 + ddof)
            self.assertIsNone(L.variance)
            check_moments(self, y, L, f"wo variance ddof={ddof}")

    def test_without_replacement_count_is_hypergeometric(self):
        g, s, n = gen("without_replacement", urn={"r": 6, "b": 9}), stat("count_of", target="r"), 7
        L, y = law(g, s, n), simulate(g, s, n, seed=34)
        ks = np.arange(8)
        np.testing.assert_allclose(L.density(ks), stats.hypergeom(15, 6, 7).pmf(ks), atol=1e-13)
        check_moments(self, y, L, "wo count")
        self.assertGreater(pmf_pvalue(y, L.density), P_MIN)

    # ------------------------------------------------------------------- Markov
    def test_markov_expected_mean(self):
        g = gen("markov", transition_matrix=MarkovExactTests.P3, state_values=[1.5, 2.5, 7.0], initial_distribution=MarkovExactTests.INIT)
        s, n = stat("mean"), 40
        L, y = law(g, s, n), simulate(g, s, n, seed=40)
        check_moments(self, y, L, "markov mean")

    def test_markov_expected_visits(self):
        cases = [
            (gen("markov", transition_matrix=[[0.8, 0.2], [0.4, 0.6]], states=["sun", "rain"], initial_distribution=[1.0, 0.0]), "rain"),
            (gen("markov", transition_matrix=MarkovExactTests.P3, state_values=[1, 2, 3], initial_distribution=MarkovExactTests.INIT), "2"),
            (gen("markov", transition_matrix=MarkovExactTests.P3, state_values=[1.5, 2.5, 7.0], start_stationary=True), "7"),
        ]
        for i, (g, target) in enumerate(cases):
            with self.subTest(space=g.path_space().kind.value):
                s, n = stat("count_of", target=target), 40
                check_moments(self, simulate(g, s, n, seed=41 + i), law(g, s, n), "markov visits")


# ------------------------------------------------------------------------ declining and edge cases
class RuleBranchTests(unittest.TestCase):
    def test_ci_rule_declines_unless_it_is_an_exact_pivot(self):
        n = 12
        normal = iid("normal", mu=3.0, sigma=2.0)
        self.assertIsNone(theory.lookup(normal, stat("ci_covers_mean", true_mean=3.0, sigma=None), n), "estimated sigma")
        self.assertIsNone(theory.lookup(normal, stat("ci_covers_mean", true_mean=3.0, sigma=2.5), n), "wrong sigma")
        self.assertIsNone(theory.lookup(normal, stat("ci_covers_mean", true_mean=3.5, sigma=2.0), n), "wrong true mean")
        self.assertIsNone(theory.lookup(iid("uniform"), stat("ci_covers_mean", true_mean=0.5, sigma=0.29), n), "not Normal")
        self.assertIsNotNone(theory.lookup(normal, stat("ci_covers_mean", true_mean=3.0, sigma=2.0), n))
        # `lookup` swallows exceptions, so also call the rule itself: declining must be an answer, not a crash.
        for g, s in ((iid("uniform"), stat("ci_covers_mean", true_mean=0.5, sigma=0.29)), (iid("poisson"), stat("ci_covers_mean", true_mean=3.0, sigma=1.7))):
            self.assertIsNone(theory_module.iid_ci_coverage(g, s, n))

    def test_variance_of_a_degenerate_distribution_has_no_variance_claim(self):
        L = law(iid("bernoulli", p=0.0), stat("variance"), 5)  # variance 0, kurtosis undefined
        self.assertEqual(L.mean, 0.0)
        self.assertIsNone(L.variance)

    def test_laws_of_distributions_without_finite_moments_describe_instead_of_claiming(self):
        class NoMoments:  # a stand-in for a heavy-tailed plugin distribution (not Cauchy)
            kind = SimpleNamespace(value="real")

            def mean(self):
                return math.nan

            def variance(self):
                return math.inf

            def excess_kurtosis(self):
                return math.nan

        stub = SimpleNamespace(distribution=NoMoments())
        for rule, s in ((theory_module.iid_mean, stat("mean")), (theory_module.iid_sum, stat("sum"))):
            L = rule(stub, s, 10)
            self.assertIsNone(L.mean)
            self.assertIn("not finite", L.description)
        L = theory_module.iid_variance(stub, stat("variance"), 10)
        self.assertIsNone(L.mean)
        self.assertIn("Infinite variance", L.description)

    def test_clt_curve_is_not_offered_for_a_single_integer_draw(self):
        self.assertIsNone(law(iid("poisson", rate=3.0), stat("sum"), 1).density)
        self.assertIsNotNone(law(iid("poisson", rate=3.0), stat("sum"), 2).density)
        self.assertIsNotNone(law(iid("uniform"), stat("sum"), 1).density)

    def test_a_rule_that_fails_never_breaks_an_experiment(self):
        g, s = iid("normal"), stat("mean")
        with mock.patch.object(theory_module, "_iid_linear", side_effect=RuntimeError("boom")):
            with self.assertLogs("probsim.core.theory", level="ERROR") as logs:
                self.assertIsNone(theory.lookup(g, s, 5))  # swallowed and logged; the run itself is unaffected
        self.assertIn("theory rule for (iid, mean) failed", logs.output[0])
        self.assertIn("boom", "\n".join(logs.output))

    def test_pmf_laws_sum_to_one(self):
        cases = [(iid("poisson", rate=2.0), stat("count_of", target="3"), 15), (gen("without_replacement", urn={"r": 6, "b": 9}), stat("count_of", target="r"), 7)]
        for g, s, n in cases:
            L = law(g, s, n)
            self.assertAlmostEqual(float(np.sum(L.density(np.arange(0, n + 1)))), 1.0, places=12)
            self.assertEqual(float(L.density(np.array([n + 1]))[0]), 0.0)
            self.assertEqual(float(L.density(np.array([0.5]))[0]), 0.0)


class RuleCoverageTests(unittest.TestCase):
    def test_every_registered_rule_is_covered_by_this_file(self):
        registered = set(theory._rules)
        self.assertEqual(registered, COVERED_RULES,
                         "a theory rule was added or removed: add tests here (exact enumeration where possible, "
                         "Monte Carlo agreement otherwise) and update COVERED_RULES")
        self.assertEqual(len(registered), 11)


if __name__ == "__main__":
    unittest.main()
