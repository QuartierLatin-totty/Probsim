"""Built-in distributions against reference implementations (P2-04).

For every distribution and several parameter sets this checks, against SciPy or an exact formula:

* ``mean`` / ``variance`` / ``excess_kurtosis``   (exact, relative tolerance 1e-12)
* ``density`` (pdf / pmf), including points outside the support and at its edges
* that the density really is the density: integrals match the CDF, pmf sums to 1
* ``sample``: dtype, shape, support, goodness of fit (Kolmogorov-Smirnov for continuous laws,
  chi-square for integer laws) and the sample mean / variance

Sampler tests use fixed seeds, so they are deterministic; the p-value threshold only has to be
small enough that a different NumPy stream is very unlikely to trip it. ``HarnessPowerTests``
proves the goodness-of-fit checks would catch a wrong sampler.

SciPy is the oracle (``pip install -e ".[dev]"`` installs it).
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from probsim.builtin import load_builtin_plugins
from probsim.core import ComponentRef
from probsim.registries import distributions

try:
    from scipy import integrate, stats
except ImportError:  # pragma: no cover
    stats = None

load_builtin_plugins()

P_MIN = 1e-5  # goodness-of-fit p-values below this fail the test
N_GOF = 60_000
N_MOMENTS = 200_000


def make(id_, **params):
    return distributions.create(ComponentRef(id_, params))


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(20241212 + seed)


# (label, distribution id, params, reference frozen scipy distribution, support check)
if stats is not None:
    CONTINUOUS = [
        ("normal default", "normal", {}, stats.norm(0, 1)),
        ("normal(-3.5, 0.2)", "normal", {"mu": -3.5, "sigma": 0.2}, stats.norm(-3.5, 0.2)),
        ("normal(25, 10)", "normal", {"mu": 25, "sigma": 10}, stats.norm(25, 10)),
        ("exponential default", "exponential", {}, stats.expon(scale=1.0)),
        ("exponential rate 0.25", "exponential", {"rate": 0.25}, stats.expon(scale=4.0)),
        ("exponential rate 40", "exponential", {"rate": 40.0}, stats.expon(scale=1 / 40)),
        ("uniform default", "uniform", {}, stats.uniform(0, 1)),
        ("uniform(-3, 5)", "uniform", {"low": -3, "high": 5}, stats.uniform(-3, 8)),
        ("uniform(1000, 1000.5)", "uniform", {"low": 1000, "high": 1000.5}, stats.uniform(1000, 0.5)),
        ("cauchy default", "cauchy", {}, stats.cauchy(0, 1)),
        ("cauchy(3, 0.1)", "cauchy", {"loc": 3, "scale": 0.1}, stats.cauchy(3, 0.1)),
    ]
    DISCRETE = [
        ("poisson 0.3", "poisson", {"rate": 0.3}, stats.poisson(0.3)),
        ("poisson default (3)", "poisson", {}, stats.poisson(3)),
        ("poisson 9.9 (below NumPy's algorithm switch)", "poisson", {"rate": 9.9}, stats.poisson(9.9)),
        ("poisson 10.1 (above)", "poisson", {"rate": 10.1}, stats.poisson(10.1)),
        ("poisson 250", "poisson", {"rate": 250.0}, stats.poisson(250)),
        ("poisson 1e5", "poisson", {"rate": 1e5}, stats.poisson(1e5)),
        ("poisson 1e6 (the allowed maximum)", "poisson", {"rate": 1e6}, stats.poisson(1e6)),
        ("bernoulli default", "bernoulli", {}, stats.bernoulli(0.5)),
        ("bernoulli 0.1", "bernoulli", {"p": 0.1}, stats.bernoulli(0.1)),
        ("bernoulli 0.97", "bernoulli", {"p": 0.97}, stats.bernoulli(0.97)),
        ("finite default die", "finite_discrete", {}, stats.rv_discrete(values=([1, 2, 3, 4, 5, 6], [1 / 6] * 6))),
        ("finite loaded", "finite_discrete", {"values": [-2, 0, 7], "probs": [0.2, 0.5, 0.3]},
         stats.rv_discrete(values=([-2, 0, 7], [0.2, 0.5, 0.3]))),
        ("finite unsorted with a zero-probability value", "finite_discrete", {"values": [5, 1, 3, 9], "probs": [0.4, 0.35, 0.25, 0.0]},
         stats.rv_discrete(values=([5, 1, 3, 9], [0.4, 0.35, 0.25, 0.0]))),
    ]
else:  # pragma: no cover
    CONTINUOUS, DISCRETE = [], []

NO_FINITE_MOMENTS = {"cauchy"}


# --------------------------------------------------------------------------- goodness-of-fit helpers
def ks_pvalue(x: np.ndarray, cdf) -> float:
    return float(stats.kstest(x, cdf).pvalue)


def chi2_pvalue(x: np.ndarray, ref, n_bins: int = 20) -> float:
    """Chi-square test for integer-valued ``x`` against the scipy frozen law ``ref``."""
    lo, hi = ref.support()
    if np.isfinite(hi):  # finite support: one category per value that can occur
        cats = np.unique(ref.xk) if getattr(ref, "xk", None) is not None else np.arange(int(lo), int(hi) + 1)
        probs = np.asarray(ref.pmf(cats), dtype=float)
        keep = probs > 0
        assert np.all(np.isin(x, cats[keep])), "sampled a value outside the support"
        counts = np.array([(x == c).sum() for c in cats[keep]], dtype=float)
        probs = probs[keep]
    else:  # countable support (Poisson): bins of equal probability cut at quantiles
        cuts = np.unique(ref.ppf(np.linspace(0, 1, n_bins + 1)[1:-1])).astype(np.int64)
        edges = np.concatenate([[-np.inf], cuts.astype(float), [np.inf]])
        probs = np.diff(ref.cdf(edges))
        counts = np.bincount(np.searchsorted(cuts, x, side="left"), minlength=probs.size).astype(float)
    expected = probs * x.size
    assert expected.min() >= 5, f"expected counts too small for chi-square: {expected.min()}"
    stat = float(((counts - expected) ** 2 / expected).sum())
    return float(stats.chi2.sf(stat, df=probs.size - 1))


def gof_pvalue(dist, ref, seed: int, n: int = N_GOF) -> float:
    x = dist.sample(rng(seed), (n,))
    if dist.kind.value == "integer":
        return chi2_pvalue(x, ref)
    return ks_pvalue(x, ref.cdf)


@unittest.skipIf(stats is None, "SciPy is the reference implementation")
class ExactMomentsTests(unittest.TestCase):
    def test_mean_variance_excess_kurtosis_match_scipy(self):
        for label, id_, params, ref in CONTINUOUS + DISCRETE:
            if id_ in NO_FINITE_MOMENTS:
                continue
            with self.subTest(label):
                d = make(id_, **params)
                m, v, k = (float(a) for a in ref.stats(moments="mvk"))
                np.testing.assert_allclose(d.mean(), m, rtol=1e-12, atol=0)
                np.testing.assert_allclose(d.variance(), v, rtol=1e-12)
                np.testing.assert_allclose(d.excess_kurtosis(), k, rtol=1e-12)

    def test_cauchy_has_no_mean_and_infinite_variance(self):
        for params in ({}, {"loc": 3, "scale": 0.1}):
            d = make("cauchy", **params)
            self.assertTrue(math.isnan(d.mean()))
            self.assertEqual(d.variance(), math.inf)
            self.assertTrue(math.isnan(d.excess_kurtosis()))

    def test_degenerate_laws_have_zero_variance_and_undefined_kurtosis(self):
        for d, mean in ((make("bernoulli", p=0.0), 0.0), (make("bernoulli", p=1.0), 1.0),
                        (make("finite_discrete", values=[4], probs=[1.0]), 4.0)):
            with self.subTest(str(d.params)):
                self.assertEqual(d.mean(), mean)
                self.assertEqual(d.variance(), 0.0)
                self.assertTrue(math.isnan(d.excess_kurtosis()))

    def test_closed_forms(self):
        """Independent of SciPy: the textbook formulas written out."""
        self.assertEqual(make("normal", mu=2, sigma=3).variance(), 9)
        self.assertEqual(make("exponential", rate=4).mean(), 0.25)
        self.assertEqual(make("exponential", rate=4).excess_kurtosis(), 6.0)
        self.assertEqual(make("uniform", low=-1, high=3).mean(), 1.0)
        self.assertAlmostEqual(make("uniform", low=-1, high=3).variance(), 16 / 12)
        self.assertEqual(make("uniform").excess_kurtosis(), -1.2)
        self.assertEqual(make("poisson", rate=8).variance(), 8)
        self.assertEqual(make("poisson", rate=8).excess_kurtosis(), 1 / 8)
        p = 0.3
        self.assertAlmostEqual(make("bernoulli", p=p).excess_kurtosis(), (1 - 6 * p * (1 - p)) / (p * (1 - p)))
        die = make("finite_discrete")
        self.assertAlmostEqual(die.mean(), 3.5)
        self.assertAlmostEqual(die.variance(), 35 / 12)


@unittest.skipIf(stats is None, "SciPy is the reference implementation")
class DensityTests(unittest.TestCase):
    @staticmethod
    def grid(ref, id_):
        if id_ in ("poisson", "bernoulli", "finite_discrete"):
            lo, hi = (int(ref.ppf(1e-9)), int(ref.ppf(1 - 1e-9))) if id_ == "poisson" else (0, 10)
            core = np.arange(max(lo - 3, -4), hi + 4, dtype=float)
            return np.concatenate([[-3.0, -1.0, 0.5, 1.5, 2.5, 1e9, 1e12], core, core + 0.5])
        lo, hi = ref.ppf(1e-9), ref.ppf(1 - 1e-9)
        w = hi - lo
        edges = [lo - w, lo - 1e-3 * w, lo, hi, hi + 1e-3 * w, hi + w]
        edges += [e for e in ref.support() if np.isfinite(e)]  # the exact edges of the support (both are included)
        return np.concatenate([edges, np.linspace(lo, hi, 400)])

    def test_density_matches_scipy_including_outside_the_support(self):
        for label, id_, params, ref in CONTINUOUS + DISCRETE:
            with self.subTest(label):
                d = make(id_, **params)
                x = self.grid(ref, id_)
                got = d.density(x)
                want = ref.pdf(x) if d.kind.value == "real" else ref.pmf(x)
                rtol = 1e-7 if (id_ == "poisson" and params.get("rate", 3.0) >= 1e5) else 1e-12  # lgamma cancellation: error ~ rate*eps
                np.testing.assert_allclose(got, want, rtol=rtol, atol=0, err_msg=label)
                self.assertTrue(np.all(got[want == 0] == 0), "density must be exactly 0 outside the support")
                self.assertEqual(got.shape, x.shape)

    def test_density_at_the_exact_edges_and_their_floating_point_neighbours(self):
        """The edges belong to the support; the next representable number outside it has density exactly 0.

        The neighbours are checked against the mathematical expectation, not SciPy: SciPy standardises
        ``(x - loc) / scale``, which rounds a point one ulp outside the support back onto the edge.
        """
        for label, id_, params, ref in CONTINUOUS:
            slo, shi = ref.support()
            d = make(id_, **params)
            for edge, outward, inward in ((slo, -np.inf, np.inf), (shi, np.inf, -np.inf)):
                if not np.isfinite(edge):
                    continue
                with self.subTest(label, edge=edge):
                    at, out, inside = (np.asarray(d.density(np.array([v]))[0]) for v in
                                       (edge, np.nextafter(edge, outward), np.nextafter(edge, inward)))
                    np.testing.assert_allclose(at, ref.pdf(edge), rtol=1e-12)  # the edge itself is included
                    self.assertEqual(float(out), 0.0, "one ulp outside the support")
                    np.testing.assert_allclose(inside, ref.pdf(edge), rtol=1e-12)  # one ulp inside

    def test_continuous_density_integrates_to_the_cdf(self):
        """The density is the derivative of the CDF: integrals over intervals match CDF differences."""
        for label, id_, params, ref in CONTINUOUS:
            with self.subTest(label):
                d = make(id_, **params)
                f = lambda t: float(d.density(np.array([t]))[0])
                for a, b in ((0.01, 0.99), (0.2, 0.6), (0.5, 0.75)):
                    lo, hi = float(ref.ppf(a)), float(ref.ppf(b))
                    area, _ = integrate.quad(f, lo, hi, epsabs=1e-12, epsrel=1e-10, limit=200)
                    self.assertAlmostEqual(area, b - a, places=8, msg=f"{label} [{a},{b}]")

    def test_pmf_sums_to_one_and_matches_the_cdf(self):
        for label, id_, params, ref in DISCRETE:
            with self.subTest(label):
                d = make(id_, **params)
                if id_ == "poisson":
                    r = params.get("rate", 3.0)
                    support = np.arange(max(0, int(r - 12 * math.sqrt(r) - 40)), int(r + 12 * math.sqrt(r) + 40), dtype=float)
                else:
                    support = np.arange(-5, 12, dtype=float)
                pmf = d.density(support)
                self.assertAlmostEqual(float(pmf.sum()), 1.0, places=8)
                k = support[len(support) // 2]
                below = float(ref.cdf(support[0] - 1))  # mass left of the (possibly truncated) window
                self.assertAlmostEqual(float(pmf[support <= k].sum()) + below, float(ref.cdf(k)), places=8)

    def test_density_of_non_integers_and_negative_values_is_zero_for_integer_laws(self):
        for id_, params in (("poisson", {"rate": 4.0}), ("bernoulli", {"p": 0.3}), ("finite_discrete", {})):
            d = make(id_, **params)
            np.testing.assert_array_equal(d.density(np.array([-2.0, -0.5, 0.5, 1.5, 2.25, 10.5, 1e9])), 0.0)

    def test_density_accepts_lists_and_scalars_shapes(self):
        for label, id_, params, ref in CONTINUOUS[:1] + DISCRETE[:1]:
            d = make(id_, **params)
            self.assertEqual(d.density([0, 1, 2]).shape, (3,))
            self.assertEqual(np.asarray(d.density(np.zeros((2, 3)))).shape, (2, 3))


@unittest.skipIf(stats is None, "SciPy is the reference implementation")
class SamplerTests(unittest.TestCase):
    def test_dtype_shape_and_support(self):
        for label, id_, params, ref in CONTINUOUS + DISCRETE:
            with self.subTest(label):
                d = make(id_, **params)
                x = d.sample(rng(1), (3, 4, 5))
                self.assertEqual(x.shape, (3, 4, 5))
                self.assertEqual(x.dtype, np.float64 if d.kind.value == "real" else np.int64)
                big = d.sample(rng(2), (20_000,))
                lo, hi = ref.support()
                self.assertTrue(np.all(big >= lo) and np.all(big <= hi), f"sample outside support [{lo}, {hi}]")
                if id_ == "uniform":  # NumPy documents [low, high), but rounding may produce `high` itself
                    self.assertTrue(np.all(big <= params.get("high", 1.0)))
                if id_ == "finite_discrete":
                    allowed = np.array(params.get("values", [1, 2, 3, 4, 5, 6]))
                    probs = np.array(params.get("probs", [1 / 6] * 6))
                    self.assertTrue(np.all(np.isin(big, allowed)))
                    self.assertFalse(np.any(np.isin(big, allowed[probs == 0])), "a zero-probability value was sampled")

    def test_goodness_of_fit(self):
        for i, (label, id_, params, ref) in enumerate(CONTINUOUS + DISCRETE):
            with self.subTest(label):
                p = gof_pvalue(make(id_, **params), ref, seed=10 + i)
                self.assertGreater(p, P_MIN, f"{label}: goodness-of-fit p-value {p:.2e}")

    def test_sample_mean_and_variance_agree_with_the_exact_moments(self):
        for i, (label, id_, params, ref) in enumerate(CONTINUOUS + DISCRETE):
            if id_ in NO_FINITE_MOMENTS:
                continue
            d = make(id_, **params)
            if d.variance() == 0:
                continue
            with self.subTest(label):
                x = d.sample(rng(100 + i), (N_MOMENTS,)).astype(float)
                sd = math.sqrt(d.variance())
                self.assertLess(abs(x.mean() - d.mean()), 5 * sd / math.sqrt(N_MOMENTS), "sample mean")
                # exact: Var(s^2) = sigma^4 * (excess_kurtosis / n + 2 / (n - 1))
                se_var = d.variance() * math.sqrt(d.excess_kurtosis() / N_MOMENTS + 2 / (N_MOMENTS - 1))
                self.assertLess(abs(x.var(ddof=1) - d.variance()), 5 * se_var, "sample variance")

    def test_same_stream_same_values_different_stream_different_values(self):
        for label, id_, params, ref in CONTINUOUS[:2] + DISCRETE[:2]:
            d = make(id_, **params)
            a, b, c = d.sample(rng(5), (500,)), d.sample(rng(5), (500,)), d.sample(rng(6), (500,))
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(a, c))

    def test_the_average_of_cauchy_variables_is_cauchy_again(self):
        """Stable law: the mean of 50 standard Cauchy draws has exactly the same law as one draw."""
        d = make("cauchy")
        means = d.sample(rng(77), (20_000, 50)).mean(axis=1)
        self.assertGreater(ks_pvalue(means, stats.cauchy(0, 1).cdf), P_MIN)

    def test_degenerate_samplers_are_deterministic(self):
        np.testing.assert_array_equal(make("bernoulli", p=0.0).sample(rng(1), (1000,)), 0)
        np.testing.assert_array_equal(make("bernoulli", p=1.0).sample(rng(1), (1000,)), 1)
        np.testing.assert_array_equal(make("finite_discrete", values=[4], probs=[1.0]).sample(rng(1), (1000,)), 4)

    def test_finite_discrete_with_probabilities_that_sum_to_one_only_up_to_rounding(self):
        """The inverse-CDF guard: probs summing to 0.9999999999 must still never index past the last value."""
        d = make("finite_discrete", values=[1, 2, 3], probs=[0.1, 0.2, 0.7 - 5e-12])
        x = d.sample(rng(3), (200_000,))
        self.assertTrue(np.isin(x, [1, 2, 3]).all())


@unittest.skipIf(stats is None, "SciPy is the reference implementation")
class HarnessPowerTests(unittest.TestCase):
    """Negative controls: the goodness-of-fit checks above must reject samplers that are slightly wrong."""

    def test_ks_rejects_a_5_percent_wrong_rate(self):
        ref = stats.expon(scale=1.0)
        wrong = make("exponential", rate=1.05)
        self.assertLess(gof_pvalue(wrong, ref, seed=1), 1e-8)
        self.assertGreater(gof_pvalue(make("exponential", rate=1.0), ref, seed=1), P_MIN)

    def test_ks_rejects_a_wrong_scale_and_a_wrong_interval(self):
        self.assertLess(gof_pvalue(make("normal", sigma=1.05), stats.norm(0, 1), seed=2), 1e-8)
        self.assertLess(gof_pvalue(make("uniform", low=0.0, high=1.05), stats.uniform(0, 1), seed=3), 1e-8)

    def test_chi_square_rejects_a_5_percent_wrong_poisson_rate(self):
        self.assertLess(gof_pvalue(make("poisson", rate=3.15), stats.poisson(3), seed=4), 1e-8)
        self.assertLess(gof_pvalue(make("poisson", rate=262.5), stats.poisson(250), seed=5), 1e-8)

    def test_chi_square_rejects_a_wrong_bernoulli_and_a_loaded_die(self):
        self.assertLess(gof_pvalue(make("bernoulli", p=0.52), stats.bernoulli(0.5), seed=6), 1e-4)
        loaded = make("finite_discrete", values=[1, 2, 3, 4, 5, 6], probs=[0.19, 0.15, 0.17, 0.16, 0.17, 0.16])
        self.assertLess(gof_pvalue(loaded, stats.rv_discrete(values=([1, 2, 3, 4, 5, 6], [1 / 6] * 6)), seed=7), 1e-4)


if __name__ == "__main__":
    unittest.main()
