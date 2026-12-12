"""Run with:  PYTHONPATH=src python -m unittest discover -s tests -v   (or: pytest)

Statistical tests use fixed seeds and generous (>= 5 sigma) tolerances, so they are
deterministic in practice and would still fail on a real mathematical error.
"""
from __future__ import annotations

import json
import math
import unittest

import numpy as np

from probsim.builtin import load_builtin_plugins
from probsim.core import (
    ComponentRef, Experiment, ParameterError, PathBatch, PathSpace, Registry,
    RunningMoments, Statistic, ValueKind, build_histogram, running_mean_curve,
)
from probsim.core.errors import IncompatibleError, UnknownPluginError
from probsim.core.params import Params, param
from probsim.registries import distributions, generators, statistics, theory
from probsim.service import ExperimentRequest, ExperimentService, Limits
from probsim.web import create_app
from dataclasses import dataclass

try:
    from scipy import stats as sps
except ImportError:  # SciPy is only an oracle for the tests
    sps = None

load_builtin_plugins()


def gen(id_, **params):
    return generators.create(ComponentRef(id_, params))


def iid(dist_id, **p):
    return gen("iid", distribution={"id": dist_id, "params": p})


def stat(id_, **params):
    return statistics.create(ComponentRef(id_, params))


def run(g, s, n, trials, seed=1, **kw):
    e = Experiment(g, s, n, trials, seed)
    return e, e.run(**kw)


def assert_within(tc, estimate, truth, se, k=5.0, msg=""):
    tc.assertLess(abs(estimate - truth), k * se, f"{msg}: {estimate} vs {truth} (se {se})")


# ============================================================ parameters / registry
class ParamsTests(unittest.TestCase):
    def test_coercion_and_errors(self):
        cls = generators.get("markov").Params
        with self.assertRaises(ParameterError) as cm:
            cls.parse({"transition_matrix": [[0.5, 0.4], [0.5, 0.5]]})
        self.assertIn("do not sum to 1", cm.exception.message)
        with self.assertRaises(ParameterError) as cm:
            distributions.get("normal").Params.parse({"sigma": "x", "bogus": 1})
        locs = {tuple(d["loc"]) for d in cm.exception.details}
        self.assertEqual(locs, {("sigma",), ("bogus",)})
        self.assertEqual(distributions.get("normal").Params.parse({"sigma": 2}).sigma, 2.0)
        with self.assertRaises(ParameterError):  # bool is not a number
            distributions.get("normal").Params.parse({"mu": True})

    def test_schema_is_json_and_has_defaults(self):
        for reg in (generators, statistics, distributions):
            for entry in reg.catalog():
                json.dumps(entry, allow_nan=False)
        schema = distributions.get("normal").describe()["params_schema"]
        self.assertEqual(schema["properties"]["sigma"]["default"], 1.0)
        self.assertEqual(schema["properties"]["sigma"]["exclusiveMinimum"], 0)
        iid_schema = generators.get("iid").describe()["params_schema"]
        self.assertEqual(iid_schema["properties"]["distribution"]["x-plugin-kind"], "distribution")

    def test_registry_rejects_duplicates_and_unknown(self):
        with self.assertRaises(UnknownPluginError):
            generators.get("nope")
        reg = Registry("statistic")
        cls = statistics.get("mean")
        reg.register(cls)
        reg.register(cls)  # idempotent for the same class
        other = type("Other", (cls,), {})
        with self.assertRaises(ValueError):
            reg.register(other)

    def test_presets_are_valid(self):
        for g in generators:
            for p in g.presets:
                g.Params.parse(p.params)
                generators.create(ComponentRef(g.id, dict(p.params)))


# ======================================================================= generators
class IIDTests(unittest.TestCase):
    def test_normal_moments(self):
        b = iid("normal", mu=2.0, sigma=3.0).sample(50, 4000, np.random.default_rng(0))
        x = b.values.ravel()
        assert_within(self, x.mean(), 2.0, 3.0 / math.sqrt(x.size), msg="mean")
        assert_within(self, x.var(), 9.0, 9.0 * math.sqrt(2 / x.size), msg="var")

    def test_kinds_and_dtypes(self):
        for dist, kind, dtype in [("normal", ValueKind.REAL, "f"), ("poisson", ValueKind.INTEGER, "i"),
                                  ("bernoulli", ValueKind.INTEGER, "i"), ("finite_discrete", ValueKind.INTEGER, "i")]:
            g = iid(dist)
            b = g.sample(5, 10, np.random.default_rng(0))
            self.assertEqual(g.path_space().kind, kind)
            self.assertEqual(b.values.dtype.kind, dtype)

    def test_bad_nested_params_have_full_location(self):
        with self.assertRaises(ParameterError) as cm:
            iid("normal", sigma=-1)
        self.assertEqual(cm.exception.details[0]["loc"], ["distribution", "params", "sigma"])

    def test_finite_discrete_pmf_matches_sampling(self):
        g = iid("finite_discrete", values=[1, 2, 3], probs=[0.2, 0.5, 0.3])
        x = g.sample(1, 200_000, np.random.default_rng(3)).values.ravel()
        for v, p in [(1, .2), (2, .5), (3, .3)]:
            assert_within(self, (x == v).mean(), p, math.sqrt(p * (1 - p) / x.size), msg=f"P(X={v})")

    def test_density_and_moments_against_scipy(self):
        if sps is None:
            self.skipTest("scipy not installed")
        xs = np.linspace(-2, 6, 9)
        d = iid("exponential", rate=2.0).distribution
        np.testing.assert_allclose(d.density(xs), sps.expon(scale=0.5).pdf(xs), atol=1e-12)
        d = iid("normal", mu=1, sigma=2).distribution
        np.testing.assert_allclose(d.density(xs), sps.norm(1, 2).pdf(xs), atol=1e-12)
        d = iid("cauchy", loc=1, scale=2).distribution
        np.testing.assert_allclose(d.density(xs), sps.cauchy(1, 2).pdf(xs), atol=1e-12)
        ks = np.arange(-1, 12)
        d = iid("poisson", rate=3.5).distribution
        np.testing.assert_allclose(d.density(ks), sps.poisson(3.5).pmf(ks), atol=1e-12)
        self.assertAlmostEqual(d.excess_kurtosis(), sps.poisson(3.5).stats("k"))
        d = iid("exponential", rate=2.0).distribution
        self.assertAlmostEqual(d.excess_kurtosis(), sps.expon(scale=.5).stats("k"))
        d = iid("uniform", low=1, high=4).distribution
        self.assertAlmostEqual(d.excess_kurtosis(), sps.uniform(1, 3).stats("k"))
        d = iid("bernoulli", p=0.3).distribution
        self.assertAlmostEqual(d.excess_kurtosis(), sps.bernoulli(0.3).stats("k"))
        d = iid("finite_discrete", values=[1, 2, 7], probs=[.2, .5, .3]).distribution
        v = np.array([1, 2, 7]); p = np.array([.2, .5, .3]); m = v @ p
        self.assertAlmostEqual(d.excess_kurtosis(), ((v - m) ** 4) @ p / (((v - m) ** 2) @ p) ** 2 - 3)


class WithoutReplacementTests(unittest.TestCase):
    def test_no_repeats_and_uniform_positions(self):
        n_pop, trials = 10, 30_000
        b = gen("without_replacement", range_size=n_pop).sample(n_pop, trials, np.random.default_rng(5))
        self.assertTrue(np.all(np.sort(b.values, axis=1) == np.arange(1, n_pop + 1)))  # a permutation
        for pos in (0, 4, 9):  # every value is equally likely at every position
            counts = np.bincount(b.values[:, pos], minlength=n_pop + 1)[1:]
            chi2 = ((counts - trials / n_pop) ** 2 / (trials / n_pop)).sum()
            self.assertLess(chi2, 40.0)  # chi^2_9: 40 is ~ 1e-5 tail

    def test_length_check(self):
        with self.assertRaises(ParameterError):
            Experiment(gen("without_replacement", range_size=5), stat("mean"), 6, 10, 0)

    def test_exactly_one_population_spec(self):
        for bad in ({}, {"range_size": 5, "values": [1.0]}):
            with self.assertRaises(ParameterError):
                gen("without_replacement", **bad)

    def test_urn_is_categorical_with_hypergeometric_counts(self):
        g = gen("without_replacement", urn={"red": 6, "blue": 4})
        self.assertEqual(g.path_space().kind, ValueKind.CATEGORICAL)
        s = stat("count_of", target="red")
        _, res = run(g, s, 5, 100_000, seed=2)
        law = theory.lookup(g, s, 5)
        assert_within(self, res.summary.mean, law.mean, res.summary.mcse, msg="hypergeometric mean")
        assert_within(self, res.summary.variance, law.variance, law.variance * math.sqrt(3 / res.summary.count) * 3, k=3, msg="hypergeometric var")
        if sps is not None:
            ks = np.arange(0, 6)
            np.testing.assert_allclose(law.density(ks), sps.hypergeom(10, 6, 5).pmf(ks), atol=1e-12)
        emp = res.histogram.probabilities
        np.testing.assert_allclose(emp, law.density(res.histogram.support), atol=0.01)

    def test_finite_population_correction(self):
        g = gen("without_replacement", range_size=20)
        s = stat("mean")
        _, res = run(g, s, 8, 200_000, seed=4)
        law = theory.lookup(g, s, 8)
        fpc = (20 - 8) / (20 - 1)
        self.assertAlmostEqual(law.variance, np.arange(1, 21).var() / 8 * fpc)
        assert_within(self, res.summary.mean, law.mean, res.summary.mcse, msg="mean")
        self.assertLess(abs(res.summary.variance / law.variance - 1), 0.03)

    def test_full_sample_is_deterministic(self):
        _, res = run(gen("without_replacement", range_size=10), stat("mean"), 10, 1000)
        self.assertEqual(res.histogram.type, "discrete")  # constant Y collapses to a point mass
        self.assertAlmostEqual(res.summary.mean, 5.5)
        self.assertLess(res.summary.variance, 1e-20)


class MarkovTests(unittest.TestCase):
    P = [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]]

    def test_transition_frequencies(self):
        g = gen("markov", transition_matrix=self.P, state_values=[0, 1, 2], initial_distribution=[.2, .3, .5])
        x = g.sample(20, 40_000, np.random.default_rng(1)).values
        pairs = np.stack([x[:, :-1].ravel(), x[:, 1:].ravel()])
        for i in range(3):
            row = pairs[1][pairs[0] == i]
            for j in range(3):
                p = self.P[i][j]
                assert_within(self, (row == j).mean(), p, math.sqrt(p * (1 - p) / row.size), msg=f"P[{i}][{j}]")
        first = np.bincount(x[:, 0], minlength=3) / x.shape[0]
        np.testing.assert_allclose(first, [.2, .3, .5], atol=0.01)

    def test_stationary_start_keeps_marginal_at_pi(self):
        g = gen("markov", transition_matrix=self.P, state_values=[0, 1, 2], start_stationary=True)
        pi = g.initial
        np.testing.assert_allclose(pi @ np.asarray(self.P), pi, atol=1e-12)
        x = g.sample(15, 60_000, np.random.default_rng(2)).values
        last = np.bincount(x[:, -1], minlength=3) / x.shape[0]
        np.testing.assert_allclose(last, pi, atol=0.01)

    def test_reducible_chain_has_no_unique_stationary(self):
        with self.assertRaises(ParameterError):
            gen("markov", transition_matrix=[[1, 0], [0, 1]], start_stationary=True)

    def test_zero_probability_transitions_never_happen(self):
        g = gen("markov", transition_matrix=[[0, 1, 0], [.5, 0, .5], [0, 1, 0]], state_values=[0, 1, 2])
        x = g.sample(30, 5000, np.random.default_rng(0)).values
        self.assertTrue(np.all(np.abs(np.diff(x, axis=1)) == 1))  # walk on a line: only +-1 steps

    def test_exact_expectations_match_monte_carlo(self):
        g = gen("markov", transition_matrix=self.P, state_values=[0, 1, 2], initial_distribution=[1, 0, 0])
        s = stat("mean")
        _, res = run(g, s, 12, 100_000, seed=3)
        law = theory.lookup(g, s, 12)
        assert_within(self, res.summary.mean, law.mean, res.summary.mcse, msg="E[mean]")
        # independent check of the theory rule via explicit matrix powers
        Pm, d, total = np.asarray(self.P), np.array([1., 0, 0]), 0.0
        for _ in range(12):
            total += d @ np.array([0, 1, 2]); d = d @ Pm
        self.assertAlmostEqual(law.mean, total / 12)

    def test_categorical_count(self):
        g = gen("markov", transition_matrix=[[.8, .2], [.4, .6]], states=["sunny", "rainy"])
        s = stat("count_of", target="rainy")
        _, res = run(g, s, 40, 60_000, seed=9)
        law = theory.lookup(g, s, 40)
        assert_within(self, res.summary.mean, law.mean, res.summary.mcse, msg="E[count]")
        with self.assertRaises(ParameterError):
            Experiment(g, stat("count_of", target="snowy"), 5, 10, 0)


# ====================================================================== statistics
class StatisticTests(unittest.TestCase):
    def batch(self, arr, kind=ValueKind.REAL):
        return PathBatch(np.asarray(arr), PathSpace(kind))

    def test_mean_variance_match_numpy(self):
        rng = np.random.default_rng(0)
        b = self.batch(rng.normal(5, 2, (50, 40)))
        np.testing.assert_allclose(stat("mean").compute(b), b.values.mean(1))
        for ddof in (0, 1):
            np.testing.assert_allclose(stat("variance", ddof=ddof).compute(b), b.values.var(1, ddof=ddof))
        np.testing.assert_allclose(stat("std").compute(b), b.values.std(1, ddof=1))

    def test_variance_is_numerically_stable(self):
        v = 1e9 + np.random.default_rng(0).normal(0, 1, (5, 1000))  # huge mean, unit spread
        got = stat("variance").compute(self.batch(v))
        self.assertTrue(np.all(np.abs(got - 1) < 0.2))
        run_last = stat("variance").running(self.batch(v))[:, -1]
        np.testing.assert_allclose(run_last, got, rtol=1e-6)

    def test_running_last_equals_compute(self):
        b = self.batch(np.random.default_rng(1).normal(size=(6, 25)))
        for sid in ("sum", "mean", "variance", "std", "maximum", "last_value"):
            s = stat(sid)
            np.testing.assert_allclose(s.running(b)[:, -1], s.compute(b), rtol=1e-9, err_msg=sid)
        self.assertTrue(np.all(np.isnan(stat("variance").running(b)[:, 0])))  # undefined for k=1

    def test_integer_sum_is_exact(self):
        b = self.batch(np.full((2, 3), 2**40, dtype=np.int64), ValueKind.INTEGER)
        self.assertEqual(stat("sum").compute(b)[0], 3 * 2**40)

    def test_compatibility_and_length_checks(self):
        g = gen("markov", transition_matrix=[[.5, .5], [.5, .5]])
        with self.assertRaises(IncompatibleError):
            Experiment(g, stat("mean"), 5, 10, 0)
        with self.assertRaises(ParameterError):
            Experiment(iid("normal"), stat("variance", ddof=1), 1, 10, 0)
        Experiment(iid("normal"), stat("variance", ddof=0), 1, 10, 0)  # allowed

    def test_inputs_are_read_only(self):
        b = self.batch(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            b.values[0, 0] = 1.0


# ================================================= additional statistics & Wilson
class MoreStatisticsTests(unittest.TestCase):
    def test_order_statistics_match_numpy(self):
        v = np.random.default_rng(0).normal(size=(40, 31))
        b = PathBatch(v, PathSpace(ValueKind.REAL))
        np.testing.assert_allclose(stat("minimum").compute(b), v.min(1))
        np.testing.assert_allclose(stat("range").compute(b), v.max(1) - v.min(1))
        np.testing.assert_allclose(stat("median").compute(b), np.median(v, axis=1))
        np.testing.assert_allclose(stat("first_value").compute(b), v[:, 0])
        for sid in ("minimum", "range", "first_value"):
            s = stat(sid)
            np.testing.assert_allclose(s.running(b)[:, -1], s.compute(b), err_msg=sid)
        self.assertTrue(np.all(stat("range").running(b)[:, 0] == 0))

    def test_integer_kinds_are_preserved(self):
        g = iid("poisson", rate=4.0)
        for sid in ("minimum", "range", "first_value"):
            self.assertEqual(stat(sid).output_kind(g.path_space()), ValueKind.INTEGER)
        self.assertEqual(stat("median").output_kind(g.path_space()), ValueKind.REAL)

    def test_median_beats_mean_for_cauchy(self):
        # Cauchy has no mean, but the sample median is well behaved and concentrates near 0.
        _, res = run(iid("cauchy"), stat("median"), 51, 40_000, seed=3)
        self.assertLess(res.summary.std, 0.5)
        self.assertLess(abs(res.summary.mean), 5 * res.summary.mcse)


class CICoverageTests(unittest.TestCase):
    def test_known_sigma_is_exact(self):
        g = iid("normal", mu=2.0, sigma=3.0)
        s = stat("ci_covers_mean", true_mean=2.0, sigma=3.0, confidence=0.95)
        _, res = run(g, s, 10, 100_000, seed=2)
        law = theory.lookup(g, s, 10)
        self.assertEqual(law.mean, 0.95)
        assert_within(self, res.summary.mean, 0.95, res.summary.mcse, msg="coverage")
        lo, hi = res.summary.proportion_ci
        self.assertTrue(lo < 0.95 < hi)

    def test_estimated_sigma_undercovers_for_small_n(self):
        n = 5
        g = iid("normal")
        s = stat("ci_covers_mean", true_mean=0.0, confidence=0.95)
        _, res = run(g, s, n, 200_000, seed=4)
        self.assertIsNone(theory.lookup(g, s, n))  # deliberately no closed form here
        self.assertLess(res.summary.proportion_ci[1], 0.93)  # clearly below nominal
        if sps is not None:  # exact coverage is P(|t_{n-1}| <= z)
            from statistics import NormalDist
            z = NormalDist().inv_cdf(0.975)
            exact = 2 * sps.t.cdf(z, n - 1) - 1
            assert_within(self, res.summary.mean, exact, res.summary.mcse, msg="coverage vs t distribution")

    def test_needs_two_points_when_sigma_unknown(self):
        with self.assertRaises(ParameterError):
            Experiment(iid("normal"), stat("ci_covers_mean"), 1, 10, 0)
        Experiment(iid("normal"), stat("ci_covers_mean", sigma=1.0), 1, 10, 0)  # fine with known sigma

    def test_bad_confidence_rejected(self):
        for bad in (0.0, 1.0, 1.5):
            with self.assertRaises(ParameterError):
                stat("ci_covers_mean", confidence=bad)


class WilsonTests(unittest.TestCase):
    def test_matches_scipy(self):
        if sps is None:
            self.skipTest("scipy not installed")
        from probsim.core import wilson_interval
        for k, n in [(0, 50), (1, 50), (25, 50), (49, 50), (50, 50), (3, 1000)]:
            ref = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
            lo, hi = wilson_interval(k, n)
            self.assertAlmostEqual(lo, ref.low, places=6)
            self.assertAlmostEqual(hi, ref.high, places=6)

    def test_stays_inside_unit_interval_for_rare_events(self):
        from probsim.core import wilson_interval
        lo, hi = wilson_interval(0, 200)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)  # "0 successes" is still compatible with a small positive p
        lo, hi = wilson_interval(200, 200)
        self.assertEqual(hi, 1.0)

    def test_only_reported_for_binary_y(self):
        _, res = run(iid("bernoulli", p=0.3), stat("first_value"), 3, 20_000, seed=1)
        self.assertIsNotNone(res.summary.proportion_ci)
        lo, hi = res.summary.proportion_ci
        self.assertTrue(lo < 0.3 < hi)
        _, res = run(iid("normal"), stat("mean"), 3, 1000)
        self.assertIsNone(res.summary.proportion_ci)
        _, res = run(iid("poisson"), stat("first_value"), 3, 1000)  # integer but not binary
        self.assertIsNone(res.summary.proportion_ci)

    def test_api_exposes_wilson95(self):
        c = create_app().test_client()
        body = {"generator": {"id": "iid", "params": {"distribution": {"id": "bernoulli", "params": {"p": 0.5}}}},
                "statistic": {"id": "first_value"}, "n": 4, "trials": 2000, "seed": 1}
        d = c.post("/api/v1/experiments", json=body).json
        self.assertEqual(len(d["summary"]["wilson95"]), 2)
        body["statistic"] = {"id": "mean"}
        self.assertIsNone(c.post("/api/v1/experiments", json=body).json["summary"]["wilson95"])


# ================================================= theory vs simulation (the payoff)
class TheoryVsSimulationTests(unittest.TestCase):
    def test_normal_mean_is_exactly_normal(self):
        g, s = iid("normal", mu=1, sigma=2), stat("mean")
        _, res = run(g, s, 25, 100_000, seed=11)
        law = theory.lookup(g, s, 25)
        assert_within(self, res.summary.mean, 1.0, res.summary.mcse, msg="mean")
        self.assertLess(abs(res.summary.variance / (4 / 25) - 1), 0.03)
        emp = res.histogram.density
        np.testing.assert_allclose(emp, law.density(res.histogram.positions), rtol=0.08, atol=0.02)

    def test_sample_variance_bias_and_kurtosis_formula(self):
        # Exponential(1): sigma^2 = 1, excess kurtosis 6.  Var[S^2] = (6/n + 2/(n-1)) for ddof=1.
        n = 10
        g = iid("exponential", rate=1.0)
        for ddof in (1, 0):
            s = stat("variance", ddof=ddof)
            _, res = run(g, s, n, 300_000, seed=21)
            law = theory.lookup(g, s, n)
            assert_within(self, res.summary.mean, law.mean, res.summary.mcse, msg=f"E[S^2] ddof={ddof}")
            self.assertLess(abs(res.summary.variance / law.variance - 1), 0.06, f"Var[S^2] ddof={ddof}")
        self.assertAlmostEqual(theory.lookup(g, stat("variance", ddof=1), n).variance, 6 / n + 2 / (n - 1))
        self.assertAlmostEqual(theory.lookup(g, stat("variance", ddof=0), n).mean, (n - 1) / n)

    def test_normal_sample_variance_is_scaled_chi_square(self):
        if sps is None:
            self.skipTest("scipy not installed")
        n, sigma = 8, 1.5
        g, s = iid("normal", sigma=sigma), stat("variance")
        law = theory.lookup(g, s, n)
        ys = np.linspace(0.1, 12, 20)
        np.testing.assert_allclose(law.density(ys), sps.chi2(n - 1, scale=sigma**2 / (n - 1)).pdf(ys), rtol=1e-10)
        self.assertAlmostEqual(law.variance, 2 * sigma**4 / (n - 1))

    def test_std_is_biased_low(self):
        _, res = run(iid("normal"), stat("std"), 5, 200_000, seed=5)
        self.assertLess(res.summary.mean, 1.0 - 5 * res.summary.mcse)  # E[S] < sigma (Jensen)

    def test_binomial_count(self):
        g, s = iid("bernoulli", p=0.3), stat("count_of", target="1")
        _, res = run(g, s, 12, 100_000, seed=8)
        law = theory.lookup(g, s, 12)
        np.testing.assert_allclose(res.histogram.probabilities, law.density(res.histogram.support), atol=0.006)
        if sps is not None:
            ks = np.arange(13)
            np.testing.assert_allclose(law.density(ks), sps.binom(12, .3).pmf(ks), atol=1e-12)

    def test_cauchy_mean_is_cauchy_and_never_converges(self):
        g, s = iid("cauchy"), stat("mean")
        law = theory.lookup(g, s, 50)
        self.assertIsNone(law.mean)
        _, res = run(g, s, 50, 100_000, seed=6)
        # Median of |Y| for standard Cauchy is 1, regardless of n: averaging did not help.
        self.assertAlmostEqual(float(np.median(np.abs(res.y))), 1.0, delta=0.03)
        self.assertEqual(res.histogram.type, "continuous")
        self.assertGreater(res.histogram.n_below + res.histogram.n_above, 0)  # tails were clipped and reported

    def test_no_rule_means_no_theory(self):
        self.assertIsNone(theory.lookup(iid("normal"), stat("maximum"), 10))


# ========================================================== engine determinism etc.
class ExperimentTests(unittest.TestCase):
    def test_same_spec_same_result_and_trial_reproduction(self):
        g, s = iid("normal"), stat("mean")
        # n=1000 -> logical blocks of 2,000 trials; chunk_elements=1 puts every block in its own chunk
        e = Experiment(g, s, 1000, 5000, 42, chunk_elements=1)
        self.assertEqual(len(list(e._chunks())), 3)
        r1, r2 = e.run(n_examples=3), e.run(n_examples=3)
        np.testing.assert_array_equal(r1.y, r2.y)
        for idx in (0, 1999, 2000, 4999):  # around logical block boundaries
            t = e.trial(idx)
            self.assertEqual(t.y, r1.y[idx])  # exact: trace regenerates the very same trial
            self.assertAlmostEqual(float(t.path.mean()), t.y, places=12)
        self.assertEqual([t.index for t in r1.examples], [0, 1, 2])
        with self.assertRaises(ParameterError):
            e.trial(5000)

    def test_chunking_does_not_change_results(self):
        # Bit-level guarantees are tested in test_reproducibility.py; this keeps the statistical sanity check.
        g, s = iid("normal"), stat("mean")
        y = Experiment(g, s, 10, 60_000, 1, chunk_elements=10 * 1000).run().y
        np.testing.assert_array_equal(y, Experiment(g, s, 10, 60_000, 1).run().y)
        assert_within(self, y.mean(), 0.0, math.sqrt(0.1 / y.size))

    def test_different_seeds_differ(self):
        g, s = iid("normal"), stat("mean")
        self.assertNotEqual(Experiment(g, s, 5, 10, 1).run().y[0], Experiment(g, s, 5, 10, 2).run().y[0])

    def test_running_moments_merge_matches_numpy(self):
        rng = np.random.default_rng(0)
        y = rng.normal(1e6, 3, 10_001)
        m = RunningMoments()
        for part in np.array_split(y, 7):
            m = m.merge(RunningMoments.from_array(part))
        self.assertAlmostEqual(m.mean, y.mean(), places=6)
        self.assertAlmostEqual(m.variance(), y.var(ddof=1), places=6)

    def test_misbehaving_statistic_is_caught(self):
        from probsim.core.errors import ComputationError

        @dataclass(frozen=True)
        class P(Params):
            pass

        class Bad(Statistic):
            id, display_name, description = "bad", "Bad", "returns nan"

            def compute(self, batch):
                return np.full(batch.n_trials, np.nan)

        with self.assertRaises(ComputationError):
            Experiment(iid("normal"), Bad(P()), 3, 4, 0).run()


class AnalysisTests(unittest.TestCase):
    def test_histogram_kinds(self):
        d = build_histogram(np.array([1., 2, 2, 3, 3, 3]), ValueKind.INTEGER)
        self.assertEqual(d.type, "discrete")
        np.testing.assert_allclose(d.probabilities, [1 / 6, 2 / 6, 3 / 6])
        y = np.random.default_rng(0).normal(size=50_000)
        h = build_histogram(y, ValueKind.REAL)
        self.assertAlmostEqual(float((h.density * np.diff(h.edges)).sum()), 1.0, places=9)
        self.assertLessEqual(len(h.counts), 100)
        wide = build_histogram(np.random.default_rng(0).integers(0, 5000, 20_000).astype(float), ValueKind.INTEGER)
        self.assertEqual(wide.type, "continuous")
        self.assertTrue(np.allclose(np.diff(wide.edges), np.diff(wide.edges)[0]))  # integer-aligned, equal width

    def test_constant_y_is_a_point_mass(self):
        h = build_histogram(np.full(100, 3.0) + 1e-16 * np.arange(100), ValueKind.REAL)
        self.assertEqual(h.type, "discrete")
        self.assertEqual(len(h.support), 1)

    def test_convergence_curve(self):
        y = np.random.default_rng(0).normal(3, 1, 100_000)
        c = running_mean_curve(y)
        self.assertEqual(c.k[0], 1)
        self.assertEqual(c.k[-1], y.size)
        self.assertAlmostEqual(c.mean[-1], y.mean(), places=10)
        self.assertTrue(np.isnan(c.lo[0]))  # variance undefined at k = 1
        widths = (c.hi - c.lo)[c.k > 100]
        self.assertTrue(np.all(np.diff(widths) < 1e-9 + 0.05 * widths[:-1]))  # band shrinks ~ 1/sqrt(k)
        self.assertAlmostEqual((c.hi - c.lo)[-1] / 2, 1.96 * y.std(ddof=1) / math.sqrt(y.size), places=6)


# ================================================================== service & API
class ServiceAndApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"PROBSIM_LIMITS": Limits(max_trials=100_000, max_work=5_000_000)})
        cls.c = cls.app.test_client()

    def body(self, **over):
        b = {"generator": {"id": "iid", "params": {"distribution": {"id": "normal", "params": {}}}},
             "statistic": {"id": "mean", "params": {}}, "n": 10, "trials": 2000, "seed": 3}
        b.update(over)
        return b

    def test_catalog(self):
        d = self.c.get("/api/v1/catalog").json
        self.assertLessEqual({"iid", "without_replacement", "markov"}, {g["id"] for g in d["generators"]})
        self.assertIn("normal", {x["id"] for x in d["distributions"]})
        self.assertTrue(all("params_schema" in s for s in d["statistics"]))

    def test_run_is_strict_json_and_reproducible(self):
        r = self.c.post("/api/v1/experiments", json=self.body())
        self.assertEqual(r.status_code, 200)
        text = r.get_data(as_text=True)
        json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))  # no NaN/Infinity tokens
        d = r.json
        self.assertEqual(d["spec"]["seed"], 3)
        self.assertEqual(d["histogram"]["type"], "continuous")
        self.assertIsNone(d["convergence"]["lo"][0])
        self.assertEqual(len(d["examples"]), 5)
        self.assertIsNotNone(d["theory"]["at"])
        d2 = self.c.post("/api/v1/experiments", json=self.body()).json
        self.assertEqual(d["summary"], d2["summary"])

    def test_server_picks_and_reports_seed(self):
        d = self.c.post("/api/v1/experiments", json=self.body(seed=None)).json
        again = self.c.post("/api/v1/experiments", json=self.body(seed=d["spec"]["seed"])).json
        self.assertEqual(d["summary"]["mean"], again["summary"]["mean"])

    def test_trace_matches_run(self):
        d = self.c.post("/api/v1/experiments", json=self.body(examples=3)).json
        t = self.c.post("/api/v1/experiments/trace", json={**self.body(), "index": 2}).json["trial"]
        self.assertEqual(t["y"], d["examples"][2]["y"])

    def test_errors(self):
        r = self.c.post("/api/v1/experiments", json=self.body(statistic={"id": "count_of", "params": {"target": "x"}}))
        self.assertEqual((r.status_code, r.json["error"]["code"]), (422, "invalid_parameters"))
        r = self.c.post("/api/v1/experiments", json=self.body(trials=10**7))
        self.assertEqual((r.status_code, r.json["error"]["code"]), (422, "limit_exceeded"))
        r = self.c.post("/api/v1/experiments", json=self.body(n=10**5, trials=10**5))
        self.assertEqual(r.json["error"]["code"], "limit_exceeded")
        r = self.c.post("/api/v1/experiments", json=self.body(generator={"id": "ghost", "params": {}}))
        self.assertEqual(r.json["error"]["code"], "unknown_plugin")
        r = self.c.post("/api/v1/experiments", data="not json", content_type="application/json")
        self.assertEqual((r.status_code, r.json["error"]["code"]), (400, "malformed_request"))
        r = self.c.post("/api/v1/experiments", json={"n": "x", "bogus": 1})
        self.assertEqual(r.status_code, 422)
        self.assertGreaterEqual(len(r.json["error"]["details"]), 3)
        self.assertEqual(self.c.get("/api/v1/nope").status_code, 404)
        r = self.c.post("/api/v1/experiments/validate", json=self.body(generator={
            "id": "markov", "params": {"transition_matrix": [[1.0]]}}))
        self.assertEqual(r.json["error"]["code"], "incompatible_components")

    def test_validate_reports_path_space(self):
        d = self.c.post("/api/v1/experiments/validate", json=self.body()).json
        self.assertEqual(d["path_space"]["kind"], "real")
        self.assertTrue(d["has_theory"])


# ==================================================================== plugins
class PluginTests(unittest.TestCase):
    def test_third_party_plugin_end_to_end(self):
        import sys
        sys.path.insert(0, "examples")
        try:
            import probsim_extras as ex
        finally:
            sys.path.pop(0)
        self.assertIn("random_walk", generators)
        self.assertIn("mean_abs_deviation", statistics)
        g = gen("random_walk", p_up=0.5)
        s = stat("mean_abs_deviation")
        _, res = run(g, s, 100, 5000)
        self.assertTrue(np.all(res.y >= 0))
        b = g.sample(50, 100, np.random.default_rng(0)).values
        self.assertTrue(np.all(np.abs(np.diff(b, axis=1)) == 1))
        svc = ExperimentService(generators, statistics, distributions, theory)
        out = svc.run(ExperimentRequest.from_json({"generator": {"id": "random_walk", "params": {}}, "statistic": {"id": "mean_abs_deviation"}, "n": 50, "trials": 500, "seed": 1}))
        self.assertIsNone(out["theory"])  # no closed form registered: honest Monte Carlo only

    def test_entry_point_loading(self):
        from unittest import mock
        import importlib.metadata as md

        cls = statistics.get("mean")

        class EP:
            name = "mean_alias"
            def load(self): return cls

        reg = Registry("statistic")
        with mock.patch.object(md, "entry_points", return_value=[EP()]):
            self.assertEqual(reg.load_entry_points("probsim.statistics"), ["mean_alias"])
        self.assertIn("mean", reg)

        class Broken:
            name = "broken"
            def load(self): raise ImportError("boom")

        with mock.patch.object(md, "entry_points", return_value=[Broken()]):
            with self.assertLogs("probsim.core.plugin", level="ERROR"):
                self.assertEqual(Registry("statistic").load_entry_points("x"), [])


if __name__ == "__main__":
    unittest.main()
