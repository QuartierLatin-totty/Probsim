"""Reproducibility of results (RNG layout ``pcg64-block-v2``, ADR 0001 / docs/reproducibility.md).

The guarantee under test: for the same (spec, seed, rng layout, plugin versions) and the same NumPy
version, results are *bit-identical* whatever the ``chunk_elements``, the number of ``workers``,
the execution order or the way the trial range is split. All comparisons here are exact
(``assert_array_equal`` / ``==``), never approximate.

Run with:  PYTHONPATH=src:examples python -m unittest discover -s tests -v   (or: pytest)
"""
from __future__ import annotations

import hashlib
import unittest
from dataclasses import dataclass, fields
from unittest import mock

import numpy as np

from probsim.builtin import load_builtin_plugins
from probsim.core import ComponentRef, Experiment, Generator, ParameterError, PathBatch, PathSpace, ValueKind
from probsim.core import rng_layout
from probsim.core.params import Params
from probsim.registries import distributions, generators, statistics, theory
from probsim.service import ExperimentRequest, ExperimentService, Limits
from probsim.web import create_app

load_builtin_plugins()


def gen(id_, **params):
    return generators.create(ComponentRef(id_, params))


def iid(dist_id, **p):
    return gen("iid", distribution={"id": dist_id, "params": p})


def stat(id_, **params):
    return statistics.create(ComponentRef(id_, params))


def markov2():
    return gen("markov", transition_matrix=[[0.8, 0.2], [0.4, 0.6]], states=["a", "b"])


def markov3_numeric():
    return gen("markov", transition_matrix=[[0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]], state_values=[1.5, 2.5, 7.0])


def digest(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()


def same_result(tc: unittest.TestCase, a, b, msg: str = "") -> None:
    """Every number a run produces is bit-identical (``chunk_size``/timing are scheduling info)."""
    np.testing.assert_array_equal(a.y, b.y, err_msg=msg)
    tc.assertEqual(a.summary, b.summary, msg)  # dataclass equality: floats compared exactly
    np.testing.assert_array_equal(a.histogram.counts, b.histogram.counts)
    np.testing.assert_array_equal(a.histogram.positions, b.histogram.positions)
    for f in ("k", "mean", "lo", "hi"):
        np.testing.assert_array_equal(getattr(a.convergence, f), getattr(b.convergence, f))
    tc.assertEqual([t.index for t in a.examples], [t.index for t in b.examples], msg)
    for ta, tb in zip(a.examples, b.examples):
        np.testing.assert_array_equal(ta.path, tb.path)
        tc.assertEqual(ta.y, tb.y)
        if ta.running is not None:
            np.testing.assert_array_equal(ta.running, tb.running)


# Cases chosen so that the run spans several logical blocks and ends in a partial one.
#   iid n=1000: block = 2,000 trials;   Markov(2 states) n=200: block = 5,000;   w/o replacement N=500, n=40: block = 3,703
CASES = {
    "iid normal / mean": (lambda: iid("normal"), lambda: stat("mean"), 1000, 5_300),
    "iid poisson / sum": (lambda: iid("poisson"), lambda: stat("sum"), 1000, 4_500),
    "without replacement / variance": (lambda: gen("without_replacement", range_size=500), lambda: stat("variance"), 40, 9_000),
    "markov categorical / count_of": (markov2, lambda: stat("count_of", target="a"), 200, 12_000),
    "markov numeric / median": (markov3_numeric, lambda: stat("median"), 100, 9_000),
}


def build(case: str, **kw) -> Experiment:
    g, s, n, trials = CASES[case]
    return Experiment(g(), s(), n, kw.pop("trials", trials), kw.pop("seed", 20240607), **kw)


# ----------------------------------------------------------------------------- the layout itself
class LayoutDefinitionTests(unittest.TestCase):
    def test_layout_id_and_budget(self):
        self.assertEqual(rng_layout.RNG_LAYOUT, "pcg64-block-v2")
        self.assertEqual(rng_layout.BLOCK_ELEMENTS, 2_000_000)
        self.assertEqual(rng_layout.SUPPORTED_RNG_LAYOUTS, ("pcg64-block-v2",))

    def test_block_size_depends_only_on_n_and_generator(self):
        base = build("iid normal / mean")
        self.assertEqual(base.block_trials, 2_000_000 // 1000)
        for kw in ({"chunk_elements": 1}, {"chunk_elements": 10**9}, {"workers": 3}, {"trials": 7}, {"seed": 99}):
            self.assertEqual(build("iid normal / mean", **kw).block_trials, base.block_trials, kw)
        self.assertEqual(build("markov categorical / count_of").block_trials, 2_000_000 // (200 * 2))
        self.assertEqual(build("without replacement / variance").block_trials, 2_000_000 // (500 + 40))

    def test_block_rng_is_pcg64_with_documented_seed_construction(self):
        expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=77, spawn_key=(5,))))
        got = rng_layout.block_rng(77, 5)
        self.assertIsInstance(got.bit_generator, np.random.PCG64)
        np.testing.assert_array_equal(got.random(8), expected.random(8))
        # different blocks and different seeds are different streams
        self.assertNotEqual(rng_layout.block_rng(77, 6).random(), rng_layout.block_rng(77, 5).random())
        self.assertNotEqual(rng_layout.block_rng(78, 5).random(), rng_layout.block_rng(77, 5).random())

    def test_unsupported_layout_is_rejected(self):
        with self.assertRaises(ParameterError) as cm:
            Experiment(iid("normal"), stat("mean"), 5, 5, 1, rng_layout="pcg64-chunk-v1")
        self.assertEqual(cm.exception.details[0]["loc"], ["rng_layout"])
        with self.assertRaises(ParameterError):
            Experiment(iid("normal"), stat("mean"), 5, 5, 1, workers=0)

    def test_block_budget_is_part_of_the_layout(self):
        """Negative control: another budget really gives different numbers, hence needs another layout id."""
        a = build("iid normal / mean").run(n_examples=0).y
        with mock.patch.object(rng_layout, "BLOCK_ELEMENTS", 500_000):
            b = build("iid normal / mean").run(n_examples=0).y
        self.assertFalse(np.array_equal(a, b))


# ------------------------------------------------------------------------ bit-identical results
class BitIdenticalResultsTests(unittest.TestCase):
    def test_rerun_is_identical(self):
        for name in CASES:
            with self.subTest(name):
                e = build(name)
                same_result(self, e.run(n_examples=4), e.run(n_examples=4), name)

    def test_chunk_elements_does_not_change_anything(self):
        for name in CASES:
            with self.subTest(name):
                ref = build(name).run(n_examples=4)
                e0 = build(name)
                for ce in (1, e0.block_elements // 2, e0.block_elements, 2 * e0.block_elements + 1, 3 * e0.block_elements, 10**9):
                    e = build(name, chunk_elements=ce)
                    r = e.run(n_examples=4)
                    same_result(self, ref, r, f"{name} chunk_elements={ce}")
                self.assertGreater(len(list(build(name, chunk_elements=1)._chunks())), 1)  # the knob really changes the schedule
                self.assertEqual(len(list(build(name, chunk_elements=10**9)._chunks())), 1)

    def test_chunk_size_reported_but_irrelevant(self):
        a, b = build("iid normal / mean", chunk_elements=1), build("iid normal / mean", chunk_elements=10**9)
        self.assertNotEqual(a.chunk_size, b.chunk_size)
        self.assertEqual(a.run().rng_layout, b.run().rng_layout)

    def test_logical_block_boundaries(self):
        """trials = k*B - 1, k*B, k*B + 1 for the first two boundaries, including the last partial block."""
        for name in ("iid normal / mean", "markov categorical / count_of", "without replacement / variance"):
            with self.subTest(name):
                B = build(name).block_trials
                big = build(name, trials=3 * B + 1).run(n_examples=0).y
                for t in (1, B - 1, B, B + 1, 2 * B - 1, 2 * B, 2 * B + 1, 3 * B):
                    y = build(name, trials=t).run(n_examples=0).y
                    np.testing.assert_array_equal(y, big[:t], err_msg=f"{name} trials={t}")  # also: extending a run keeps its prefix

    def test_run_range_equals_slice_of_full_run(self):
        for name in CASES:
            with self.subTest(name):
                e = build(name)
                full = e.run(n_examples=0).y
                B = e.block_trials
                for lo, hi in [(0, e.trials), (0, 1), (e.trials - 1, e.trials), (B - 3, B + 3), (B, 2 * B), (7, B + 1), (B + 1, e.trials)]:
                    if hi <= e.trials:
                        np.testing.assert_array_equal(e.run_range(lo, hi), full[lo:hi], err_msg=f"{name} [{lo},{hi})")

    def test_split_execution_in_any_order_equals_one_shot(self):
        for name in ("iid normal / mean", "markov categorical / count_of"):
            with self.subTest(name):
                e = build(name)
                full = e.run(n_examples=0).y
                edges = [0, 1, 777, e.block_trials, e.block_trials + 5, 2 * e.block_trials + 11, e.trials]
                pieces = {i: e.run_range(edges[i], edges[i + 1]) for i in reversed(range(len(edges) - 1))}  # reverse order
                np.testing.assert_array_equal(np.concatenate([pieces[i] for i in range(len(edges) - 1)]), full)

    def test_run_range_validates(self):
        e = build("iid normal / mean")
        for lo, hi in [(-1, 5), (5, 5), (6, 5), (0, e.trials + 1)]:
            with self.assertRaises(ParameterError):
                e.run_range(lo, hi)

    def test_summary_is_independent_of_chunking_down_to_the_last_bit(self):
        a = build("iid normal / mean", chunk_elements=1).run().summary
        b = build("iid normal / mean", chunk_elements=10**9).run().summary
        for f in fields(a):
            self.assertEqual(getattr(a, f.name), getattr(b, f.name), f.name)


# -------------------------------------------------------------------------------- parallelism
class WorkersTests(unittest.TestCase):
    def test_worker_count_does_not_change_results(self):
        ref = build("iid normal / mean").run(n_examples=6)
        for w in (2, 4):
            with self.subTest(workers=w):
                same_result(self, ref, build("iid normal / mean", workers=w).run(n_examples=6), f"workers={w}")

    def test_workers_with_non_prefix_stable_generator_and_other_chunking(self):
        ref = build("markov categorical / count_of").run(n_examples=3)
        r = build("markov categorical / count_of", workers=3, chunk_elements=1).run(n_examples=3)
        same_result(self, ref, r, "markov, 3 workers, one block per chunk")

    def test_more_workers_than_chunks_is_fine(self):
        e = build("iid normal / mean", trials=500, workers=8)
        same_result(self, build("iid normal / mean", trials=500).run(), e.run())


# ---------------------------------------------------------------------------------- trace
class TrialRegenerationTests(unittest.TestCase):
    def test_trial_equals_the_run_exactly(self):
        for name in CASES:
            with self.subTest(name):
                e = build(name)
                r = e.run(n_examples=3)
                B = e.block_trials
                idx = sorted({0, 1, 2, B - 1, B, B + 1, 2 * B - 1, 2 * B, e.trials - 1})
                for i in idx:
                    if 0 <= i < e.trials:
                        t = e.trial(i)
                        self.assertEqual(t.y, r.y[i], f"{name} trial {i}")  # exact, not approximate
                        self.assertEqual(t.index, i)
                for ex in r.examples:  # the example paths shown in the UI are the same trials
                    t = e.trial(ex.index)
                    np.testing.assert_array_equal(t.path, ex.path)
                    self.assertEqual(t.y, ex.y)
                    if ex.running is not None:
                        np.testing.assert_array_equal(t.running, ex.running)

    def test_trial_does_not_depend_on_server_chunking(self):
        for name in ("iid normal / mean", "markov categorical / count_of"):
            with self.subTest(name):
                y = build(name).run(n_examples=0).y
                for ce in (1, 10**9):
                    e = build(name, chunk_elements=ce, workers=1)
                    for i in (0, e.block_trials - 1, e.block_trials, e.trials - 1):
                        self.assertEqual(e.trial(i).y, y[i])

    def test_trial_out_of_range(self):
        e = build("iid normal / mean")
        for i in (-1, e.trials):
            with self.assertRaises(ParameterError):
                e.trial(i)


# ------------------------------------------------------------------------ layout identification
class ServiceIdentificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.c = cls.app.test_client()
        cls.body = {"generator": {"id": "iid", "params": {}}, "statistic": {"id": "mean", "params": {}},
                    "n": 400, "trials": 7_000, "seed": 5, "examples": 3}

    def test_layout_is_reported_in_spec_meta_and_trace(self):
        d = self.c.post("/api/v1/experiments", json=self.body).get_json()
        self.assertEqual(d["spec"]["rng_layout"], "pcg64-block-v2")
        self.assertEqual(d["meta"]["rng_layout"], "pcg64-block-v2")
        self.assertEqual(d["meta"]["block_trials"], 2_000_000 // 400)
        self.assertEqual(d["meta"]["block_elements"], 2_000_000)
        t = self.c.post("/api/v1/experiments/trace", json={**self.body, "index": 2}).get_json()
        self.assertEqual(t["meta"]["rng_layout"], "pcg64-block-v2")
        self.assertEqual(t["trial"]["y"], d["examples"][2]["y"])

    def test_explicit_layout_is_accepted_and_unknown_one_is_a_422(self):
        ok = self.c.post("/api/v1/experiments", json={**self.body, "rng_layout": "pcg64-block-v2"})
        self.assertEqual(ok.status_code, 200)
        bad = self.c.post("/api/v1/experiments", json={**self.body, "rng_layout": "pcg64-chunk-v1"})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(bad.get_json()["error"]["details"][0]["loc"], ["rng_layout"])
        bad_trace = self.c.post("/api/v1/experiments/trace", json={**self.body, "index": 0, "rng_layout": "nope"})
        self.assertEqual(bad_trace.status_code, 422)

    def test_cache_key_contains_the_layout_but_not_scheduling(self):
        req = ExperimentRequest.from_json(self.body)
        key = req.canonical(5)
        self.assertIn('"rng":"pcg64-block-v2"', key)
        explicit = ExperimentRequest.from_json({**self.body, "rng_layout": "pcg64-block-v2"})
        self.assertEqual(explicit.canonical(5), key)  # default and explicit are the same computation
        from dataclasses import replace
        self.assertNotEqual(replace(req, rng_layout="pcg64-future").canonical(5), key)
        for word in ("chunk", "worker"):
            self.assertNotIn(word, key)

    def test_limits_dict_is_unchanged(self):
        self.assertEqual(set(Limits().to_dict()), {"max_trials", "max_path_length", "max_seconds", "max_examples"})

    def test_different_server_settings_give_identical_api_results_and_traces(self):
        """The original bug: same spec + seed, different server chunk setting -> different numbers."""
        def service(**kw):
            return ExperimentService(generators, statistics, distributions, theory, Limits(**kw))
        specs = [
            self.body,
            {**self.body, "generator": {"id": "markov", "params": {"transition_matrix": [[0.8, 0.2], [0.4, 0.6]], "states": ["a", "b"]}},
             "statistic": {"id": "count_of", "params": {"target": "a"}}, "n": 150, "trials": 20_000},
        ]
        for spec in specs:
            req = ExperimentRequest.from_json(spec)
            a = service(chunk_elements=1).run(req)
            b = service(chunk_elements=10**9).run(req)
            c = service(chunk_elements=777_777, workers=2).run(req)
            for other in (b, c):
                for key in ("summary", "histogram", "convergence", "examples", "theory", "spec"):
                    self.assertEqual(a[key], other[key], key)
            self.assertNotEqual(a["meta"]["chunk_size"], b["meta"]["chunk_size"])
            treq = ExperimentRequest.from_json({**spec, "index": 4, "examples": 0}, require_seed=True, allow_index=True)
            ta = service(chunk_elements=1).trace(treq)
            tb = service(chunk_elements=10**9).trace(treq)
            self.assertEqual(ta, tb)


# ------------------------------------------------------------- the prefix-stability promise
class PrefixStabilityTests(unittest.TestCase):
    def test_declared_generators_really_are_prefix_stable(self):
        cases = [iid(d) for d in ("normal", "exponential", "uniform", "poisson", "bernoulli", "finite_discrete", "cauchy")]
        cases += [gen("without_replacement", range_size=300), gen("without_replacement", values=[1.5, 2.5, 2.5, 9, 10, 11, 3, 4]),
                  gen("without_replacement", urn={"r": 5, "b": 3})]
        for g in cases:
            with self.subTest(g.id, params=str(g.params)[:60]):
                self.assertTrue(g.rng_prefix_stable)
                n = 5 if "urn" in str(g.params) or "values" in str(g.params) else 30
                self.assertTrue(rng_layout.check_prefix_stability(g, n))

    def test_markov_is_not_prefix_stable_and_says_so(self):
        for g in (markov2(), markov3_numeric()):
            self.assertFalse(g.rng_prefix_stable)
            self.assertFalse(rng_layout.check_prefix_stability(g, 40), "time-major draws: the flag must stay False")


# ------------------------------------------------------- statistics: bit-wise row independence
class StatisticRowIndependenceTests(unittest.TestCase):
    """compute(batch) must not depend on how many rows the batch has (new contract, ADR 0001)."""

    SPLITS = (1, 3, 64, 333)

    def check(self, g, s, n=57):
        batch = g.sample(n, 1000, rng_layout.block_rng(5, 0))
        full = np.asarray(s.compute(batch), dtype=np.float64)
        run_full = np.asarray(s.running(batch)) if s.supports_running else None
        for sp in self.SPLITS:
            parts = [np.asarray(s.compute(batch.select(i, min(i + sp, 1000))), dtype=np.float64) for i in range(0, 1000, sp)]
            np.testing.assert_array_equal(full.view(np.int64), np.concatenate(parts).view(np.int64), err_msg=f"{s.id} split {sp}")
            if run_full is not None:
                rparts = [np.asarray(s.running(batch.select(i, min(i + sp, 1000)))) for i in range(0, 1000, sp)]
                np.testing.assert_array_equal(run_full, np.concatenate(rparts), err_msg=f"{s.id} running split {sp}")

    def test_numeric_statistics(self):
        stats = [stat("sum"), stat("mean"), stat("variance", ddof=1), stat("variance", ddof=0), stat("std"), stat("median"),
                 stat("minimum"), stat("maximum"), stat("range"), stat("first_value"), stat("last_value"), stat("ci_covers_mean")]
        for g in (iid("normal"), iid("poisson"), iid("cauchy")):
            for s in stats:
                with self.subTest(g.params.distribution.id, statistic=s.id):
                    self.check(g, s)

    def test_count_of(self):
        self.check(markov2(), stat("count_of", target="a"))
        self.check(iid("poisson"), stat("count_of", target="2"))


# ---------------------------------------- a *new* generator is safe without knowing about layouts
@dataclass(frozen=True)
class _NoParams(Params):
    pass


def make_time_major(**attrs):
    """A generator written the way a plugin author would, knowing nothing about RNG layouts.

    It draws step by step across all trials (like a Markov chain), so it is *not* prefix stable.
    ``attrs`` lets a test override class attributes / methods.
    """
    class TimeMajor(Generator):
        id, display_name, description = "tm", "TM", "draws step by step across all trials"

        def __init__(self, params):
            super().__init__(params)
            self._space = PathSpace(ValueKind.REAL)

        def path_space(self):
            return self._space

        def sample(self, n, trials, rng):
            out = np.empty((n, trials))
            for t in range(n):
                out[t] = rng.normal(size=trials)  # time-major: a trial's stream position depends on `trials`
            return PathBatch(np.ascontiguousarray(out.T), self._space)

    for k, v in attrs.items():
        setattr(TimeMajor, k, v)
    return TimeMajor(_NoParams())


class NewGeneratorSafetyTests(unittest.TestCase):
    """A plugin author who knows nothing about the RNG layout still gets reproducible results."""

    def test_defaults_are_the_safe_ones(self):
        g = make_time_major()
        self.assertFalse(g.rng_prefix_stable)
        self.assertEqual(g.elements_per_trial(123), g.work_per_trial(123))  # memory-safe by default

    def test_default_generator_is_reproducible_under_every_scheduling(self):
        g = make_time_major()
        n, trials = 300, 12_000  # block = 6,666 trials: two blocks, the second one partial
        ref = Experiment(g, stat("mean"), n, trials, 3)
        r = ref.run(n_examples=4)
        for kw in ({"chunk_elements": 1}, {"chunk_elements": 10**9}):
            same_result(self, r, Experiment(g, stat("mean"), n, trials, 3, **kw).run(n_examples=4))
        B = ref.block_trials
        np.testing.assert_array_equal(ref.run_range(B - 5, B + 5), r.y[B - 5 : B + 5])
        for i in (0, B - 1, B, trials - 1):
            self.assertEqual(ref.trial(i).y, r.y[i])
        np.testing.assert_array_equal(Experiment(g, stat("mean"), n, B + 1, 3).run().y, r.y[: B + 1])

    def test_overriding_work_per_trial_does_not_break_correctness(self):
        g = make_time_major(work_per_trial=lambda self, n: 10 * n)
        e = Experiment(g, stat("mean"), 300, 9_000, 3)
        self.assertEqual(e.block_trials, 2_000_000 // 3000)  # follows work_per_trial by default
        y = e.run().y
        np.testing.assert_array_equal(Experiment(g, stat("mean"), 300, 9_000, 3, chunk_elements=1).run().y, y)
        self.assertEqual(e.trial(4_000).y, y[4_000])

    def test_a_single_trial_larger_than_the_block_budget(self):
        g = make_time_major(elements_per_trial=lambda self, n: 3_000_000)
        e = Experiment(g, stat("mean"), 3, 5, 1)
        self.assertEqual((e.block_trials, e.n_blocks), (1, 5))
        y = e.run().y
        self.assertEqual(e.trial(3).y, y[3])
        np.testing.assert_array_equal(e.run_range(1, 4), y[1:4])

    def test_a_wrong_prefix_stable_claim_is_detectable(self):
        liar = make_time_major(rng_prefix_stable=True)
        self.assertTrue(liar.rng_prefix_stable)
        self.assertFalse(rng_layout.check_prefix_stability(liar, 20), "check_prefix_stability must expose the false claim")


# -------------------------------------------------------------- compatibility with the old layout
def _legacy_chunked_y(exp: Experiment) -> np.ndarray:
    """The pre-v2 layout (``pcg64-chunk-v1``) at the default server setting, re-implemented as a reference."""
    per_trial = max(1, exp.generator.work_per_trial(exp.n))
    chunk = max(1, min(exp.trials, 2_000_000 // per_trial))
    parts = []
    for c, start in enumerate(range(0, exp.trials, chunk)):
        size = min(chunk, exp.trials - start)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=int(exp.seed), spawn_key=(c,))))
        parts.append(np.asarray(exp.statistic.compute(exp.generator.sample(exp.n, size, rng)), dtype=np.float64))
    return np.concatenate(parts)


class LegacyCompatibilityTests(unittest.TestCase):
    def test_iid_and_without_replacement_match_the_old_default_layout_exactly(self):
        cases = [
            (iid("normal"), stat("mean"), 30, 10), (iid("normal"), stat("mean"), 30, 200_000), (iid("poisson"), stat("sum"), 10, 300_000),
            (iid("cauchy"), stat("median"), 15, 30_000), (gen("without_replacement", range_size=500), stat("mean"), 40, 20_000),
            (gen("without_replacement", urn={"r": 5, "b": 3}), stat("count_of", target="r"), 6, 20_000),
        ]
        for g, s, n, trials in cases:
            with self.subTest(g.id, n=n, trials=trials):
                e = Experiment(g, s, n, trials, 9)
                np.testing.assert_array_equal(e.run(n_examples=0).y, _legacy_chunked_y(e))

    def test_markov_differs_exactly_in_the_last_partial_block(self):
        for g, s, n, trials in [(markov2(), stat("count_of", target="a"), 50, 70_000), (markov3_numeric(), stat("mean"), 50, 100_000)]:
            with self.subTest(trials=trials):
                e = Experiment(g, s, n, trials, 9)
                new, old = e.run(n_examples=0).y, _legacy_chunked_y(e)
                full = (trials // e.block_trials) * e.block_trials
                self.assertGreater(full, 0)
                self.assertLess(full, trials)  # there is a partial block
                np.testing.assert_array_equal(new[:full], old[:full])  # every full block is unchanged
                self.assertFalse(np.array_equal(new[full:], old[full:]))  # the partial block is not

    def test_markov_with_only_full_blocks_is_unchanged(self):
        e = Experiment(markov2(), stat("count_of", target="a"), 50, 100_000, 9)  # block = 20,000 -> exactly 5 blocks
        self.assertEqual(e.block_trials, 20_000)
        np.testing.assert_array_equal(e.run(n_examples=0).y, _legacy_chunked_y(e))

    def test_block_streams_golden(self):
        """The layout itself, with nothing but integer arithmetic involved: the raw 64-bit words of blocks 0..2.

        PCG64 and SeedSequence are frozen by NumPy and identical on every platform, so this holds on any OS, CPU and
        NumPy version. It fails only if the seed construction / block numbering of the layout is changed, which
        requires a new layout id (core/rng_layout.py).
        """
        want = [
            "09a826788e916df286592180a874d138a0f66ecf7647a6cc873735a3de5370e3",
            "4047507604e9c7aee8dfb93680698cd9ca77f40aed6e4a92117d892b68883003",
            "f6ab17f83b9a3ea4ac44addc56cad0fdce564dbad7517ad8744385ec26a88c0a",
        ]
        for block, expected in enumerate(want):
            raw = rng_layout.block_rng(9, block).bit_generator.random_raw(1000)
            self.assertEqual(hashlib.sha256(raw.tobytes()).hexdigest(), expected, f"block {block}")

    @unittest.skipUnless(np.__version__.startswith("2.5."), "golden values were recorded with NumPy 2.5.x")
    def test_golden_values_numpy_2_5(self):
        """Result hashes recorded with the baseline code (v1.0.0-baseline) and NumPy 2.5.4.

        Only quantities that do not go through the platform's math library (libm) belong here: **integer-valued**
        statistics of generators that draw integers/uniforms. Results built from ``normal``, ``exponential``, ...
        values (Y = mean of normals) can differ in the last bit between operating systems or C runtimes, because
        NumPy's samplers call ``log1p``/``exp`` in the distribution tails; those are covered by the *live*
        comparison with the old layout (``test_iid_and_without_replacement_match_the_old_default_layout_exactly``),
        which is exact on every platform. See docs/reproducibility.md.

        If this fails after a NumPy upgrade, NumPy changed how it turns random bits into numbers (``permuted``,
        integer sampling); re-record deliberately.
        """
        golden = {
            ("without replacement N=500 n=40 t=20000", lambda: Experiment(gen("without_replacement", range_size=500), stat("mean"), 40, 20_000, 9)):
                "dd4a07b39c1d29c7820f81949b45abd227b99a6ff95b934488a954c181c70dc2",
            ("markov n=50 t=70000 (v2 layout; differs from v1 in the last block)", lambda: Experiment(markov2(), stat("count_of", target="a"), 50, 70_000, 9)):
                "9a9eaac292dae44cc2e5ff956303fb4af6e75ab3f6c75ecfdfb0d98b203c60ff",
        }
        for (name, make), want in golden.items():
            with self.subTest(name):
                self.assertEqual(digest(make().run(n_examples=0).y), want)


if __name__ == "__main__":
    unittest.main()
