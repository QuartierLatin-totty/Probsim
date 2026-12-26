"""The Markov kernel backends (P3-04): NumPy and Numba must give bit-identical results.

``reference_sample`` is a verbatim copy of the time loop that ``MarkovGenerator.sample`` had before
the kernels were introduced (commit 4e46fc0), so both backends are compared with the old numbers,
not merely with each other. Tests that need Numba are skipped when it is not installed, unless
``PROBSIM_KERNEL=numba`` demands it (the CI job that installs Numba), in which case they fail.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import probsim
from probsim.builtin import load_builtin_plugins
from probsim.builtin.generators import markov, markov_kernel
from probsim.core import ComponentRef, Experiment
from probsim.registries import generators, statistics
from probsim.web import create_app

load_builtin_plugins()

REQUIRED = os.environ.get(markov_kernel.ENV_VAR, "").strip().lower() == "numba"
HAVE_NUMBA = REQUIRED or importlib.util.find_spec("numba") is not None
BACKENDS = ["numpy", "numba"] if HAVE_NUMBA else ["numpy"]
needs_numba = unittest.skipUnless(HAVE_NUMBA, "Numba is not installed (pip install -e '.[fast]')")


@contextlib.contextmanager
def backend(name: str):
    """Run a block under PROBSIM_KERNEL=name (spawned worker processes inherit it too)."""
    with mock.patch.dict(os.environ, {markov_kernel.ENV_VAR: name}):
        markov_kernel.reset()
        try:
            yield
        finally:
            markov_kernel.reset()


def chain(k: int, *, seed: int = 0, kind: str = "categorical", sparse: bool = False, start: str = "first"):
    r = np.random.default_rng(seed)
    P = r.random((k, k)) + 0.01
    if sparse:
        P *= r.random((k, k)) < 0.3
        P[np.arange(k), (np.arange(k) + 1) % k] += 0.05  # every row keeps at least one transition
    P /= P.sum(axis=1, keepdims=True)
    params: dict = {"transition_matrix": P.tolist()}
    if kind == "integer":
        params["state_values"] = list(range(10, 10 + k))
    elif kind == "real":
        params["state_values"] = [i + 0.5 for i in range(k)]
    if start == "random":
        init = r.random(k) + 0.01
        params["initial_distribution"] = (init / init.sum()).tolist()
    return generators.create(ComponentRef("markov", params))


def reference_sample(g, n: int, trials: int, rng: np.random.Generator) -> np.ndarray:
    codes = np.empty((n, trials), dtype=np.int64)
    x = np.searchsorted(g._init_cum, rng.random(trials), side="right")
    codes[0] = x
    for t in range(1, n):
        u = rng.random(trials)
        x = np.count_nonzero(g._cum[x] <= u[:, None], axis=1)
        codes[t] = x
    codes = np.ascontiguousarray(codes.T)
    return codes if g.state_values is None else g.state_values[codes]


class SameNumbersAsBeforeTests(unittest.TestCase):
    def check(self, g, n: int, trials: int, seed: int) -> None:
        ref_rng = np.random.default_rng(seed)
        want = reference_sample(g, n, trials, ref_rng)
        for name in BACKENDS:
            with backend(name):
                rng = np.random.default_rng(seed)
                got = g.sample(n, trials, rng).values
                self.assertEqual(markov_kernel.warm_up(), name)
            label = f"{name} k={g.n_states} n={n} trials={trials} seed={seed}"
            self.assertEqual(got.dtype, want.dtype, label)
            np.testing.assert_array_equal(got, want, err_msg=label)
            self.assertEqual(rng.bit_generator.state, ref_rng.bit_generator.state, f"{label}: consumed differently")

    def test_shapes_and_state_counts(self):
        shapes = [(1, 1), (1, 50), (2, 1), (50, 7), (70_000, 1), (3, 70_000), (500, 300)]
        for k in (1, 2, 3, 17, 100):
            for n, trials in shapes:
                if n * trials * k > 1_500_000 and k > 3:
                    continue
                with self.subTest(k=k, n=n, trials=trials):
                    self.check(chain(k, seed=k), n, trials, seed=n + trials)

    def test_random_small_chains(self):
        r = np.random.default_rng(2026)
        for case in range(150):
            k = int(r.integers(1, 8))
            g = chain(k, seed=case, kind=("categorical", "integer", "real")[case % 3],
                      sparse=bool(case % 2), start=("first", "random")[(case // 2) % 2])
            with self.subTest(case=case):
                self.check(g, int(r.integers(1, 40)), int(r.integers(1, 40)), seed=case)

    def test_slab_size_never_changes_results(self):
        g = chain(3, seed=5, kind="integer")
        want = reference_sample(g, 101, 13, np.random.default_rng(1))
        for slab in (1, 13, 14, 100, 10**9):
            for name in BACKENDS:
                with self.subTest(slab=slab, backend=name), backend(name), mock.patch.object(markov, "_SLAB_ELEMENTS", slab):
                    np.testing.assert_array_equal(g.sample(101, 13, np.random.default_rng(1)).values, want)

    def test_ties_and_rounding_of_the_cumulative_sums(self):
        """Uniforms exactly on a boundary, and a row whose partial sum rounds above the final 1.0."""
        cum = np.array([[0.25, 0.5, 1.0], [0.0, 0.0, 1.0], [0.5, np.nextafter(1.0, 2.0), 1.0]])
        values = [0.0, 0.25, np.nextafter(0.25, 0), 0.5, np.nextafter(0.5, 0), np.nextafter(1.0, 0)]
        u = np.array([[v] * 3 for v in values])
        x = np.array([0, 1, 2], dtype=np.int64)
        want, state = np.empty(u.shape, dtype=np.int64), x
        for t in range(u.shape[0]):
            state = np.array([sum(c <= u[t, j] for c in cum[state[j]]) for j in range(3)])
            want[t] = state
        for name in BACKENDS:
            with self.subTest(name), backend(name):
                out = np.empty(u.shape, dtype=np.int64)
                markov_kernel.get_advance()(cum, x.copy(), u, out)
                np.testing.assert_array_equal(out, want)


@needs_numba
class ExperimentLevelTests(unittest.TestCase):
    """run / trial / run_range / workers are identical whichever backend computes them."""

    def results(self, name: str, workers: int = 1):
        with backend(name):
            g = chain(3, seed=9, kind="real", start="random")
            s = statistics.create(ComponentRef("mean", {}))
            e = Experiment(g, s, 200, 8_000, 11, workers=workers, chunk_elements=1)  # 3 blocks, the last one partial
            r = e.run(n_examples=4)
            trial = e.trial(e.block_trials + 3)
            return r, trial.path, e.run_range(e.block_trials - 2, e.block_trials + 2)

    def test_identical(self):
        ref, ref_path, ref_range = self.results("numpy")
        for name, workers in (("numba", 1), ("numba", 2)):
            with self.subTest(backend=name, workers=workers):
                r, path, part = self.results(name, workers)
                np.testing.assert_array_equal(r.y, ref.y)
                self.assertEqual(r.summary, ref.summary)
                np.testing.assert_array_equal(path, ref_path)
                np.testing.assert_array_equal(part, ref_range)
                for a, b in zip(r.examples, ref.examples):
                    np.testing.assert_array_equal(a.path, b.path)


class BackendSelectionTests(unittest.TestCase):
    def test_numpy_can_be_forced(self):
        with backend("numpy"):
            self.assertEqual(markov_kernel.warm_up(), "numpy")
            self.assertIs(markov_kernel.get_advance(), markov_kernel.advance_numpy)

    def test_invalid_value_is_rejected(self):
        with backend("cuda"), self.assertRaises(ValueError):
            markov_kernel.warm_up()

    def test_without_numba(self):
        with mock.patch.dict(sys.modules, {"numba": None}):  # makes ``import numba`` fail
            with backend("auto"):
                self.assertEqual(markov_kernel.warm_up(), "numpy")
            with backend("numba"), self.assertRaises(RuntimeError):
                markov_kernel.warm_up()

    def test_a_broken_numba_falls_back_with_a_warning(self):
        broken = types.ModuleType("numba")

        def njit(**kw):
            raise TypeError("incompatible NumPy")

        broken.njit = njit
        with mock.patch.dict(sys.modules, {"numba": broken}), backend("auto"):
            with self.assertLogs(markov_kernel.log, level="WARNING"):
                self.assertEqual(markov_kernel.warm_up(), "numpy")

    @needs_numba
    def test_auto_prefers_numba(self):
        with backend("auto"):
            self.assertEqual(markov_kernel.warm_up(), "numba")

    def test_the_web_app_warms_the_kernel_up(self):
        with backend("auto"):
            create_app()
            self.assertIsNotNone(markov_kernel._loaded)


@needs_numba
class UnwritableCacheTests(unittest.TestCase):
    """Numba raises when it has nowhere to write its cache: the kernel must still work."""

    def test_no_writable_cache_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "lib" / "probsim"
            shutil.copytree(Path(probsim.__file__).parent, pkg, ignore=shutil.ignore_patterns("__pycache__"))
            # A regular file where a directory is needed cannot be written to, even by an administrator.
            blocker = root / "blocker"
            blocker.write_text("")
            (pkg / "builtin" / "generators" / "__pycache__").write_text("")
            env = {**os.environ, markov_kernel.ENV_VAR: "numba", "PYTHONPATH": str(root / "lib"),
                   "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(blocker / "home"),
                   "XDG_CACHE_HOME": str(blocker / "cache"), "NUMBA_CACHE_DIR": str(blocker / "numba")}
            code = (
                "import numpy as np\n"
                "from probsim.builtin import load_builtin_plugins\n"
                "from probsim.builtin.generators import markov_kernel\n"
                "from probsim.core import ComponentRef\n"
                "from probsim.registries import generators\n"
                "load_builtin_plugins()\n"
                "g = generators.create(ComponentRef('markov', {}))\n"
                "print(markov_kernel.warm_up(), int(g.sample(100, 50, np.random.default_rng(3)).values.sum()))\n"
            )
            done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            g = generators.create(ComponentRef("markov", {}))
            want = int(reference_sample(g, 100, 50, np.random.default_rng(3)).sum())
            self.assertEqual(done.stdout.split(), ["numba", str(want)])
            if sys.platform.startswith("linux"):  # elsewhere the user cache directory ignores these variables
                self.assertIn("without an on-disk cache", done.stderr)


if __name__ == "__main__":
    unittest.main()
