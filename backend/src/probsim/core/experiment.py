"""The Experiment aggregate: a Generator, a Statistic, and (n, trials, seed).

Pipeline for every trial::

    Generator -> path (X_1..X_n) -> Statistic f -> Y = f(path)

Execution is *chunked and deterministic*: trials are processed in blocks, and block ``c``
draws from its own RNG stream ``SeedSequence(seed, spawn_key=(c,))``. Consequences:

* memory is O(trials + chunk_size * n), never O(trials * n);
* the same spec always yields bit-identical results;
* any single trial can be regenerated later (``Experiment.trial``) without storing paths;
* chunks are independent, so they can be farmed out to worker processes and merged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .analysis import build_histogram, running_mean_curve, summarize
from .errors import ComputationError, ParameterError
from .generator import Generator
from .results import ExperimentResult, RunningMoments, TrialResult
from .statistic import Statistic
from .types import PathBatch

DEFAULT_CHUNK_ELEMENTS = 2_000_000


def _require_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ParameterError(f"{name} must be an integer >= {minimum}", [{"loc": [name], "message": f"must be an integer >= {minimum}"}])


@dataclass(frozen=True)
class Experiment:
    generator: Generator
    statistic: Statistic
    n: int
    trials: int
    seed: int
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS

    def __post_init__(self) -> None:
        _require_int("n", self.n, 1)
        _require_int("trials", self.trials, 1)
        _require_int("seed", self.seed, 0)
        _require_int("chunk_elements", self.chunk_elements, 1)
        # Fail fast, before any sampling: length feasibility and path/statistic compatibility.
        self.generator.check_length(self.n)
        self.statistic.check_length(self.n)
        self.statistic.check_compatible(self.generator.path_space())

    # ------------------------------------------------------------------ chunking
    @property
    def chunk_size(self) -> int:
        per_trial = max(1, self.generator.work_per_trial(self.n))
        return max(1, min(self.trials, self.chunk_elements // per_trial))

    def _chunks(self) -> Iterator[tuple[int, int, int]]:
        """Yield (chunk_index, first_trial_index, size)."""
        cs = self.chunk_size
        for c, start in enumerate(range(0, self.trials, cs)):
            yield c, start, min(cs, self.trials - start)

    def _rng(self, chunk_index: int) -> np.random.Generator:
        seq = np.random.SeedSequence(entropy=int(self.seed), spawn_key=(chunk_index,))
        return np.random.Generator(np.random.PCG64(seq))

    def _draw(self, chunk_index: int, size: int) -> PathBatch:
        batch = self.generator.sample(self.n, size, self._rng(chunk_index))
        if batch.values.shape != (size, self.n) or batch.space != self.generator.path_space():
            raise ComputationError(
                f"generator '{self.generator.id}' returned shape {batch.values.shape} / space {batch.space}, "
                f"expected ({size}, {self.n}) / {self.generator.path_space()}"
            )
        return batch

    def _apply(self, batch: PathBatch) -> np.ndarray:
        y = np.asarray(self.statistic.compute(batch), dtype=np.float64)
        if y.shape != (batch.n_trials,):
            raise ComputationError(f"statistic '{self.statistic.id}' returned shape {y.shape}, expected ({batch.n_trials},)")
        if not np.all(np.isfinite(y)):
            raise ComputationError(f"statistic '{self.statistic.id}' produced non-finite values")
        return y

    def _extract(self, batch: PathBatch, y: np.ndarray, lo: int, hi: int, first_index: int) -> list[TrialResult]:
        sub = batch.select(lo, hi)
        running = self.statistic.running(sub) if self.statistic.supports_running else None
        return [
            TrialResult(
                index=first_index + lo + i,
                path=np.array(sub.values[i]),
                y=float(y[lo + i]),
                running=None if running is None else np.asarray(running[i], dtype=np.float64),
            )
            for i in range(hi - lo)
        ]

    # ------------------------------------------------------------------ public API
    def trial(self, index: int) -> TrialResult:
        """Regenerate trial ``index`` exactly as it occurred in ``run`` (no stored paths needed)."""
        if not 0 <= index < self.trials:
            raise ParameterError(f"trial index must be in [0, {self.trials - 1}]", [{"loc": ["index"], "message": "out of range"}])
        c, row = divmod(index, self.chunk_size)
        first = c * self.chunk_size
        batch = self._draw(c, min(self.chunk_size, self.trials - first))
        return self._extract(batch, self._apply(batch), row, row + 1, first)[0]

    def run(self, *, n_examples: int = 5, max_convergence_points: int = 300) -> ExperimentResult:
        started = time.perf_counter()
        y = np.empty(self.trials, dtype=np.float64)
        moments = RunningMoments()
        examples: list[TrialResult] = []

        for c, start, size in self._chunks():
            batch = self._draw(c, size)
            y_chunk = self._apply(batch)
            y[start : start + size] = y_chunk
            moments = moments.merge(RunningMoments.from_array(y_chunk))
            if len(examples) < n_examples:
                take = min(n_examples - len(examples), size)
                examples.extend(self._extract(batch, y_chunk, 0, take, start))

        kind = self.statistic.output_kind(self.generator.path_space())
        return ExperimentResult(
            y=y,
            summary=summarize(y, moments),
            histogram=build_histogram(y, kind),
            convergence=running_mean_curve(y, max_convergence_points),
            examples=tuple(examples),
            output_kind=kind,
            chunk_size=self.chunk_size,
            elapsed_seconds=time.perf_counter() - started,
        )
