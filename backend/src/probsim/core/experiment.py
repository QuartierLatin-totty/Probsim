"""The Experiment aggregate: a Generator, a Statistic, and (n, trials, seed).

Pipeline for every trial::

    Generator -> path (X_1..X_n) -> Statistic f -> Y = f(path)

Execution is *block-structured and deterministic* (RNG layout ``pcg64-block-v2``, see
``core/rng_layout.py``). Trials are grouped into **logical blocks** whose size depends only on
``n`` and the generator; trial ``i`` is row ``i % B`` of block ``i // B`` and every block draws
from its own stream ``SeedSequence(seed, spawn_key=(block,))``. Execution is organised in
**chunks**, groups of whole blocks that are the unit of scheduling, progress and parallelism.
Chunking never influences a result. Consequences:

* the same (spec, seed, rng layout, NumPy version) gives bit-identical results for any
  ``chunk_elements``, any number of ``workers``, any execution order and any partition of the
  trial range into sub-runs (``run_range``);
* any single trial can be regenerated (``trial``) without storing paths;
* a run with more trials starts with exactly the results of a run with fewer trials;
* memory is O(trials + chunk), never O(trials * n).
"""
from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from . import rng_layout as layout
from .analysis import build_histogram, running_mean_curve, summarize
from .control import RunControl, active
from .errors import ComputationError, ParameterError
from .generator import Generator
from .results import ExperimentResult, TrialResult
from .statistic import Statistic
from .types import PathBatch

DEFAULT_CHUNK_ELEMENTS = 2_000_000
_POLL_SECONDS = 0.05  # how often a parallel run looks at its deadline while workers are busy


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
    #: Scheduling granularity only (how many blocks go into one chunk). Never changes results.
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS
    #: Worker processes for ``run``. 1 = in-process. Never changes results.
    workers: int = 1
    #: Which RNG layout to use. Part of the result's identity.
    rng_layout: str = layout.RNG_LAYOUT

    def __post_init__(self) -> None:
        _require_int("n", self.n, 1)
        _require_int("trials", self.trials, 1)
        _require_int("seed", self.seed, 0)
        _require_int("chunk_elements", self.chunk_elements, 1)
        _require_int("workers", self.workers, 1)
        layout.check_rng_layout(self.rng_layout)
        # Fail fast, before any sampling: length feasibility and path/statistic compatibility.
        self.generator.check_length(self.n)
        self.statistic.check_length(self.n)
        self.statistic.check_compatible(self.generator.path_space())

    # ------------------------------------------------------------------ layout (logical blocks)
    @property
    def block_trials(self) -> int:
        """Trials per logical block. Depends only on ``n`` and the generator (part of the layout)."""
        return layout.block_trials(self.generator.elements_per_trial(self.n))

    @property
    def block_elements(self) -> int:
        """Array elements in one full block (about ``layout.BLOCK_ELEMENTS``; larger only if one trial is)."""
        return self.block_trials * max(1, int(self.generator.elements_per_trial(self.n)))

    @property
    def n_blocks(self) -> int:
        return -(-self.trials // self.block_trials)

    # ------------------------------------------------------------------ chunking (scheduling only)
    @property
    def chunk_blocks(self) -> int:
        return max(1, self.chunk_elements // self.block_elements)

    @property
    def chunk_size(self) -> int:
        """Trials per processing chunk (kept for the API's ``meta``; has no effect on results)."""
        return min(self.trials, self.chunk_blocks * self.block_trials)

    def _chunk_plan(self) -> Iterator[tuple[int, tuple[tuple[int, int, int], ...]]]:
        """Yield (first_trial, blocks) where each block is (block_index, first_trial, rows)."""
        bt, cb = self.block_trials, self.chunk_blocks
        for first_block in range(0, self.n_blocks, cb):
            blocks = tuple(
                (b, b * bt, min(bt, self.trials - b * bt))
                for b in range(first_block, min(first_block + cb, self.n_blocks))
            )
            yield blocks[0][1], blocks

    def _chunks(self) -> Iterator[tuple[int, int, int]]:
        """Yield (chunk_index, first_trial_index, size)."""
        for c, (first, blocks) in enumerate(self._chunk_plan()):
            yield c, first, sum(rows for _, _, rows in blocks)

    # ------------------------------------------------------------------ drawing
    def _block_rng(self, block: int) -> np.random.Generator:
        return layout.block_rng(self.seed, block)

    def _draw(self, block: int, rows: int) -> PathBatch:
        """The first ``rows`` paths of block ``block`` (trials ``block*B`` ... ``block*B + rows - 1``).

        A prefix-stable generator draws only those rows; any other generator draws the whole
        block (so the numbers do not depend on how many rows are wanted) and the rows are sliced.
        """
        drawn = rows if self.generator.rng_prefix_stable else self.block_trials
        batch = self.generator.sample(self.n, drawn, self._block_rng(block))
        if batch.values.shape != (drawn, self.n) or batch.space != self.generator.path_space():
            raise ComputationError(
                f"generator '{self.generator.id}' returned shape {batch.values.shape} / space {batch.space}, "
                f"expected ({drawn}, {self.n}) / {self.generator.path_space()}"
            )
        return batch if drawn == rows else batch.select(0, rows)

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

    def _run_pool(self, plan, n_workers: int, n_examples: int, control: RunControl | None) -> list:
        """Chunk results in plan order, computed by worker processes."""
        # "spawn" is the safe choice inside a threaded server and behaves the same on every OS.
        pool = ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context("spawn"))
        finished = False
        try:
            futures = {pool.submit(_execute_chunk, self, blocks, n_examples): i for i, (_, blocks) in enumerate(plan)}
            outputs: list = [None] * len(plan)
            pending = set(futures)
            while pending:
                if control is not None:
                    control.check()
                done, pending = wait(pending, timeout=None if control is None else _POLL_SECONDS,
                                     return_when=FIRST_COMPLETED)
                for future in done:
                    i = futures[future]
                    outputs[i] = future.result()
                    if control is not None:
                        control.advance(sum(rows for _, _, rows in plan[i][1]), self.trials)
            finished = True
            return outputs
        finally:
            # When stopping early: drop the queued chunks and do not wait for the running ones.
            pool.shutdown(wait=finished, cancel_futures=True)

    # ------------------------------------------------------------------ public API
    def trial(self, index: int, *, control: RunControl | None = None) -> TrialResult:
        """Regenerate trial ``index`` exactly as it occurred in ``run`` (no stored paths needed).

        Costs at most one logical block of sampling, independent of server settings.
        """
        if not 0 <= index < self.trials:
            raise ParameterError(f"trial index must be in [0, {self.trials - 1}]", [{"loc": ["index"], "message": "out of range"}])
        block, row = divmod(index, self.block_trials)
        with active(control):
            if control is not None:
                control.check()
            sub = self._draw(block, row + 1).select(row, row + 1)
            return self._extract(sub, self._apply(sub), 0, 1, index)[0]

    def run_range(self, start: int, stop: int) -> np.ndarray:
        """Y for trials ``start <= i < stop``; identical to ``run().y[start:stop]``.

        Lets a long experiment be re-run or checked piecewise without recomputing everything.
        """
        if not (isinstance(start, (int, np.integer)) and isinstance(stop, (int, np.integer))) or not 0 <= start < stop <= self.trials:
            raise ParameterError(
                f"trial range must satisfy 0 <= start < stop <= {self.trials}",
                [{"loc": ["range"], "message": "out of range"}],
            )
        bt = self.block_trials
        out = np.empty(stop - start, dtype=np.float64)
        for block in range(start // bt, (stop - 1) // bt + 1):
            first = block * bt
            lo, hi = max(start, first) - first, min(stop, first + bt) - first
            out[first + lo - start : first + hi - start] = self._apply(self._draw(block, hi).select(lo, hi))
        return out

    def run(self, *, n_examples: int = 5, max_convergence_points: int = 300,
            control: RunControl | None = None) -> ExperimentResult:
        """Run all trials.

        With a ``control`` the run stops with ``DeadlineExceededError`` / ``ExperimentCancelledError``
        (checked before each logical block and before the analysis) and returns nothing partial.
        """
        started = time.perf_counter()
        y = np.empty(self.trials, dtype=np.float64)
        examples: list[TrialResult] = []
        plan = list(self._chunk_plan())

        def consume(first: int, y_chunk: np.ndarray, chunk_examples: list[TrialResult]) -> None:
            y[first : first + y_chunk.size] = y_chunk
            examples.extend(chunk_examples)

        n_workers = min(self.workers, len(plan))
        with active(control):
            if n_workers <= 1:
                for first, blocks in plan:
                    consume(first, *_execute_chunk(self, blocks, n_examples, control))
            else:
                for (first, _), output in zip(plan, self._run_pool(plan, n_workers, n_examples, control)):
                    consume(first, *output)
            if control is not None:
                control.check()

        kind = self.statistic.output_kind(self.generator.path_space())
        return ExperimentResult(
            y=y,
            summary=summarize(y),  # from the final array in trial order: independent of any chunking
            histogram=build_histogram(y, kind),
            convergence=running_mean_curve(y, max_convergence_points),
            examples=tuple(examples[:n_examples]),
            output_kind=kind,
            chunk_size=self.chunk_size,
            elapsed_seconds=time.perf_counter() - started,
            rng_layout=self.rng_layout,
            block_trials=self.block_trials,
            block_elements=layout.BLOCK_ELEMENTS,
        )


def _execute_chunk(exp: Experiment, blocks: tuple[tuple[int, int, int], ...], n_examples: int,
                   control: RunControl | None = None):
    """Run whole blocks. Module-level so a process pool can call it; pure in (exp, blocks).

    ``control`` is only passed in-process: worker processes are stopped by their parent.
    """
    parts: list[np.ndarray] = []
    examples: list[TrialResult] = []
    for block, first, rows in blocks:
        if control is not None:
            control.check()
        batch = exp._draw(block, rows)
        y_block = exp._apply(batch)
        parts.append(y_block)
        take = min(rows, n_examples - first)
        if take > 0:
            examples.extend(exp._extract(batch, y_block, 0, take, first))
        if control is not None:
            control.advance(rows, exp.trials)
    return np.concatenate(parts), examples
