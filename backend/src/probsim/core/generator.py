"""The Generator contract.

A generator knows how to produce sample paths (X_1, ..., X_n) and nothing else.
It never sees a statistic. Sampling is *batch-first*: one call produces many
independent paths so implementations can vectorise across trials.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from .plugin import Plugin
from .types import PathBatch, PathSpace


class Generator(Plugin, ABC):
    @abstractmethod
    def path_space(self) -> PathSpace:
        """What the values of a path are. Constant for the lifetime of the instance."""

    @abstractmethod
    def sample(self, n: int, trials: int, rng: np.random.Generator) -> PathBatch:
        """Return ``trials`` independent paths of length ``n`` as a ``(trials, n)`` batch.

        Contract:
          * all randomness comes from ``rng`` (never global state) so runs are reproducible;
          * the result depends only on ``(n, trials, rng state)`` and the parameters, never on the
            number of worker processes, wall-clock time or the order of other calls;
          * rows are independent replicates of the same random path;
          * ``path_space()`` describes the returned values exactly.
        """

    def check_length(self, n: int) -> None:
        """Raise ``ParameterError`` if a path of length ``n`` is impossible (e.g. n > N)."""

    def work_per_trial(self, n: int) -> int:
        """Rough number of array elements touched per trial.

        Used for admission control (``work_per_trial * trials`` is compared with a server
        limit). It may be re-tuned freely; it does **not** influence the random-number layout
        (see ``elements_per_trial``).
        """
        return n

    # ------------------------------------------------------------------ RNG layout contract
    #: Promise that ``sample(n, k, rng)`` returns exactly the first ``k`` rows of
    #: ``sample(n, B, rng)`` for the same stream and any ``k <= B`` (rows are drawn one after
    #: another from the stream, so drawing fewer rows is a prefix). When true, partial blocks
    #: (last block, small experiments, ``trace``) only draw the rows they need; when false (the
    #: safe default) the whole block is drawn and sliced. Set it only if
    #: ``core.rng_layout.check_prefix_stability`` passes; generators that draw time-step by
    #: time-step across all trials (like a Markov chain) are *not* prefix stable.
    rng_prefix_stable: ClassVar[bool] = False

    def elements_per_trial(self, n: int) -> int:
        """Array elements held per trial. **Part of the RNG layout**: it fixes the logical block size.

        Defaults to ``work_per_trial`` so that a new generator is memory-safe without doing
        anything. Built-in generators return a frozen formula. Changing this for an existing
        generator changes which trials share a random stream, so it needs a new
        ``Plugin.version`` (the version is part of the result's identity).
        """
        return self.work_per_trial(n)
