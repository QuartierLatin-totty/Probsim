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
          * rows are independent replicates of the same random path;
          * ``path_space()`` describes the returned values exactly.
        """

    def check_length(self, n: int) -> None:
        """Raise ``ParameterError`` if a path of length ``n`` is impossible (e.g. n > N)."""

    def work_per_trial(self, n: int) -> int:
        """Rough number of array elements touched per trial.

        Used for two purposes: sizing chunks so memory stays bounded, and admission
        control (``work_per_trial * trials`` is compared with a server limit).
        """
        return n
