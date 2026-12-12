"""The Statistic contract.

A statistic maps a sample path to one number: Y = f(X_1, ..., X_n). It never sees a
generator. It declares which kinds of paths it accepts, and the engine checks that
declaration against the generator's ``PathSpace`` before running anything.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from .errors import IncompatibleError
from .plugin import Plugin
from .types import PathBatch, PathSpace, ValueKind


class Statistic(Plugin, ABC):
    #: Path kinds this statistic is mathematically meaningful for.
    requires: ClassVar[frozenset[ValueKind]] = frozenset({ValueKind.REAL, ValueKind.INTEGER})
    #: True if ``running`` is implemented (enables "watch f(X_1..X_k) settle down as k grows").
    supports_running: ClassVar[bool] = False

    def output_kind(self, space: PathSpace) -> ValueKind:
        """Kind of Y (REAL or INTEGER). Decides how the histogram is drawn."""
        return ValueKind.REAL

    def check_compatible(self, space: PathSpace) -> None:
        if space.kind not in self.requires:
            accepted = ", ".join(sorted(k.value for k in self.requires))
            raise IncompatibleError(
                f"statistic '{self.id}' needs {accepted} paths but the generator produces {space.kind.value} paths"
            )

    def check_length(self, n: int) -> None:
        """Raise ``ParameterError`` if the statistic is undefined for paths of length ``n``."""

    @abstractmethod
    def compute(self, batch: PathBatch) -> np.ndarray:
        """Return ``Y`` as a float64 array of shape ``(batch.n_trials,)``.

        Contract: **row-wise**. Y[i] may depend only on ``batch.values[i]`` -- never on
        other trials -- because the engine chunks trials and re-computes single rows.
        It must also be **bit-for-bit independent of how many rows the batch has**: computing
        a block at once, a sub-range, or a single row (``Experiment.trial``) must give the
        identical float. Use per-row reductions (``axis=1``); do not normalise across rows or
        use algorithms whose rounding depends on the batch shape.
        """

    def running(self, batch: PathBatch) -> np.ndarray:
        """Optional: ``out[i, k-1] = f(X_1..X_k)`` for trial ``i``, shape ``(trials, n)``.

        Entries where f is undefined (e.g. variance with k=1) are ``nan``.
        """
        raise NotImplementedError

    @classmethod
    def _describe_extra(cls) -> dict[str, Any]:
        return {
            "requires": sorted(k.value for k in cls.requires),
            "supports_running": cls.supports_running,
        }
