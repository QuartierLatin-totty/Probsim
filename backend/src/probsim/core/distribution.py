"""The Distribution contract: a univariate law that the iid generator can sample from.

Keeping distributions as their own plugin kind means "add the Gamma distribution" never
touches the iid generator, and exact moments/densities travel with the sampler so the
theory layer can compare simulation against truth.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from .plugin import Plugin
from .types import ValueKind


class Distribution(Plugin, ABC):
    #: REAL for continuous laws, INTEGER for integer-valued (discrete) laws.
    kind: ClassVar[ValueKind]

    @abstractmethod
    def sample(self, rng: np.random.Generator, size: tuple[int, ...]) -> np.ndarray:
        """Draw i.i.d. values. Must return float64 for REAL and int64 for INTEGER."""

    @abstractmethod
    def mean(self) -> float:
        """E[X]; ``nan`` if it does not exist."""

    @abstractmethod
    def variance(self) -> float:
        """Var[X]; ``inf`` if infinite, ``nan`` if undefined."""

    @abstractmethod
    def excess_kurtosis(self) -> float:
        """E[(X-mu)^4]/sigma^4 - 3; ``nan`` if undefined."""

    @abstractmethod
    def density(self, x: np.ndarray) -> np.ndarray:
        """pdf if ``kind`` is REAL, pmf if INTEGER. Vectorised, zero outside the support."""

    @classmethod
    def _describe_extra(cls) -> dict[str, Any]:
        return {"kind": cls.kind.value}
