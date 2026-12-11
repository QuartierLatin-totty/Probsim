"""Optional closed-form results for a (generator, statistic) pair.

Generators and statistics must stay ignorant of each other, but "the mean of n Normals is
Normal" is knowledge about a *pair*. It therefore lives here, in an explicit registry of
rules that anyone (including third-party plugins) can extend. If no rule matches, the UI
simply shows the Monte Carlo estimate with its error bars -- which is the honest answer.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .generator import Generator
from .statistic import Statistic

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TheoreticalLaw:
    """What theory says about Y. Every field except ``description`` is optional."""

    description: str
    mean: float | None = None
    variance: float | None = None
    #: pdf (continuous Y) or pmf (integer-valued Y), vectorised.
    density: Callable[[np.ndarray], np.ndarray] | None = None
    density_kind: Literal["pdf", "pmf"] = "pdf"
    #: False when ``density`` is an approximation (e.g. the CLT normal curve).
    exact: bool = True
    notes: str = ""


Rule = Callable[[Generator, Statistic, int], "TheoreticalLaw | None"]


class TheoryRegistry:
    def __init__(self) -> None:
        self._rules: dict[tuple[str, str], Rule] = {}

    def rule(self, generator_id: str, statistic_id: str) -> Callable[[Rule], Rule]:
        """Decorator: ``@theory.rule("iid", "mean")``."""

        def deco(fn: Rule) -> Rule:
            key = (generator_id, statistic_id)
            if key in self._rules and self._rules[key] is not fn:
                raise ValueError(f"a theory rule for {key} is already registered")
            self._rules[key] = fn
            return fn

        return deco

    def lookup(self, generator: Generator, statistic: Statistic, n: int) -> TheoreticalLaw | None:
        rule = self._rules.get((generator.id, statistic.id))
        if rule is None:
            return None
        try:
            return rule(generator, statistic, n)
        except Exception:  # a buggy rule must never fail an otherwise valid experiment
            log.exception("theory rule for (%s, %s) failed", generator.id, statistic.id)
            return None

    def __len__(self) -> int:
        return len(self._rules)
