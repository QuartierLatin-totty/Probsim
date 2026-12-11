"""Default, process-wide registries. Built-ins and third-party plugins register here.

The application service receives registries by injection, so tests can build isolated ones.
"""
from __future__ import annotations

from .core.distribution import Distribution
from .core.generator import Generator
from .core.plugin import Registry
from .core.statistic import Statistic
from .core.theory import TheoryRegistry

generators: Registry[Generator] = Registry("generator")
statistics: Registry[Statistic] = Registry("statistic")
distributions: Registry[Distribution] = Registry("distribution")
theory = TheoryRegistry()
