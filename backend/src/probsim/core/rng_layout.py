"""RNG layout: how trial numbers map to random streams.

This module is the single place that defines *which random numbers a trial gets*. Everything
that must stay reproducible (``Experiment.run``, ``Experiment.trial``, range re-runs, parallel
workers, the service's cache key and the API's ``spec`` / ``meta``) goes through it.

Layout ``pcg64-block-v2``
-------------------------
* Trials are grouped into **logical blocks** of ``B`` consecutive trials.
  ``B = max(1, BLOCK_ELEMENTS // generator.elements_per_trial(n))`` depends only on ``n`` and the
  generator, never on server settings, the number of workers or how work is scheduled.
* Trial ``i`` always lives in block ``i // B`` at row ``i % B``.
* Block ``b`` draws from its own stream
  ``Generator(PCG64(SeedSequence(entropy=seed, spawn_key=(b,))))``.
* A generator that declares ``rng_prefix_stable`` may be asked for only the first ``k`` rows of a
  block; any other generator is always asked for the whole block and the rows are sliced.

A change to **any** of: the bit generator, the seed construction, ``BLOCK_ELEMENTS``, the block
rule above, or the ``elements_per_trial`` of a built-in generator, must get a new layout id.

Reproducibility guarantee: the same (spec, seed, rng layout, generator/statistic versions) and the
same NumPy version give bit-identical results, whatever the ``chunk_elements``, worker count,
execution order or range partitioning. Results are *not* promised across NumPy versions (the
transformation of raw bits into normals, Poisson counts, ... may change) or across platforms.
See ``docs/reproducibility.md``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .errors import ParameterError

if TYPE_CHECKING:  # pragma: no cover
    from .generator import Generator

#: Identifier of the current layout (algorithm + seed construction + block rule + block budget).
RNG_LAYOUT = "pcg64-block-v2"
SUPPORTED_RNG_LAYOUTS: tuple[str, ...] = (RNG_LAYOUT,)

#: Element budget of one logical block. Part of the layout: changing it needs a new layout id.
#: 2,000,000 elements ~ 16 MB of float64; large enough that per-step Python overhead (Markov) is
#: amortised, small enough that regenerating one trial (``trace``) stays in the millisecond range.
BLOCK_ELEMENTS = 2_000_000


def check_rng_layout(value: object) -> str:
    """Return ``value`` if it names a supported layout, else raise ``ParameterError``."""
    if value not in SUPPORTED_RNG_LAYOUTS:
        raise ParameterError(
            f"unsupported rng_layout {value!r}; supported: {', '.join(SUPPORTED_RNG_LAYOUTS)}",
            [{"loc": ["rng_layout"], "message": f"must be one of {list(SUPPORTED_RNG_LAYOUTS)}"}],
        )
    return str(value)


def block_trials(elements_per_trial: int) -> int:
    """Trials per logical block for a generator that needs ``elements_per_trial`` per trial."""
    return max(1, BLOCK_ELEMENTS // max(1, int(elements_per_trial)))


def block_rng(seed: int, block: int) -> np.random.Generator:
    """The random stream of logical block ``block`` (PCG64 is named explicitly, never defaulted)."""
    seq = np.random.SeedSequence(entropy=int(seed), spawn_key=(int(block),))
    return np.random.Generator(np.random.PCG64(seq))


def check_prefix_stability(
    generator: "Generator", n: int, *, block: int = 64, prefixes: tuple[int, ...] = (1, 2, 7, 33, 63),
    seeds: tuple[int, ...] = (0, 1, 2),
) -> bool:
    """Is ``sample(n, k, rng)`` the first ``k`` rows of ``sample(n, block, rng)`` for the same stream?

    This is the property a generator promises by setting ``rng_prefix_stable = True``. Plugin
    authors should assert it in their tests before setting the flag; the default (``False``) is
    always safe, it only costs some extra sampling for partial blocks.
    """
    for seed in seeds:
        full = generator.sample(n, block, block_rng(seed, 0)).values
        for k in prefixes:
            if k >= block:
                continue
            part = generator.sample(n, k, block_rng(seed, 0)).values
            if not np.array_equal(full[:k], part):
                return False
    return True
