"""Application service: turns an API request into an Experiment run and a JSON-safe payload.

Everything here is framework-free, so the same ``ExperimentService.run`` can be called from a
Flask route, a Celery/RQ worker, or a notebook.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any, Mapping

import numpy as np

from .. import __version__
from ..core.analysis import downsample_indices
from ..core.control import RunControl
from ..core.errors import DeadlineExceededError, LimitExceededError, MalformedRequestError, ParameterError
from ..core.experiment import DEFAULT_CHUNK_ELEMENTS, Experiment
from ..core.params import ComponentRef
from ..core.plugin import Registry
from ..core.results import ContinuousHistogram, ExperimentResult, TrialResult
from ..core.rng_layout import RNG_LAYOUT, SUPPORTED_RNG_LAYOUTS
from ..core.theory import TheoreticalLaw, TheoryRegistry
from .slots import HeavySlots
from .time_model import estimate_seconds

MAX_SEED = 2**53 - 1  # largest integer JavaScript can represent exactly

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------ limits
@dataclass(frozen=True)
class Limits:
    """Admission control. Enforced here, not in the domain, because it is server policy."""

    max_trials: int = 2_000_000
    max_path_length: int = 1_000_000
    #: Admission: an experiment predicted (``time_model``) to take longer than this is rejected before
    #: it starts (``None`` = no check). Below the deadline, because the prediction is rough.
    max_seconds: float | None = 20.0
    max_examples: int = 20
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS  # scheduling granularity only; never changes results
    workers: int = 1  # worker processes per experiment; never changes results
    cache_entries: int = 64
    #: Seconds one run or trace may take before it is stopped (``None`` = no limit). Keep it below the
    #: web server's request timeout (gunicorn: 30 s) so the client gets a JSON error, not a dead worker.
    deadline_seconds: float | None = 25.0
    #: A run predicted to take longer than this is "heavy" and must hold a slot (``None`` = no limit).
    heavy_seconds: float | None = 2.0
    #: How many heavy runs may execute at once, over all worker processes (``None`` = CPUs - 1, at least 1).
    heavy_slots: int | None = None
    #: Asynchronous jobs: how long a finished one stays readable, and how many may wait.
    job_ttl_seconds: float = 3600.0
    max_queued_jobs: int = 20

    def to_dict(self) -> dict[str, int]:
        return {k: getattr(self, k) for k in ("max_trials", "max_path_length", "max_seconds", "max_examples")}


# ------------------------------------------------------------------------ request
@dataclass(frozen=True)
class ExperimentRequest:
    generator: ComponentRef
    statistic: ComponentRef
    n: int
    trials: int
    seed: int | None = None
    examples: int = 5
    index: int | None = None  # only for trace requests
    #: RNG layout the result must be computed under; None = the server's current layout.
    rng_layout: str | None = None

    @classmethod
    def from_json(cls, raw: Any, *, require_seed: bool = False, allow_index: bool = False) -> "ExperimentRequest":
        if not isinstance(raw, Mapping):
            raise MalformedRequestError("request body must be a JSON object")
        allowed = {"generator", "statistic", "n", "trials", "seed", "examples", "rng_layout"} | ({"index"} if allow_index else set())
        errors = [{"loc": [k], "message": "unknown field"} for k in sorted(set(raw) - allowed)]

        def integer(name: str, default: Any, lo: int, hi: int | None = None) -> Any:
            v = raw.get(name, default)
            if v is None and default is None:
                return None
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
                errors.append({"loc": [name], "message": f"must be an integer in [{lo}, {hi if hi is not None else 'inf'}]"})
                return default
            return v

        refs = {}
        for name in ("generator", "statistic"):
            try:
                refs[name] = ComponentRef.from_json(raw.get(name), [name])
            except Exception as exc:  # _FieldError from params
                errors.append({"loc": getattr(exc, "loc", [name]), "message": getattr(exc, "message", str(exc))})
        n = integer("n", None, 1) if "n" in raw else errors.append({"loc": ["n"], "message": "required"})
        trials = integer("trials", None, 1) if "trials" in raw else errors.append({"loc": ["trials"], "message": "required"})
        seed = integer("seed", None, 0, MAX_SEED)
        if require_seed and seed is None:
            errors.append({"loc": ["seed"], "message": "required"})
        examples = integer("examples", 5, 0, 1000)
        index = integer("index", None, 0) if allow_index else None
        if allow_index and index is None and not any(e["loc"] == ["index"] for e in errors):
            errors.append({"loc": ["index"], "message": "required"})
        rng_layout = raw.get("rng_layout")
        if rng_layout is not None and rng_layout not in SUPPORTED_RNG_LAYOUTS:
            errors.append({"loc": ["rng_layout"], "message": f"unsupported; supported: {list(SUPPORTED_RNG_LAYOUTS)}"})
            rng_layout = None
        if errors:
            raise ParameterError("Invalid request", errors)
        return cls(refs["generator"], refs["statistic"], n, trials, seed, examples, index, rng_layout)

    def canonical(self, seed: int) -> str:
        """Stable string identifying the computation: same string => same result."""
        return json.dumps(
            {"g": self.generator.to_dict(), "s": self.statistic.to_dict(), "n": self.n,
             "t": self.trials, "seed": seed, "ex": self.examples, "v": __version__,
             "rng": self.rng_layout or RNG_LAYOUT},
            sort_keys=True, separators=(",", ":"),
        )


# ---------------------------------------------------------------------- JSON safety
def to_jsonable(o: Any) -> Any:
    """Recursively convert results to strict JSON. NaN/Infinity become null (they are not valid JSON)."""
    if is_dataclass(o) and not isinstance(o, type):
        return {f.name: to_jsonable(getattr(o, f.name)) for f in fields(o)}
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, np.generic):
        return to_jsonable(o.item())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, Mapping):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    return o


def _trial_payload(t: TrialResult, max_points: int = 500) -> dict[str, Any]:
    idx = downsample_indices(len(t.path), max_points)
    return {
        "index": t.index,
        "y": t.y,
        "t": idx + 1,
        "path": t.path[idx],
        "running": None if t.running is None else t.running[idx],
    }


def _theory_payload(law: TheoreticalLaw | None, result: ExperimentResult) -> dict[str, Any] | None:
    if law is None:
        return None
    hist, summ = result.histogram, result.summary
    at = None
    if law.density is not None and (law.density_kind == "pdf") == isinstance(hist, ContinuousHistogram):
        at = law.density(hist.positions)
    z = None
    if law.mean is not None and math.isfinite(summ.mcse) and summ.mcse > 0:
        z = (summ.mean - law.mean) / summ.mcse
    elif law.mean is not None and summ.variance == 0:
        z = 0.0 if abs(summ.mean - law.mean) < 1e-9 else None
    return {
        "description": law.description, "mean": law.mean, "variance": law.variance,
        "density_kind": law.density_kind, "exact": law.exact, "at": at,
        "z_mean": z, "notes": law.notes,
    }


# --------------------------------------------------------------------------- cache
class _LRU:
    def __init__(self, capacity: int):
        self._cap, self._data, self._lock = capacity, OrderedDict(), threading.Lock()

    def get(self, key: str):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
        return None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._cap:
                self._data.popitem(last=False)


# -------------------------------------------------------------------------- service
class ExperimentService:
    def __init__(self, generators: Registry, statistics: Registry, distributions: Registry,
                 theory: TheoryRegistry, limits: Limits | None = None, slots: HeavySlots | None = None):
        self.generators, self.statistics, self.distributions = generators, statistics, distributions
        self.theory = theory
        self.limits = limits or Limits()
        self.slots = slots  # None (scripts, notebooks): no limit on concurrent runs
        self._cache = _LRU(self.limits.cache_entries)

    def catalog(self) -> dict[str, Any]:
        return {
            "generators": self.generators.catalog(),
            "statistics": self.statistics.catalog(),
            "distributions": self.distributions.catalog(),
            "limits": self.limits.to_dict(),
        }

    def build(self, req: ExperimentRequest, seed: int, *, examples: int | None = None) -> Experiment:
        """``examples`` overrides the request's number of example paths in the run-time prediction."""
        lim = self.limits
        if req.trials > lim.max_trials:
            raise LimitExceededError(f"trials may be at most {lim.max_trials:,}", [{"loc": ["trials"], "message": f"max {lim.max_trials}"}])
        if req.n > lim.max_path_length:
            raise LimitExceededError(f"n may be at most {lim.max_path_length:,}", [{"loc": ["n"], "message": f"max {lim.max_path_length}"}])
        generator = self.generators.create(req.generator)
        statistic = self.statistics.create(req.statistic)
        experiment = Experiment(generator, statistic, req.n, req.trials, seed, chunk_elements=lim.chunk_elements,
                                workers=lim.workers, rng_layout=req.rng_layout or RNG_LAYOUT)
        if lim.max_seconds is not None:  # after Experiment(): only valid combinations are estimated
            predicted = self.predict_seconds(experiment, req, examples)
            if predicted > lim.max_seconds:
                raise LimitExceededError(
                    f"this experiment is predicted to take about {predicted:.0f} s; the limit is "
                    f"{lim.max_seconds:g} s. Reduce n or trials.",
                    [{"loc": ["trials"], "message": "reduce n or trials"}],
                )
        return experiment

    def predict_seconds(self, experiment: Experiment, req: ExperimentRequest, examples: int | None = None) -> float:
        return estimate_seconds(experiment.generator, experiment.statistic, req.n, req.trials,
                                min(req.examples if examples is None else examples, self.limits.max_examples))

    def validate(self, req: ExperimentRequest) -> dict[str, Any]:
        exp = self.build(req, 0)
        space = exp.generator.path_space()
        predicted = self.predict_seconds(exp, req)
        heavy = self.limits.heavy_seconds is not None and predicted > self.limits.heavy_seconds
        return to_jsonable({
            "ok": True,
            "path_space": space.to_dict(),
            "output": {"kind": exp.statistic.output_kind(space)},
            "has_theory": self.theory.lookup(exp.generator, exp.statistic, req.n) is not None,
            "predicted_seconds": round(predicted, 3),
            "use_job": heavy,  # the UI runs heavy experiments as jobs (progress, cancel)
        })

    def run(self, req: ExperimentRequest) -> dict[str, Any]:
        seed = req.seed if req.seed is not None else secrets.randbits(52)
        key = hashlib.sha256(req.canonical(seed).encode()).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        control = RunControl(self.limits.deadline_seconds)
        exp = self.build(req, seed)
        with self._heavy_slot(exp, req):
            payload = self._compute(exp, req, seed, control)
        self._cache.put(key, payload)
        return payload

    def compute(self, req: ExperimentRequest, seed: int, control: RunControl) -> dict[str, Any]:
        """Run without cache or slot (the job runner holds its own slot)."""
        return self._compute(self.build(req, seed), req, seed, control)

    def _heavy_slot(self, exp: Experiment, req: ExperimentRequest):
        """A slot for a heavy run (raises ``ServerBusyError`` if none is free), else a no-op."""
        if self.slots is None or self.limits.heavy_seconds is None:
            return contextlib.nullcontext()
        predicted = self.predict_seconds(exp, req)
        if predicted <= self.limits.heavy_seconds:
            return contextlib.nullcontext()
        return self.slots.hold(predicted)

    def _compute(self, exp: Experiment, req: ExperimentRequest, seed: int, control: RunControl) -> dict[str, Any]:
        examples = min(req.examples, self.limits.max_examples)
        try:
            res = exp.run(n_examples=examples, control=control)
        except DeadlineExceededError:
            log.warning("experiment stopped at the %ss deadline: generator=%s statistic=%s n=%d trials=%d",
                        control.timeout, req.generator.id, req.statistic.id, req.n, req.trials)
            raise
        law = self.theory.lookup(exp.generator, exp.statistic, req.n)
        space = exp.generator.path_space()
        payload = to_jsonable({
            "spec": {"generator": req.generator.to_dict(), "statistic": req.statistic.to_dict(),
                     "n": req.n, "trials": req.trials, "seed": seed, "examples": examples,
                     "rng_layout": res.rng_layout},
            "path_space": space.to_dict(),
            "output": {"kind": res.output_kind},
            "summary": {
                "count": res.summary.count, "mean": res.summary.mean, "variance": res.summary.variance,
                "std": res.summary.std, "mcse": res.summary.mcse, "ci95": list(res.summary.ci95),
                "min": res.summary.minimum, "max": res.summary.maximum, "quantiles": res.summary.quantiles,
                "wilson95": res.summary.proportion_ci,
            },
            "histogram": res.histogram,
            "convergence": res.convergence,
            "examples": [_trial_payload(t) for t in res.examples],
            "theory": _theory_payload(law, res),
            "meta": {
                "engine_version": __version__, "chunk_size": res.chunk_size,
                "rng_layout": res.rng_layout, "block_trials": res.block_trials, "block_elements": res.block_elements,
                "elapsed_seconds": round(res.elapsed_seconds, 4),
                "generator_version": exp.generator.version, "statistic_version": exp.statistic.version,
            },
        })
        return payload

    def trace(self, req: ExperimentRequest) -> dict[str, Any]:
        """Regenerate one trial of a finished experiment: 'show me the path behind this Y'."""
        assert req.seed is not None and req.index is not None
        control = RunControl(self.limits.deadline_seconds)
        # No example paths: whatever run was admitted, the trace of one of its trials is admitted too.
        exp = self.build(req, req.seed, examples=0)
        t = exp.trial(req.index, control=control)
        return to_jsonable({
            "path_space": exp.generator.path_space().to_dict(), "trial": _trial_payload(t),
            "meta": {"rng_layout": exp.rng_layout, "block_trials": exp.block_trials},
        })
