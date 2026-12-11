"""Value objects shared by every layer of the engine.

A *path space* says what a sample path is made of. It is the single piece of
information through which a Generator and a Statistic negotiate compatibility, so
neither has to know the other exists.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from .errors import ParameterError


class ValueKind(str, enum.Enum):
    REAL = "real"
    INTEGER = "integer"
    CATEGORICAL = "categorical"

    @property
    def is_numeric(self) -> bool:
        return self is not ValueKind.CATEGORICAL


@dataclass(frozen=True)
class PathSpace:
    """What each X_t is: a real, an integer, or one of a finite set of labelled states.

    Categorical paths are stored as integer codes; ``labels[code]`` is the state name.
    """

    kind: ValueKind
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.kind is ValueKind.CATEGORICAL:
            if not self.labels:
                raise ValueError("a categorical PathSpace needs labels")
            if len(set(self.labels)) != len(self.labels):
                raise ValueError("categorical labels must be unique")
        elif self.labels is not None:
            raise ValueError("a numeric PathSpace cannot carry labels")

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64 if self.kind is ValueKind.REAL else np.int64)

    def encode(self, label: str) -> int:
        if self.labels is None:
            raise ParameterError("path values are numeric, so there are no state labels")
        try:
            return self.labels.index(label)
        except ValueError:
            raise ParameterError(
                f"unknown state {label!r}; valid states are {list(self.labels)}"
            ) from None

    def to_dict(self) -> dict:
        return {"kind": self.kind.value, "labels": list(self.labels) if self.labels else None}


@dataclass(frozen=True)
class PathBatch:
    """A block of independent sample paths: ``values[i, t-1] = X_t`` in trial ``i``.

    Row ``i`` is one trial. The array is read-only so a Statistic cannot corrupt
    the paths that other consumers (examples, running statistics) still need.
    """

    values: np.ndarray
    space: PathSpace

    def __post_init__(self) -> None:
        v = np.asarray(self.values)
        if v.ndim != 2:
            raise ValueError(f"PathBatch needs a 2-D array (trials, n); got shape {v.shape}")
        want_float = self.space.kind is ValueKind.REAL
        if (v.dtype.kind == "f") != want_float or v.dtype.kind not in "fi":
            raise TypeError(f"{self.space.kind.value} paths need a {'float' if want_float else 'integer'} array, got {v.dtype}")
        v = v.astype(self.space.dtype, copy=False).view()
        v.flags.writeable = False
        object.__setattr__(self, "values", v)

    @property
    def n_trials(self) -> int:
        return self.values.shape[0]

    @property
    def length(self) -> int:
        return self.values.shape[1]

    def select(self, lo: int, hi: int) -> "PathBatch":
        """Rows ``lo:hi`` as a new batch (a view, no copy)."""
        return PathBatch(self.values[lo:hi], self.space)
