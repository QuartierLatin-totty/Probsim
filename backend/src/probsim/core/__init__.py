"""Domain layer. Pure Python + NumPy: no Flask, no I/O, no global state."""
from .analysis import build_histogram, downsample_indices, running_mean_curve, summarize, wilson_interval
from .control import RunControl, checkpoint
from .distribution import Distribution
from .errors import (
    ComputationError,
    DeadlineExceededError,
    ExperimentCancelledError,
    IncompatibleError,
    JobExpiredError,
    JobNotFinishedError,
    JobNotFoundError,
    LimitExceededError,
    MalformedRequestError,
    ParameterError,
    ProbSimError,
    ServerBusyError,
    UnknownPluginError,
)
from .experiment import Experiment
from .generator import Generator
from .params import ComponentRef, NoParams, Params, param
from .plugin import Plugin, Preset, Registry
from .rng_layout import BLOCK_ELEMENTS, RNG_LAYOUT, SUPPORTED_RNG_LAYOUTS, check_prefix_stability
from .results import ExperimentResult, RunningMoments, TrialResult, YSummary
from .statistic import Statistic
from .theory import TheoreticalLaw, TheoryRegistry
from .types import PathBatch, PathSpace, ValueKind

__all__ = [n for n in dir() if not n.startswith("_")]
