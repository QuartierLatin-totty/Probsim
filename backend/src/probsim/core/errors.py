"""Domain errors.

Every error that a caller can cause carries a stable machine-readable ``code`` and
an ``http_status`` so the web layer can translate it without knowing the domain.
"""
from __future__ import annotations

from typing import Any, Sequence


class ProbSimError(Exception):
    code = "error"
    http_status = 400

    def __init__(self, message: str, details: Sequence[dict[str, Any]] | None = None):
        super().__init__(message)
        self.message = message
        self.details: list[dict[str, Any]] = list(details or [])

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class MalformedRequestError(ProbSimError):
    code = "malformed_request"
    http_status = 400


class ParameterError(ProbSimError):
    """A parameter is missing, has the wrong type, or violates a constraint."""

    code = "invalid_parameters"
    http_status = 422

    def with_prefix(self, *prefix: str | int) -> "ParameterError":
        """Re-root error locations, used when a plugin validates a nested plugin."""
        if not self.details:
            return ParameterError(self.message, [{"loc": list(prefix), "message": self.message}])
        moved = [{**d, "loc": [*prefix, *d.get("loc", [])]} for d in self.details]
        return ParameterError(self.message, moved)


class UnknownPluginError(ProbSimError):
    code = "unknown_plugin"
    http_status = 422


class IncompatibleError(ProbSimError):
    """The generator's path space is not accepted by the statistic."""

    code = "incompatible_components"
    http_status = 422


class LimitExceededError(ProbSimError):
    code = "limit_exceeded"
    http_status = 422


class DeadlineExceededError(ProbSimError):
    """The run passed its deadline. 422 like ``limit_exceeded``: repeating the same request will not help."""

    code = "deadline_exceeded"
    http_status = 422


class ExperimentCancelledError(ProbSimError):
    code = "cancelled"
    http_status = 409


class ServerBusyError(ProbSimError):
    """The server cannot take this request now; unlike the other errors, retrying later will help."""

    code = "server_busy"
    http_status = 429

    def __init__(self, message: str, *, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after


class JobNotFoundError(ProbSimError):
    code = "job_not_found"
    http_status = 404


class JobExpiredError(ProbSimError):
    code = "job_expired"
    http_status = 410


class JobNotFinishedError(ProbSimError):
    code = "job_not_finished"
    http_status = 409


class ComputationError(ProbSimError):
    """A plugin misbehaved (wrong shape, non-finite output, ...). This is a server-side bug."""

    code = "computation_failed"
    http_status = 500
