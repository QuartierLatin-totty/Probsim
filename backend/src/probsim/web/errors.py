"""One error envelope for the whole API: {"error": {"code", "message", "details"}}."""
from __future__ import annotations

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

from ..core.errors import ProbSimError, ServerBusyError


def _envelope(code: str, message: str, details=None):
    return {"error": {"code": code, "message": message, "details": details or []}}


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(ProbSimError)
    def _domain(exc: ProbSimError):
        if exc.http_status >= 500:
            app.logger.error("domain failure: %s", exc.message)
        headers = {"Retry-After": str(exc.retry_after)} if isinstance(exc, ServerBusyError) else {}
        return jsonify({"error": exc.to_dict()}), exc.http_status, headers

    @app.errorhandler(HTTPException)
    def _http(exc: HTTPException):
        return jsonify(_envelope("http_error", exc.description or exc.name)), exc.code

    @app.errorhandler(Exception)
    def _unexpected(exc: Exception):
        app.logger.exception("unhandled error")
        return jsonify(_envelope("internal_error", "unexpected server error")), 500
