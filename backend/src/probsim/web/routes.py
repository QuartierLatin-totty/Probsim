"""Versioned JSON API. Every handler is: parse -> service call -> jsonify."""
from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request, url_for

from ..core.errors import MalformedRequestError
from ..service import ExperimentRequest, ExperimentService
from ..service.jobs import JobManager

api = Blueprint("api", __name__)


def _service() -> ExperimentService:
    return current_app.extensions["probsim.service"]


def _body():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise MalformedRequestError("request body must be a JSON object (Content-Type: application/json)")
    return payload


@api.get("/health")
def health():
    from .. import __version__

    return jsonify({"status": "ok", "version": __version__})


@api.get("/catalog")
def catalog():
    return jsonify(_service().catalog())


@api.get("/generators")
def generators():
    return jsonify(_service().generators.catalog())


@api.get("/statistics")
def statistics():
    return jsonify(_service().statistics.catalog())


@api.get("/distributions")
def distributions():
    return jsonify(_service().distributions.catalog())


@api.post("/experiments/validate")
def validate():
    """Cheap pre-flight check used while the user edits the form (no sampling happens)."""
    return jsonify(_service().validate(ExperimentRequest.from_json(_body())))


@api.post("/experiments")
def run_experiment():
    return jsonify(_service().run(ExperimentRequest.from_json(_body())))


@api.post("/experiments/trace")
def trace_trial():
    req = ExperimentRequest.from_json(_body(), require_seed=True, allow_index=True)
    return jsonify(_service().trace(req))


# ------------------------------------------------------------------------ asynchronous jobs
def _jobs() -> JobManager:
    return current_app.extensions["probsim.jobs"]


@api.post("/jobs")
def submit_job():
    job = _jobs().submit(ExperimentRequest.from_json(_body()))
    return jsonify(job), 202, {"Location": url_for("api.job_status", job_id=job["id"])}


@api.get("/jobs/<job_id>")
def job_status(job_id: str):
    return jsonify(_jobs().status(job_id))


@api.get("/jobs/<job_id>/result")
def job_result(job_id: str):
    result, error, status = _jobs().store.result(job_id)
    if error is not None:
        return jsonify({"error": error}), status
    return current_app.response_class(result, mimetype="application/json")


@api.delete("/jobs/<job_id>")
def cancel_job(job_id: str):
    job = _jobs().store.cancel(job_id)
    return jsonify(job), 202 if job["status"] == "running" else 200
