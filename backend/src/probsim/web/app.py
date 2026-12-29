"""Flask application factory."""
from __future__ import annotations

import os
from typing import Any, Mapping

from flask import Flask

from ..builtin.generators import markov_kernel
from ..plugins import load_all_plugins
from ..registries import distributions, generators, statistics, theory
from ..service import ExperimentService, Limits
from ..service.slots import HeavySlots, configured_capacity, default_path
from ..service.time_model import current_coefficients
from .errors import register_error_handlers
from .routes import api


def create_app(config: Mapping[str, Any] | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(PROBSIM_LIMITS=Limits(), MAX_CONTENT_LENGTH=256 * 1024)
    if config:
        app.config.update(config)

    load_all_plugins()
    markov_kernel.warm_up()  # compile at start-up, not inside the first request
    current_coefficients()  # fail at start-up on a bad PROBSIM_TIME_COEFFICIENTS file
    limits = app.config["PROBSIM_LIMITS"]
    slots = None
    if limits.heavy_seconds is not None:
        path = app.config.get("PROBSIM_SLOTS_DB") or os.environ.get("PROBSIM_SLOTS_DB") or default_path()
        # The lease outlives the longest run the deadline allows, so it only expires for a dead process.
        capacity = configured_capacity() if limits.heavy_slots is None else limits.heavy_slots
        slots = HeavySlots(path, capacity, (limits.deadline_seconds or 300) + 15)
    app.extensions["probsim.service"] = ExperimentService(
        generators, statistics, distributions, theory, limits=limits, slots=slots
    )
    app.register_blueprint(api, url_prefix="/api/v1")
    register_error_handlers(app)
    return app
