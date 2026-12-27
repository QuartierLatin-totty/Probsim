"""Flask application factory."""
from __future__ import annotations

from typing import Any, Mapping

from flask import Flask

from ..builtin.generators import markov_kernel
from ..plugins import load_all_plugins
from ..registries import distributions, generators, statistics, theory
from ..service import ExperimentService, Limits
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
    app.extensions["probsim.service"] = ExperimentService(
        generators, statistics, distributions, theory, limits=app.config["PROBSIM_LIMITS"]
    )
    app.register_blueprint(api, url_prefix="/api/v1")
    register_error_handlers(app)
    return app
