"""Plugin discovery: built-ins first, then anything installed as a Python package.

Third-party packages advertise plugins through entry points (see README):

    [project.entry-points."probsim.generators"]
    random_walk = "probsim_extras:RandomWalk"
"""
from __future__ import annotations

from .builtin import load_builtin_plugins
from .registries import distributions, generators, statistics, theory  # noqa: F401

ENTRY_POINT_GROUPS = {
    "probsim.generators": generators,
    "probsim.statistics": statistics,
    "probsim.distributions": distributions,
}
# "probsim.theory" entry points are plain modules: importing them runs @theory.rule(...).


def load_all_plugins() -> None:
    import importlib.metadata

    load_builtin_plugins()
    for group, registry in ENTRY_POINT_GROUPS.items():
        registry.load_entry_points(group)
    for ep in importlib.metadata.entry_points(group="probsim.theory"):
        ep.load()
