"""Built-in plugins. Importing a module registers its classes (idempotent)."""


def load_builtin_plugins() -> None:
    from . import distributions, theory  # noqa: F401
    from .generators import iid, markov, without_replacement  # noqa: F401
    from .statistics import basic  # noqa: F401
