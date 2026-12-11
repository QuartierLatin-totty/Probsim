"""Plugin infrastructure shared by generators, statistics and distributions.

A plugin is a class with a stable ``id``, human-readable metadata and a ``Params``
dataclass. A ``Registry`` maps ids to classes, validates parameters, and publishes a
catalog (including JSON Schema) that the frontend uses to build its forms.
"""
from __future__ import annotations

import importlib.metadata
import logging
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, Iterator, Mapping, TypeVar

from .errors import UnknownPluginError
from .params import ComponentRef, NoParams, Params

log = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


@dataclass(frozen=True)
class Preset:
    """A named, ready-made parameter set shown in the UI (e.g. "Fair die")."""

    label: str
    params: Mapping[str, Any]


class Plugin:
    """Base class of everything that can be registered."""

    id: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    #: Bump when the *sampling/computation algorithm* changes. Stored with results so a
    #: (seed, spec) pair can be recognised as reproducible only against the same version.
    version: ClassVar[str] = "1"
    Params: ClassVar[type[Params]] = NoParams
    presets: ClassVar[tuple[Preset, ...]] = ()

    def __init__(self, params: Params):
        self.params = params

    @classmethod
    def _describe_extra(cls) -> dict[str, Any]:
        return {}

    @classmethod
    def describe(cls) -> dict[str, Any]:
        return {
            "id": cls.id,
            "display_name": cls.display_name,
            "description": cls.description,
            "version": cls.version,
            "params_schema": cls.Params.json_schema(),
            "presets": [{"label": p.label, "params": dict(p.params)} for p in cls.presets],
            **cls._describe_extra(),
        }


P = TypeVar("P", bound=Plugin)


class Registry(Generic[P]):
    def __init__(self, kind: str):
        self.kind = kind
        self._plugins: dict[str, type[P]] = {}

    # -- registration ------------------------------------------------------------
    def register(self, cls: type[P]) -> type[P]:
        """Usable as a class decorator."""
        for attr in ("id", "display_name", "description"):
            if not isinstance(getattr(cls, attr, None), str):
                raise TypeError(f"{cls.__name__} must define a string class attribute '{attr}'")
        if not _ID_RE.match(cls.id):
            raise ValueError(f"invalid {self.kind} id {cls.id!r}: use lowercase letters, digits, underscores")
        if not (isinstance(cls.Params, type) and issubclass(cls.Params, Params)):
            raise TypeError(f"{cls.__name__}.Params must subclass Params")
        existing = self._plugins.get(cls.id)
        if existing is not None and existing is not cls:
            raise ValueError(f"{self.kind} id {cls.id!r} is already registered by {existing.__module__}.{existing.__name__}")
        self._plugins[cls.id] = cls
        return cls

    def load_entry_points(self, group: str) -> list[str]:
        """Discover third-party plugins installed as Python packages.

        An entry point may point at a plugin class (registered here) or at a module
        (importing it runs its ``@register`` decorators).
        """
        loaded: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            try:
                obj = ep.load()
                if isinstance(obj, type) and issubclass(obj, Plugin):
                    self.register(obj)
                loaded.append(ep.name)
            except Exception:  # a broken plugin must not take the platform down
                log.exception("failed to load %s plugin %r from entry point group %r", self.kind, ep.name, group)
        return loaded

    # -- lookup ------------------------------------------------------------------
    def get(self, plugin_id: str) -> type[P]:
        try:
            return self._plugins[plugin_id]
        except KeyError:
            raise UnknownPluginError(
                f"unknown {self.kind} {plugin_id!r}; available: {sorted(self._plugins)}"
            ) from None

    def create(self, ref: ComponentRef) -> P:
        cls = self.get(ref.id)
        params = cls.Params.parse(ref.params)
        return cls(params)

    def catalog(self) -> list[dict[str, Any]]:
        return [cls.describe() for cls in self._plugins.values()]

    def __contains__(self, plugin_id: object) -> bool:
        return plugin_id in self._plugins

    def __iter__(self) -> Iterator[type[P]]:
        return iter(self._plugins.values())

    def __len__(self) -> int:
        return len(self._plugins)
