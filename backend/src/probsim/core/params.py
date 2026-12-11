"""A small declarative parameter layer (stdlib only).

Plugins declare their parameters as a frozen dataclass::

    @dataclass(frozen=True)
    class Params(PluginParams):
        sigma: float = param(1.0, gt=0, description="Standard deviation")

and get, for free:

* ``Params.parse(raw_json_dict)``  -> validated, coerced instance (or ``ParameterError``)
* ``Params.json_schema()``         -> JSON Schema the React UI uses to render a form

The surface is deliberately tiny so it can be swapped for pydantic v2 later without
touching the domain: only ``parse``, ``json_schema`` and ``check`` are used elsewhere.
"""
from __future__ import annotations

import dataclasses
import math
import types
import typing
from dataclasses import dataclass, field, fields
from typing import Any, Literal, Mapping, get_args, get_origin

from .errors import ParameterError

_MISSING = dataclasses.MISSING


def param(
    default: Any = _MISSING,
    *,
    default_factory: Any = _MISSING,
    description: str = "",
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
    min_items: int | None = None,
    max_items: int | None = None,
    plugin_kind: str | None = None,
):
    """Declare a parameter with optional constraints and UI hints."""
    meta = {
        k: v
        for k, v in dict(
            description=description, gt=gt, ge=ge, lt=lt, le=le,
            min_items=min_items, max_items=max_items, plugin_kind=plugin_kind,
        ).items()
        if v is not None and v != ""
    }
    kwargs: dict[str, Any] = {"metadata": meta}
    if default is not _MISSING:
        kwargs["default"] = default
    if default_factory is not _MISSING:
        kwargs["default_factory"] = default_factory
    return field(**kwargs)


@dataclass(frozen=True)
class ComponentRef:
    """Reference to a plugin: ``{"id": "normal", "params": {...}}``."""

    id: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, raw: Any, path: list[str | int] | None = None) -> "ComponentRef":
        if not isinstance(raw, Mapping):
            raise _FieldError(path or [], 'expected an object like {"id": ..., "params": {...}}')
        extra = set(raw) - {"id", "params"}
        if extra:
            raise _FieldError(path or [], f"unknown keys {sorted(extra)}")
        if not isinstance(raw.get("id"), str) or not raw["id"]:
            raise _FieldError([*(path or []), "id"], "must be a non-empty string")
        params = raw.get("params", {})
        if not isinstance(params, Mapping):
            raise _FieldError([*(path or []), "params"], "must be an object")
        return cls(id=raw["id"], params=dict(params))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "params": dict(self.params)}


class _FieldError(Exception):
    def __init__(self, loc: list[str | int], message: str):
        super().__init__(message)
        self.loc = loc
        self.message = message


# --------------------------------------------------------------------------- coercion
def _is_union(tp: Any) -> bool:
    return get_origin(tp) in (typing.Union, types.UnionType)


def _coerce(value: Any, tp: Any, meta: Mapping[str, Any], loc: list[str | int]) -> Any:
    if tp is Any:
        return value

    if _is_union(tp):
        args = get_args(tp)
        non_null = [a for a in args if a is not type(None)]
        if value is None:
            if len(non_null) < len(args):
                return None
            raise _FieldError(loc, "must not be null")
        if len(non_null) != 1:
            raise TypeError(f"unsupported union type {tp!r}")  # developer error
        return _coerce(value, non_null[0], meta, loc)

    origin = get_origin(tp)

    if origin is Literal:
        choices = get_args(tp)
        if any(value == c and type(value) is type(c) for c in choices):
            return value
        raise _FieldError(loc, f"must be one of {list(choices)}")

    if tp is bool:
        if isinstance(value, bool):
            return value
        raise _FieldError(loc, "must be true or false")

    if tp is int:
        if isinstance(value, bool):
            raise _FieldError(loc, "must be an integer")
        if isinstance(value, int):
            out = value
        elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
            out = int(value)
        else:
            raise _FieldError(loc, "must be an integer")
        return _check_bounds(out, meta, loc)

    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _FieldError(loc, "must be a number")
        out = float(value)
        if not math.isfinite(out):
            raise _FieldError(loc, "must be finite")
        return _check_bounds(out, meta, loc)

    if tp is str:
        if isinstance(value, str):
            return value
        raise _FieldError(loc, "must be a string")

    if tp is ComponentRef:
        return ComponentRef.from_json(value, loc)

    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise _FieldError(loc, "must be a list")
        n = len(value)
        if "min_items" in meta and n < meta["min_items"]:
            raise _FieldError(loc, f"needs at least {meta['min_items']} items")
        if "max_items" in meta and n > meta["max_items"]:
            raise _FieldError(loc, f"allows at most {meta['max_items']} items")
        (item_tp,) = get_args(tp)
        return [_coerce(v, item_tp, {}, [*loc, i]) for i, v in enumerate(value)]

    if origin is dict:
        if not isinstance(value, Mapping):
            raise _FieldError(loc, "must be an object")
        key_tp, val_tp = get_args(tp)
        if key_tp is not str:
            raise TypeError("only str keys are supported")
        if "max_items" in meta and len(value) > meta["max_items"]:
            raise _FieldError(loc, f"allows at most {meta['max_items']} entries")
        return {str(k): _coerce(v, val_tp, {}, [*loc, str(k)]) for k, v in value.items()}

    raise TypeError(f"unsupported parameter type {tp!r}")  # developer error


def _check_bounds(x: float, meta: Mapping[str, Any], loc: list[str | int]):
    if "gt" in meta and not x > meta["gt"]:
        raise _FieldError(loc, f"must be > {meta['gt']}")
    if "ge" in meta and not x >= meta["ge"]:
        raise _FieldError(loc, f"must be >= {meta['ge']}")
    if "lt" in meta and not x < meta["lt"]:
        raise _FieldError(loc, f"must be < {meta['lt']}")
    if "le" in meta and not x <= meta["le"]:
        raise _FieldError(loc, f"must be <= {meta['le']}")
    return x


# --------------------------------------------------------------------------- schema
def _schema_for(tp: Any) -> dict[str, Any]:
    if _is_union(tp):
        non_null = [a for a in get_args(tp) if a is not type(None)]
        schema = _schema_for(non_null[0])
        if len(non_null) < len(get_args(tp)):
            schema = {**schema, "nullable": True}
        return schema
    origin = get_origin(tp)
    if origin is Literal:
        choices = list(get_args(tp))
        kind = "integer" if all(isinstance(c, int) and not isinstance(c, bool) for c in choices) else "string"
        return {"type": kind, "enum": choices}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    if tp is str:
        return {"type": "string"}
    if tp is ComponentRef:
        return {
            "type": "object",
            "properties": {"id": {"type": "string"}, "params": {"type": "object"}},
            "required": ["id"],
        }
    if origin is list:
        return {"type": "array", "items": _schema_for(get_args(tp)[0])}
    if origin is dict:
        return {"type": "object", "additionalProperties": _schema_for(get_args(tp)[1])}
    return {}


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    return value


_SCHEMA_KEYS = {
    "gt": "exclusiveMinimum", "ge": "minimum", "lt": "exclusiveMaximum", "le": "maximum",
    "min_items": "minItems", "max_items": "maxItems", "description": "description",
    "plugin_kind": "x-plugin-kind",
}


# --------------------------------------------------------------------------- base class
@dataclass(frozen=True)
class Params:
    """Base class for plugin parameters. Subclass with ``@dataclass(frozen=True)``."""

    def check(self) -> None:
        """Cross-field validation hook. Raise ``ValueError`` with a helpful message."""

    @classmethod
    def parse(cls, raw: Mapping[str, Any] | None) -> "Params":
        raw = {} if raw is None else raw
        if not isinstance(raw, Mapping):
            raise ParameterError("parameters must be an object")
        hints = typing.get_type_hints(cls)
        errors: list[dict[str, Any]] = []
        known = {f.name for f in fields(cls)}
        for name in sorted(set(raw) - known):
            errors.append({"loc": [name], "message": "unknown parameter"})

        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name in raw:
                try:
                    kwargs[f.name] = _coerce(raw[f.name], hints[f.name], f.metadata, [f.name])
                except _FieldError as exc:
                    errors.append({"loc": exc.loc, "message": exc.message})
            elif f.default is _MISSING and f.default_factory is _MISSING:
                errors.append({"loc": [f.name], "message": "required"})
        if errors:
            raise ParameterError("Invalid parameters", errors)

        try:
            obj = cls(**kwargs)
            obj.check()
        except ValueError as exc:
            raise ParameterError(str(exc), [{"loc": [], "message": str(exc)}]) from exc
        return obj

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        hints = typing.get_type_hints(cls)
        props: dict[str, Any] = {}
        required: list[str] = []
        for f in fields(cls):
            schema = _schema_for(hints[f.name])
            for key, out in _SCHEMA_KEYS.items():
                if key in f.metadata:
                    schema[out] = f.metadata[key]
            if f.default is not _MISSING:
                schema["default"] = _plain(f.default)
            elif f.default_factory is not _MISSING:
                schema["default"] = _plain(f.default_factory())
            else:
                required.append(f.name)
            props[f.name] = schema
        return {"type": "object", "properties": props, "required": required, "additionalProperties": False}

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class NoParams(Params):
    """Use for plugins without parameters."""
