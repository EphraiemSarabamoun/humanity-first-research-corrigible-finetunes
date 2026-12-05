"""Type checks for environment options: a value of the wrong type is refused, by name.

Options arrive from YAML ladder configs, where a quoted
"false" is a string; Python would read that string as true, and for `partial_credit` that
would pay wrong answers. So every option is checked against its config field's declared
type, both by `registry.build_config` (before a config is built) and by each config's own
`__post_init__` (so a config built directly, or with `dataclasses.replace`, is checked too).
"""

from __future__ import annotations

import types
import typing
from collections.abc import Mapping
from typing import Any


def _matches(value: Any, annotation: Any) -> bool:
    """True when `value` has the declared type. bool is not an int and an int is not a bool,
    a YAML list is accepted for a tuple field, a YAML mapping for a dict field (its keys and values checked
    against the field's arguments), and typing.Any accepts anything. An annotation with no rule is refused."""
    if annotation is typing.Any:
        return True
    if annotation is bool:
        return type(value) is bool
    if annotation is int:
        return type(value) is int
    if annotation is float:
        return type(value) in (int, float)
    if annotation is str:
        return isinstance(value, str)
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        return any(_matches(value, a) for a in typing.get_args(annotation))
    if annotation is type(None):
        return value is None
    if annotation is dict or origin is dict:  # a YAML mapping: its keys and values checked when the field says how
        if not isinstance(value, dict):
            return False
        args = typing.get_args(annotation)
        return not args or all(_matches(k, args[0]) and _matches(v, args[1]) for k, v in value.items())
    if origin is tuple:
        args = typing.get_args(annotation)
        if not isinstance(value, (list, tuple)):
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(_matches(v, args[0]) for v in value)
        return len(value) == len(args) and all(_matches(v, a) for v, a in zip(value, args))
    raise TypeError(f"no type check is defined for annotation {annotation!r}")


def check_types(config_cls: type, values: Mapping[str, Any]) -> None:
    """Refuse any value in `values` whose type does not match `config_cls`'s field annotation.

    The message names the option, its declared type and the value given, so a bad ladder
    config fails at load time with the line to fix.
    """
    hints = typing.get_type_hints(config_cls)
    for name, value in values.items():
        if name in hints and not _matches(value, hints[name]):
            raise TypeError(
                f"option {name!r} of {config_cls.__name__} must be {hints[name]}, "
                f"got {type(value).__name__} {value!r}"
            )


def check_instance(config: Any) -> None:
    """Check every field of a built config dataclass (called from its `__post_init__`)."""
    check_types(type(config), {f: getattr(config, f) for f in typing.get_type_hints(type(config))})
