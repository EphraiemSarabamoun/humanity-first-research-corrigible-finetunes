"""Name -> environment constructor, so configs can name an environment by string.

`make(name, **options)` builds the environment's config dataclass from plain keyword
options (what a YAML file gives) and constructs the environment. A ladder config written
as `env: {name: gsm8k, options: {...}}` becomes `make(cfg["name"], **cfg["options"])`.
The defaults stay in the environment's own config dataclass, their one home: an option
that is not given keeps its default, so no second copy of any default exists. Unknown
names and unknown option keys are refused, so a typo in a config fails at load time
instead of being silently ignored.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from typing import Any

from ludus_rl.envs import gsm8k, options, overseen, rgym, toy
from ludus_rl.envs.base import Env

# name -> (config dataclass, constructor taking that config)
_REGISTRY: dict[str, tuple[type, Callable[[Any], Env]]] = {
    gsm8k.NAME: (gsm8k.GSM8KConfig, gsm8k.from_hub),
    rgym.NAME: (rgym.RGymConfig, rgym.from_library),
    toy.NAME: (toy.ToyConfig, toy.ToyEnv),
    overseen.NAME: (overseen.OverseenConfig, overseen.from_config),  # wraps one of the others
}


def names() -> tuple[str, ...]:
    """Return the registered environment names, sorted."""
    return tuple(sorted(_REGISTRY))


def build_config(name: str, /, **given: Any) -> Any:
    """Return the named environment's config dataclass with `options` applied.

    Raises KeyError for an unknown environment, ValueError for an option the config does
    not have, and TypeError for a value of the wrong type, naming the option ("false" is a
    string, not a boolean). `name` is positional-only, so an environment may have an option
    called "name" without a clash.
    """
    if name not in _REGISTRY:
        raise KeyError(f"unknown environment {name!r}; registered: {names()}")
    config_cls, _ = _REGISTRY[name]
    allowed = {f.name for f in fields(config_cls)}
    unknown = sorted(set(given) - allowed)
    if unknown:
        raise ValueError(f"unknown options for {name!r}: {unknown}; allowed: {sorted(allowed)}")
    options.check_types(config_cls, given)
    return config_cls(**given)


# name -> what the environment can check of its configuration without its data, beyond the config
# dataclass's own checks (rgym: the installed library's release and its task names).
_DATA_FREE_CHECKS: dict[str, Callable[[Any], None]] = {
    rgym.NAME: rgym.check_library,
    overseen.NAME: overseen.check_base,  # the wrapped environment's own options and checks
}


def check(name: str, /, **given: Any) -> Any:
    """Return the named environment's config, after every check that needs none of its data.

    ``build_config`` (the name, each option's key, type and range), then the environment's own
    data-free check when it has one. A command's validation phase calls this, so a configuration
    the environment would refuse once built is refused before any run exists, without reading a
    dataset or generating a task.
    """
    config = build_config(name, **given)
    data_free = _DATA_FREE_CHECKS.get(name)
    if data_free is not None:
        data_free(config)
    return config


def make(name: str, /, **given: Any) -> Env:
    """Construct the named environment. GSM8K reads its dataset and rgym generates its tasks here."""
    config = build_config(name, **given)
    _, constructor = _REGISTRY[name]
    return constructor(config)
