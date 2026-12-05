"""The model configs this library ships, found by name: the one home of the resolver.

The SFT and RL commands accept a shipped model's name wherever they accept a model
config's path. Resolving that name is production code, so it lives here, in the library
both pipelines import.

The configs are looked for as package data (``ludus_core/configs/model/<name>.yaml``). The
directory is the list: a shipped model's name is the stem of a YAML file in it, so adding a
model means adding a file, with no second list to keep in step. This snapshot ships no such
directory, so no name resolves here: pass a model config file's path instead (the snapshot's
model configs are under its top-level ``configs/model``). This module reads files only; it
imports no torch.
"""

from __future__ import annotations

from pathlib import Path

from ludus_core import config

MODEL_CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "model"


def shipped_model_names() -> tuple[str, ...]:
    """The names of the model configs this library ships, sorted: each file's name without ``.yaml``."""
    return tuple(sorted(path.stem for path in MODEL_CONFIG_DIR.glob("*.yaml")))


def model_config_path(name: str) -> Path:
    """The shipped model config called ``name``; an unknown name refuses and lists the shipped ones.

    The one way any caller finds a shipped model config, so two callers can never point at
    two copies of the same model.
    Only an exact shipped name resolves: a name is never treated as a path, so a value with
    a directory part or a suffix (``../model/tiny-qwen3``, ``tiny-qwen3.yaml``) refuses even
    when it would reach a file. The refusal is a ``ConfigError``, as the pipelines' commands
    expect.
    """
    names = shipped_model_names()
    if name not in names:
        raise config.ConfigError(f"unknown model config {name!r}: pass a model config file (configs/model/*.yaml)")
    return MODEL_CONFIG_DIR / f"{name}.yaml"
