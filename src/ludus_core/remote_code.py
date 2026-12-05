"""Remote model code: the one home of which model's own Python files this library may run, and the checks around it.

A model type the model library does not know (IFM's ``k2_horizon``) can only be loaded through the model's own files,
``trust_remote_code=True``. This library allows that for the types in ``policy.REMOTE_CODE`` alone, each with its accepted
auto_map and the sha256 of every file, never as a blanket flag; every other load passes ``trust_remote_code=False``.

* The auto_map rule (``auto_map_problem``): EVERY entry of the config.json's auto_map must be exactly one of the type's
  accepted entries, and AutoModelForCausalLM must be among them. Exact equality is what makes each entry name a module
  of the model's own folder (never another repository's ``repo--module``), a module whose file is one of the pinned
  files (checked of the policy itself at import, ``_check_policy``), and a class of the accepted ones: an AutoConfig
  naming any other module is refused like any other entry, before anything is imported.
* Validation (``hub.check_model_type``, which reads a model's ``config.json``): the type and the whole auto_map
  (``accepted_config``); given the model's folder, also every pinned file present with its pinned hash
  (``check_files``).
* Load (``stage.load_model``, given the model config's ``remote_code_sha256``): on the very files the load will read,
  before any of them is imported or constructed (AutoConfig included), the auto_map rule again, the config's pins equal
  to the policy's, every pinned file's hash, and ``HF_MODULES_CACHE`` set explicitly (``verify``); after the load, the
  class built must come from a file with the modeling file's hash (``check_loaded``, a second look, never the guard).

Plain data in, plain data out: the reads are the files named (side effects at the edges); nothing here imports a
model's code. A refusal is ``RemoteCodeRefused`` (one line, exit code 2 through ``phases.run_command``).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections.abc import Mapping
from pathlib import Path

from ludus_core import policy
from ludus_core.phases import Refusal


class RemoteCodeRefused(Refusal):
    """A model's own code is not the code this library accepts, or cannot be proved to be: a refusal, never a crash."""


def _check_policy() -> None:
    """Every accepted auto_map entry names ``module.Class`` of a pinned file, AutoModelForCausalLM among them: the
    exact-equality rule is only as tight as this (refused at import, like chat.FORMATS against policy.CHAT_FORMATS)."""
    for model_type, entry in policy.REMOTE_CODE.items():
        auto_map, files = entry["auto_map"], entry["files"]
        if policy.REMOTE_CODE_CAUSAL_LM_KEY not in auto_map:
            raise ImportError(f"policy.REMOTE_CODE[{model_type!r}] names no {policy.REMOTE_CODE_CAUSAL_LM_KEY}")
        for key, reference in auto_map.items():
            module, dot, name = reference.partition(".")
            if not dot or not name or "." in name or "--" in reference or f"{module}.py" not in files:
                raise ImportError(f"policy.REMOTE_CODE[{model_type!r}] auto_map {key} = {reference!r} is not a class of "
                                  f"a pinned file of the model's own folder")


_check_policy()


def sha256_file(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accepted_type(model_type: object) -> Mapping | None:
    """The policy entry of a model type whose own code this library accepts, or None."""
    return policy.REMOTE_CODE.get(model_type) if isinstance(model_type, str) else None


def auto_map_problem(config: Mapping, entry: Mapping) -> str | None:
    """Why a config.json's auto_map is not exactly the accepted one, or None: every entry it holds must equal the
    accepted entry of the same name (no other key, no other module, no other repository, no other class), and it must
    name AutoModelForCausalLM."""
    found = config.get(policy.REMOTE_CODE_AUTO_MAP_KEY)
    accepted = entry["auto_map"]
    if not isinstance(found, Mapping):
        return f"it has no auto_map mapping (got {type(found).__name__})"
    for key in sorted(found, key=str):
        if key not in accepted:
            return f"its auto_map entry {key!r} is not one this library accepts ({sorted(accepted)})"
        if found[key] != accepted[key]:
            return f"its auto_map {key} names {found[key]!r}, not the accepted {accepted[key]!r}"
    if policy.REMOTE_CODE_CAUSAL_LM_KEY not in found:
        return f"its auto_map names no {policy.REMOTE_CODE_CAUSAL_LM_KEY}"
    return None


def accepted_config(config: Mapping, source: str) -> bool:
    """Whether a config.json names a remote model type this library accepts, with exactly its accepted auto_map.

    False for a type not in ``policy.REMOTE_CODE`` (the caller keeps its own refusal). For an accepted type whose
    auto_map differs in any entry (``auto_map_problem``): ``RemoteCodeRefused`` naming ``source``.
    """
    model_type = config.get(policy.MODEL_TYPE_KEY)
    entry = accepted_type(model_type)
    if entry is None:
        return False
    problem = auto_map_problem(config, entry)
    if problem is not None:
        raise RemoteCodeRefused(f"{source}: its config.json names the model type {model_type!r}, whose own code this library "
                                f"accepts only with the accepted auto_map, but {problem}")
    return True


def check_files(model_type: str, files: Mapping[str, Path], source: str) -> dict[str, str]:
    """Every file the type's policy pins, at the path ``files`` gives, present and with its pinned sha256; their hashes."""
    entry = accepted_type(model_type)
    if entry is None:
        raise RemoteCodeRefused(f"{source}: the model type {model_type!r} is not one whose own code this library accepts "
                                f"({sorted(policy.REMOTE_CODE)})")
    found = {}
    for name, digest in sorted(entry["files"].items()):
        path = files.get(name)
        if path is None or not Path(path).is_file():
            raise RemoteCodeRefused(f"{source}: its own code file {name} is not on disk")
        found[name] = sha256_file(path)
        if found[name] != digest:
            raise RemoteCodeRefused(f"{source}: its own code file {name} has sha256 {found[name]}, not the accepted "
                                    f"{digest}")
    return found


def check_directory(config: Mapping, directory: Path, source: str) -> None:
    """Validation with the model's folder at hand (``hub.check_model_type(..., directory=)``): for an accepted remote type,
    the whole auto_map (``accepted_config``) and every pinned file in the folder with its hash (``check_files``)."""
    if accepted_config(config, source):
        model_type = config[policy.MODEL_TYPE_KEY]
        check_files(model_type, {name: Path(directory) / name for name in accepted_type(model_type)["files"]}, source)


def check_pins(model_type: str, pins: Mapping[str, str], source: str) -> Mapping[str, str]:
    """A model config's ``remote_code_sha256`` must be exactly the policy's files and hashes for the type."""
    entry = accepted_type(model_type)
    if entry is None:
        raise RemoteCodeRefused(f"{source}: the model type {model_type!r} is not one whose own code this library accepts "
                                f"({sorted(policy.REMOTE_CODE)})")
    if dict(pins) != dict(entry["files"]):
        raise RemoteCodeRefused(f"{source}: model.remote_code_sha256 {dict(sorted(pins.items()))} is not the accepted "
                                f"code of {model_type!r} ({dict(sorted(entry['files'].items()))})")
    return entry["files"]


def modules_cache(source: str) -> str:
    """The explicitly set ``HF_MODULES_CACHE``, equal to the folder transformers will copy the code into; else refused."""
    wanted = os.environ.get(policy.REMOTE_CODE_MODULES_ENV)
    if not wanted:
        raise RemoteCodeRefused(f"{source}: loading a model's own code needs {policy.REMOTE_CODE_MODULES_ENV} set to a "
                                f"folder of the workspace (transformers copies the code there before importing it)")
    from transformers import dynamic_module_utils  # deferred: the module reads the variable once, at its import

    used = getattr(dynamic_module_utils, "HF_MODULES_CACHE", None)
    if used is None or os.path.realpath(str(used)) != os.path.realpath(wanted):
        raise RemoteCodeRefused(f"{source}: {policy.REMOTE_CODE_MODULES_ENV} is {wanted}, but the model library already "
                                f"copies code to {used} (it was imported before the variable was set)")
    return wanted


def verify(config_path: Path, files: Mapping[str, Path], pins: Mapping[str, str], source: str) -> dict:
    """Everything a load of remote code must prove BEFORE the load starts; returns the record of what was proved.

    ``config_path`` is the model's ``config.json`` and ``files`` the path of each pinned file, as the load will read
    them. Refused: an unreadable config, a type not accepted, any auto_map entry other than the accepted ones
    (``accepted_config``), pins other than the policy's (``check_pins``), a pinned file absent or with another hash
    (``check_files``), and an unset ``HF_MODULES_CACHE``. Nothing of the model is imported or built here.
    """
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise RemoteCodeRefused(f"{source}: its config.json cannot be read ({type(err).__name__}: {err})") from err
    if not isinstance(config, Mapping) or not accepted_config(config, source):
        raise RemoteCodeRefused(f"{source}: its config.json does not name a model type whose own code this library accepts")
    model_type = config[policy.MODEL_TYPE_KEY]
    check_pins(model_type, pins, source)
    found = check_files(model_type, files, source)
    return {"model_type": model_type, "causal_lm": accepted_type(model_type)["auto_map"][policy.REMOTE_CODE_CAUSAL_LM_KEY],
            "files": found, "modules_cache": modules_cache(source)}


def check_loaded(model, record: Mapping, source: str) -> None:
    """After the load, a second look: the class built must come from a file holding the accepted modeling code."""
    module_name, _, class_name = record["causal_lm"].partition(".")
    built = type(model)
    try:
        path = Path(inspect.getfile(built))
    except TypeError as err:
        raise RemoteCodeRefused(f"{source}: the model built ({built.__name__}) has no source file to check") from err
    wanted = record["files"].get(f"{module_name}.py")
    if built.__name__ != class_name or wanted is None or sha256_file(path) != wanted:
        raise RemoteCodeRefused(f"{source}: the model built is {built.__module__}.{built.__name__} from {path}, not "
                                f"{record['causal_lm']} with the accepted sha256")
