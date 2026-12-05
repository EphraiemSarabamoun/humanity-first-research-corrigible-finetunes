"""Remote model code: the one home of which model's own Python files this library may run, and the checks around it.

A model type the model library does not know (IFM's ``k2_horizon``) can only be loaded through the model's own files,
``trust_remote_code=True``. This library allows that for the types in ``policy.REMOTE_CODE`` alone, each with its accepted
auto_map and the sha256 of every file, never as a blanket flag; every other load passes ``trust_remote_code=False``.

What the guard proves: no Python of a model is imported unless it is the accepted code, byte for byte. It checks twice.

* At the model's folder, before anything is imported or built (``verify``, called by ``stage.load_model`` given the
  model config's ``remote_code_sha256``; and validation, ``hub.check_model_type``, given the folder): the type and the
  whole auto_map (``auto_map_problem``: EVERY entry must be exactly one of the type's accepted entries, so each names a
  module of the model's own folder, never another repository's ``repo--module``, a module whose file is pinned, checked
  of the policy itself at import by ``_check_policy``, and an accepted class), the config's pins equal to the policy's,
  every pinned file present with its hash (``check_files``), and ``HF_MODULES_CACHE`` set explicitly and holding
  nothing but the model library's own package (``check_module_cache``).
* At the import point, again, while that load runs (``guarded_imports``): transformers copies a model's code into
  ``HF_MODULES_CACHE`` and imports it from there, every remote class through one function,
  ``transformers.dynamic_module_utils.get_class_in_module``. Inside the load only, that function is wrapped
  (``guarded_imports``, restored afterwards, also on error) so that right before it imports, the module and class asked
  for must be an accepted one, and every file in the module's cached folder must be an accepted file with its accepted
  sha256 or the library's own empty ``__init__.py``, with no compiled or other file Python could load instead, along
  the packages Python imports on the way (``check_import``). Otherwise ``RemoteCodeRefused``, and nothing is imported.
  This is what catches a copy in the module cache that the library does not refresh (its shallow file comparison skips
  a file of the same size and time), a file of the model's folder changed after the first check, and any other module
  the library would import during the load (a ``custom_generate/generate.py`` in the model's folder).
* After the load, the class built must come from a file with the modeling file's hash (``check_loaded``, a second
  look, never the guard).

Its scope: it refuses any remote code that is not the accepted code, at the folder and again at the import. A process
that can write the module cache between that last hash and the import is outside it (the import reads the file again);
so is the Python installation itself, and every folder ahead of the module cache on ``sys.path``. A K2 run's module cache
is a fresh, empty folder of its own that only its user can write (``run.sh`` makes one for each K2 training or
evaluation process), so no earlier process can have left anything in it.

Plain data in, plain data out: the reads are the files named (side effects at the edges); nothing here imports a
model's code. A refusal is ``RemoteCodeRefused`` (one line, exit code 2 through ``phases.run_command``).
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import NoReturn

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
    check_module_cache(Path(wanted), source)
    return wanted


# --- The module cache as the model library lays it out (transformers 5.23, dynamic_module_utils): HF_MODULES_CACHE is
# put on sys.path and holds an empty __init__.py and the package folder transformers_modules; under it one folder per
# model (per repository and commit, or per local folder and hash of its code files), each with an empty __init__.py
# (``create_dynamic_module`` touches them) and the copies of the model's code files. Python imports a module there from
# its file, and each package on the way through its __init__; a compiled file (__pycache__/*.pyc, *.so, a sourceless
# *.pyc) can take the place of a source file, so a checked folder may hold none.
_PACKAGE_INIT = "__init__.py"
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_BYTECODE_FOLDER = "__pycache__"
_LIBRARY_FUNCTION = "get_class_in_module"   # transformers' one importer of a model's code (guarded_imports)


def _dynamic_package() -> str:
    """The name of the model library's package folder in the module cache (``transformers_modules`` in 5.23)."""
    from transformers import dynamic_module_utils

    return dynamic_module_utils.TRANSFORMERS_DYNAMIC_MODULE_NAME


def _refuse_entry(folder: Path, name: str, why: str, source: str) -> NoReturn:
    """Refuse a load because the module cache folder ``folder`` holds the entry ``name`` (never opened here)."""
    raise RemoteCodeRefused(f"{source}: the module cache folder {folder} holds {name!r}, {why}; nothing was imported "
                            f"(a load of a model's own code needs a fresh, empty {policy.REMOTE_CODE_MODULES_ENV})")


def _check_empty_init(folder: Path, entry: os.DirEntry, source: str) -> None:
    """The library's own package file: a regular file (not a link) and empty."""
    if not entry.is_file(follow_symlinks=False) or sha256_file(Path(entry.path)) != _EMPTY_SHA256:
        _refuse_entry(folder, entry.name, "which is not the model library's own empty package file", source)


def check_module_cache(cache: Path, source: str) -> None:
    """The module cache's top: nothing but the library's empty ``__init__.py`` and its package folder (a folder that
    does not exist yet is empty). Anything else there is on ``sys.path`` once the library adds the cache to it, so any
    import of that name during the load could run it."""
    if not cache.exists():
        return
    for entry in sorted(os.scandir(cache), key=lambda e: e.name):
        if entry.name == _PACKAGE_INIT:
            _check_empty_init(cache, entry, source)
        elif entry.name != _dynamic_package() or not entry.is_dir(follow_symlinks=False):
            _refuse_entry(cache, entry.name, "which the model library does not put there", source)


def _check_package_folder(folder: Path, source: str) -> None:
    """A package Python imports on the way to a model's module: its __init__ only as the library's empty source file,
    no compiled form of it beside it or in __pycache__. Other entries (other models' folders) are not imported."""
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        if entry.name == _BYTECODE_FOLDER:
            _refuse_entry(folder, entry.name, "compiled code Python could run instead of the checked source", source)
        elif entry.name == _PACKAGE_INIT:
            _check_empty_init(folder, entry, source)
        elif entry.name.startswith("__init__."):
            _refuse_entry(folder, entry.name, "another form of the package's __init__ that Python could load", source)


def check_import(cache: Path, module_path: str, class_name: str, record: Mapping, source: str) -> None:
    """Right before the model library imports ``class_name`` from ``module_path`` (relative to the module cache
    ``cache``), for a load whose ``verify`` record is ``record``: refused unless the module and class are accepted ones,
    every file in the module's cached folder is an accepted file with its accepted sha256 or the library's empty
    ``__init__.py`` (no other file, no folder, no compiled code), each package on the way is clean
    (``_check_package_folder``), and the cache's top holds only the library's own (``check_module_cache``)."""
    entry = accepted_type(record["model_type"])
    accepted = dict(entry["files"])
    if os.path.realpath(str(cache)) != os.path.realpath(str(record["modules_cache"])):
        raise RemoteCodeRefused(f"{source}: the model library imports code from {cache}, not from the module cache the "
                                f"load proved ({record['modules_cache']}); nothing was imported")
    package = Path(os.path.normpath(cache / _dynamic_package()))
    module_file = Path(os.path.normpath(cache / module_path))
    classes = {reference.partition(".")[2] for reference in entry["auto_map"].values()
               if f"{reference.partition('.')[0]}.py" == module_file.name}
    if module_file.name not in accepted or class_name not in classes or package not in module_file.parents:
        raise RemoteCodeRefused(f"{source}: the model library was about to import {class_name} from {module_path}, which "
                                f"is not a class of the accepted code of {record['model_type']!r} "
                                f"({sorted(entry['auto_map'].values())}); nothing was imported")
    check_module_cache(cache, source)
    folder = module_file.parent
    if not module_file.is_file() or not folder.is_dir():
        raise RemoteCodeRefused(f"{source}: the model library was about to import {module_path}, which is not in the "
                                f"module cache; nothing was imported")
    for parent in [p for p in folder.parents if p == package or package in p.parents]:
        _check_package_folder(parent, source)
    for item in sorted(os.scandir(folder), key=lambda e: e.name):
        if item.name == _PACKAGE_INIT:
            _check_empty_init(folder, item, source)
        elif item.name not in accepted or not item.is_file(follow_symlinks=False):
            _refuse_entry(folder, item.name, "which is not a file of the accepted code", source)
        elif (digest := sha256_file(Path(item.path))) != accepted[item.name]:
            raise RemoteCodeRefused(f"{source}: the copy of {item.name} the model library was about to import "
                                    f"({Path(item.path)}) has sha256 {digest}, not the accepted {accepted[item.name]}; "
                                    f"nothing was imported")


@contextlib.contextmanager
def guarded_imports(record: Mapping, source: str) -> Iterator[None]:
    """For one proved load (``record`` is ``verify``'s): every import of a model's code goes through ``check_import``.

    transformers 5.23 imports every remote class through ``dynamic_module_utils.get_class_in_module`` (the Auto
    classes, AutoConfig included, through ``get_class_from_dynamic_module``, which looks the function up in its module
    at each call; a model's ``custom_generate`` through ``generation.utils``, which holds it under its own name since
    its import). Each module of the library that holds the function is given the wrapper for the load and its own
    function back afterwards, also on error; the wrapper only adds the check, then calls the library's function
    unchanged. Bytecode writing is off for the load, so a checked folder never gains compiled files from it.
    """
    import transformers.generation.utils  # noqa: F401  (imported first, so its own name for the function is wrapped)
    from transformers import dynamic_module_utils

    original = dynamic_module_utils.get_class_in_module
    if getattr(original, "ludus_guarded", False):
        raise RemoteCodeRefused(f"{source}: a load of a model's own code is already in progress in this process")

    def guarded(class_name, module_path, *args, **kwargs):
        check_import(Path(dynamic_module_utils.HF_MODULES_CACHE), str(module_path), class_name, record, source)
        return original(class_name, module_path, *args, **kwargs)

    guarded.ludus_guarded = True
    holders = [module for name, module in list(sys.modules.items())
               if (name == "transformers" or name.startswith("transformers."))
               and getattr(module, "__dict__", {}).get(_LIBRARY_FUNCTION) is original]
    writes_bytecode = sys.dont_write_bytecode
    try:
        for module in holders:
            setattr(module, _LIBRARY_FUNCTION, guarded)
        sys.dont_write_bytecode = True
        yield
    finally:
        for module in holders:
            setattr(module, _LIBRARY_FUNCTION, original)
        sys.dont_write_bytecode = writes_bytecode


def verify(config_path: Path, files: Mapping[str, Path], pins: Mapping[str, str], source: str) -> dict:
    """Everything a load of remote code must prove BEFORE the load starts; returns the record of what was proved.

    ``config_path`` is the model's ``config.json`` and ``files`` the path of each pinned file, as the load will read
    them. Refused: an unreadable config, a type not accepted, any auto_map entry other than the accepted ones
    (``accepted_config``), pins other than the policy's (``check_pins``), a pinned file absent or with another hash
    (``check_files``), and an unset ``HF_MODULES_CACHE`` or one holding anything but the library's own
    (``modules_cache``). Nothing of the model is imported or built here. The record is what ``guarded_imports`` checks
    every import of the load against.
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
