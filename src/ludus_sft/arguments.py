"""The command line's own checks: each option's value is checked as it is parsed, before any work.

Numbers (``whole_number``), a run's name (``run_name``), and the directories a command writes in
(``output_directory``, ``require_run_directory``), none of which is created or read here.

argparse calls these as an option's ``type``; one that raises ``argparse.ArgumentTypeError``
becomes a usage refusal (``ludus_core.phases.ArgumentParser.error``): one line naming the option and what it
accepts, exit code 2. So an invalid number never reaches the library that would crash on it
(``data --num-proc -1``, for one, would otherwise reach a ValueError inside datasets). The ranges live in
``ludus_sft/policy.py``.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Callable
from pathlib import Path


def whole_number(low: int, high: int | None = None) -> Callable[[str], int]:
    """An argparse type: a whole number from ``low`` to ``high`` (no upper bound when None)."""
    accepts = f"a whole number from {low} to {high}" if high is not None else f"a whole number of at least {low}"

    def parse(text: str) -> int:
        try:
            value = int(text, 10)
        except ValueError:
            raise argparse.ArgumentTypeError(f"must be {accepts}, got {text!r}") from None
        if value < low or (high is not None and value > high):
            raise argparse.ArgumentTypeError(f"must be {accepts}, got {text!r}")
        return value

    parse.__name__ = "whole number"  # what argparse would print were it ever to name the type
    return parse


def run_name(text: str) -> str:
    """An argparse type: a run's short name, which becomes part of its directory's name and id.

    Letters, digits, ``.``, ``_`` and ``-``, starting with a letter or digit, at most
    ``policy.RUN_NAME_MAX_CHARS``: a name with a ``/`` would nest the run under a directory of
    its own, and one too long for the file system would fail only when the run is created.
    """
    from ludus_sft import policy

    if not re.fullmatch(policy.RUN_NAME_PATTERN, text) or len(text) > policy.RUN_NAME_MAX_CHARS:
        raise argparse.ArgumentTypeError(
            f"must be 1 to {policy.RUN_NAME_MAX_CHARS} letters, digits, '.', '_' or '-', starting with a letter "
            f"or digit, got {text!r}")
    return text


def output_directory(text: str) -> Path:
    """An argparse type: a directory the command will write in, made if missing; checked, never created here.

    It must be a writable directory, or not exist yet under a writable directory (the nearest
    one that exists). Checked as the command line is parsed, so a file in its place or a
    directory that cannot be written is a refusal before any work, not a crash halfway (or, for
    ``--results``, at the end of a run).
    """
    path = Path(text)
    problem = _not_writable(path) if path.exists() else _cannot_make(path)
    if problem:
        raise argparse.ArgumentTypeError(f"{path} {problem}")
    return path


def require_run_directory(path: Path) -> None:
    """Refuse (``UsageRefused``) a ``--resume`` that is not an existing directory the resumed run can write in.

    Called by the command after its check of the flags a resume would ignore, so that refusal
    keeps its place; what is inside the directory is the stage's to check (``train.run_sections``).
    """
    from ludus_sft.refusals import UsageRefused

    problem = "does not exist" if not path.exists() else _not_writable(path)
    if problem:
        raise UsageRefused(f"argument --resume: {path} {problem}; it must be a run directory (runs/sft-...)")


def _not_writable(path: Path) -> str | None:
    """Why an existing ``path`` cannot be written in as a directory, or None."""
    if not path.is_dir():
        return "is not a directory"
    if not os.access(path, os.W_OK | os.X_OK):
        return "is not a directory this user can write in"
    return None


def _cannot_make(path: Path) -> str | None:
    """Why a missing ``path`` could not be made (its nearest existing ancestor is no writable directory), or None."""
    ancestor = path.absolute().parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    problem = _not_writable(ancestor)
    return f"cannot be made: {ancestor} {problem}" if problem else None
