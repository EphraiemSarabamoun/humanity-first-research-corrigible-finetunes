"""The command line's own checks: each option's value is checked as it is parsed, before any work.

argparse calls these as an option's ``type``. One that raises ``argparse.ArgumentTypeError``
becomes a usage refusal (``ludus_core.phases.ArgumentParser.error``): one line naming the option and what it accepts,
exit code 2, so a value out of range never reaches the library code that would crash on it
(``probe --steps 0``, ``eval --temperature nan``). The ranges live in ``ludus_rl/policy.py``.
The SFT pipeline checks its options the same way.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable


def whole_number(low: int | None = None) -> Callable[[str], int]:
    """An argparse type: a whole number (decimal digits, an optional sign), of at least ``low`` when given."""
    accepts = "a whole number" if low is None else f"a whole number of at least {low}"

    def parse(text: str) -> int:
        try:
            value = int(text, 10)
        except ValueError:
            raise argparse.ArgumentTypeError(f"must be {accepts}, got {text!r}") from None
        if low is not None and value < low:
            raise argparse.ArgumentTypeError(f"must be {accepts}, got {text!r}")
        return value

    parse.__name__ = "whole number"  # what argparse would print were it ever to name the type
    return parse


def seed(text: str) -> int:
    """An argparse type: a seed, a whole number in the shared library's one range for every seed.

    ``ludus_core.config.check_seed`` holds the range (``policy.SEED_MIN`` to ``SEED_MAX``, 0 to
    2**32 - 1, the narrowest of the generators the project seeds), so this option and every seed
    of a recipe agree.
    """
    from ludus_core import config, policy

    value = whole_number()(text)
    try:
        config.check_seed("the seed", value)
    except config.ConfigError:
        raise argparse.ArgumentTypeError(f"must be a whole number from {policy.SEED_MIN} to {policy.SEED_MAX}, "
                                         f"got {text!r}") from None
    return value


seed.__name__ = "seed"


def finite_number(low: float) -> Callable[[str], float]:
    """An argparse type: a finite number of at least ``low`` (``nan`` and ``inf`` are refused)."""
    accepts = f"a finite number of at least {low:g}"

    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"must be {accepts}, got {text!r}") from None
        if not math.isfinite(value) or value < low:
            raise argparse.ArgumentTypeError(f"must be {accepts}, got {text!r}")
        return value

    parse.__name__ = "finite number"
    return parse


def run_name(text: str) -> str:
    """An argparse type: a run's short name, which becomes the last part of its run directory's name.

    Non-empty and free of path separators, so it names one directory and never a path (``a/b``
    would make a run directory in another folder, ``..`` one above the runs folder), and of NUL,
    which no path may hold. That the run folder's name fits the filesystem is checked with the
    output folders (``commands.check_run_dir_name``).
    """
    if not text or "/" in text or "\\" in text or text in (".", "..") or "\x00" in text:
        raise argparse.ArgumentTypeError(f"must be a short name without a path separator, got {text!r}")
    return text


run_name.__name__ = "run name"
