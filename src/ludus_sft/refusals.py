"""What the SFT pipeline refuses, and what a refusal leaves behind.

Every command runs in two phases through the shared library's ``ludus_core.phases.run_command``
(``ludus_sft/cli.py``). In validation ANY exception is a refusal, by construction: one line on
stderr, ``ludus-sft <command>: refused: <why>``, exit code 2. In the run, only an exception
raised on purpose as a refusal is, and that means one deriving from ``ludus_core.phases.Refusal``:
the library's own (``ConfigError``, ``GuardRefused``, ``RunError`` with ``RunLocked``,
``RevisionMismatch``, ``ModelOriginError``, ``stage.TrainingDiverged`` for a value that is not
finite) and this pipeline's, defined here. Anything else in
the run is a crash: its traceback and exit code 1, so a defect is never dressed up as a decision.

This module also holds the two things the run phase owes the user when it refuses
(phase 2): the scratch the refused step created is removed (``removed_on_refusal``),
and a run directory that exists keeps a status that is not ``running`` with the reason recorded
(``record_refusal``, called by the stage before it marks the run failed).

``InputRefused`` and ``UsageRefused`` are also ``ValueError`` subclasses and ``TempDirTooLong``
a ``RuntimeError``, so a caller that catches those built-in classes catches them too.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ludus_core import phases, runs
from ludus_core.phases import Refusal, UsageRefused
from ludus_sft import policy

__all__ = ["InputRefused", "Refusal", "TempDirTooLong", "UsageRefused", "VocabularyRefused",
           "record_refusal", "removed_on_refusal"]


class InputRefused(Refusal, ValueError):
    """An input is not what the recipe pins or asks for.

    The decontamination benchmark's split with another row count than the recipe expects,
    fewer rows than a seeded sample (the subset, the holdout) needs, or data without a split,
    a column or a field the configuration names (raised at its first use, not as a KeyError).
    """


class TempDirTooLong(Refusal, RuntimeError):
    """The temporary directory is too long for the data path's worker processes' socket.

    Refused before any work (``ludus_sft.worker_sockets``): under it multiprocessing's manager, which the
    worker pool starts, cannot bind its socket, and the build would fail with a bare EOFError.
    """


class VocabularyRefused(Refusal, ValueError):
    """The tokenised data holds a token id the model has no embedding row for.

    Its largest id is not below the model's number of embedding rows, so training would crash
    in the embedding lookup (``ludus_sft/vocabulary.py``).
    """


def record_refusal(run: runs.Run, error: Refusal) -> None:
    """Record in the run's ``metrics.jsonl`` that the run phase refused, and why (``policy.REFUSED_RECORD_KIND``).

    The reason is the words the user saw on the refusal's line: the error's message made one
    line by the library's rule (``phases.one_line``, the rule's one home), or its class name when the message has nothing to show. The caller then closes
    the run with a status that is not ``running`` (``runs.finish(run, "failed")``), so a person who
    opens the run directory finds both what happened and why.
    """
    runs.append_metrics(run, {"kind": policy.REFUSED_RECORD_KIND,
                              "reason": phases.one_line(str(error)) or type(error).__name__,
                              "refusal": type(error).__name__})


@contextmanager
def removed_on_refusal(path: Path) -> Iterator[Path]:
    """Make the directory ``path`` (and its missing parents) for one step; remove what was made if the step refuses.

    When a ``Refusal`` leaves the block, the topmost directory this call created is removed with
    everything under it, so a refused step leaves no scratch behind, not even an empty parent;
    the refusal then propagates unchanged. Any other exception (a crash) leaves the directory
    for diagnosis, as before. ``path`` must not exist yet.
    """
    path = Path(path)
    created = first_missing_ancestor(path)
    path.mkdir(parents=True)
    try:
        yield path
    except Refusal:
        shutil.rmtree(created, ignore_errors=True)
        raise


def first_missing_ancestor(path: Path) -> Path:
    """The topmost directory that making ``path`` would create: ``path`` itself, or a missing parent of it."""
    path = Path(path).absolute()
    top = path
    while not top.parent.exists():
        top = top.parent
    return top
