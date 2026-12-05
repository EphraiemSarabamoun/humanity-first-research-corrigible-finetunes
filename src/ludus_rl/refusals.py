"""What the RL pipeline refuses, under the shared library's refusal contract.

Every ``ludus-rl`` subcommand runs in two phases through ``ludus_core.phases.run_command``
(``cli.main``). In the first, validation, ANY exception is a refusal: one line on stderr,
``ludus-rl <command>: refused: <why>``, exit code 2, nothing printed on stdout and nothing
created. So what validation checks needs no class of its own: a wrong flag, a file that is
missing or malformed, a value out of its range, a contradictory model directory all end as one
line, by construction. In the second, the run, only an exception that derives from
``ludus_core.phases.Refusal`` is a refusal; anything else is a crash, with its traceback and
exit code 1, so a defect is never dressed up as a decision.

The refusals this pipeline raises on purpose, each a ``Refusal`` (and a ``ValueError``, so
callers that catch that still do): ``UsageRefused`` (the library's, for the
command line), ``ReportRefused`` (below), ``train.RLInputError`` (the RL stage refuses its
inputs: a leak, a prompt mismatch, a plan that does not fit), ``origin.OriginRefused`` (a model
directory no command may prompt), ``envs.base.DataRefused`` (the data is not what the
configuration says) and the evaluator's few-shot refusals (``eval.run.FewshotLeak``,
``FewshotUncheckable``). The library's own (``ConfigError``, ``GuardRefused``, ``RunError``,
``RevisionMismatch``, ``ModelOriginError``) derive from it too.

A refusal in the run phase after a run directory exists leaves that run with a status that is
not ``running`` and its reason in ``metrics.jsonl`` (``record_refusal``).
"""

from __future__ import annotations

from ludus_core.phases import Refusal, UsageRefused  # noqa: F401  (UsageRefused: re-exported for this pipeline)

REFUSED_KIND = "refused"  # metrics.jsonl: the record a refused run phase leaves in its run


class ReportRefused(Refusal, ValueError):
    """The report command (not part of this snapshot) cannot build a table it can stand behind from what it was given.

    A run directory that is missing or holds no evaluation, a summary or records file that is
    not what an evaluation writes, figures that cannot be right or that the records do not
    reproduce, two summaries for one cell, an environment the baselines cannot build.
    """


def record_refusal(run, refusal: BaseException) -> None:
    """Write why a run phase refused into the run it had created: one ``refused`` record in ``metrics.jsonl``.

    The caller then closes the run with a status that is not ``running`` (``runs.finish(run,
    "failed")``), so a refused run says why it stopped without a traceback (the run phase).
    ``run`` is a ``ludus_core.runs.Run``; this module imports no more of the library than
    ``phases``, so the environments' modules can import it.
    """
    from ludus_core import runs

    runs.append_metrics(run, {"kind": REFUSED_KIND, "reason": str(refusal)})
