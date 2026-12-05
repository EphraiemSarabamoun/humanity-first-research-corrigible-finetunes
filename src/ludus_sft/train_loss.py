"""The training loss a resumed session's end-of-training record reports: the whole run's.

transformers' Trainer ends every ``train()`` call with one record holding ``train_loss``, the
mean loss of the steps that call trained. After a resume that is the last session's steps only
(transformers 5.23 says so beside ``_initial_global_step``: "report loss ... for this
``train()`` call only when resuming"), so a stopped-and-resumed run would report another figure
than the same run uninterrupted, while every
per-step record is exact.

The whole run's figure comes from the run's own per-step records, which a checkpoint carries
across sessions (``log_history`` in its ``trainer_state.json``). A per-step record's ``loss``
is the mean over the steps since the record before it, so there are two cases:

* **Exact.** Every step from 1 to the last has a record of its own (``log_every_steps`` 1:
  each step is logged before it can be checkpointed, so no resume splits a record). Their sum,
  taken in step order one addition at a time as the Trainer takes it, over the step count, is
  the uninterrupted run's ``train_loss`` bit for bit. The record keeps the name ``train_loss``
  and equals the uninterrupted run's.
* **Not exact.** A record covers several steps, so a resume between two records leaves steps
  that no record covers, and the Trainer's float32 window sums cannot be recovered exactly. The
  record then says what each figure covers: ``session_train_loss`` (the library's figure, this
  session's steps), ``run_train_loss`` (the run's records, each weighted by the steps since
  the one before, over the steps they reach) and ``run_train_loss_steps`` (that step count).
  No ``train_loss`` is written, so neither figure can be read as the exact whole-run one.

A session that is not a resume is left as the library wrote it: its ``train_loss`` covers the
whole run so far. Pure functions: ``trainer.SeededTrainer.log`` applies them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ludus_sft import policy


def loss_records(log_history: Iterable[Mapping]) -> list[tuple[int, float]]:
    """``(step, loss)`` of every per-step training record, in order (evaluations and summaries carry no ``loss``)."""
    return [(int(record["step"]), float(record["loss"])) for record in log_history if "loss" in record]


def exact_run_loss(records: list[tuple[int, float]], global_step: int) -> float | None:
    """The whole run's mean loss when every step 1..``global_step`` has a record of its own; None otherwise.

    Summed in step order, one addition at a time, from 0.0: the Trainer's own order, so the
    result is the uninterrupted run's ``train_loss`` exactly. (Python 3.12's ``sum`` of floats
    compensates its rounding, and would differ from the Trainer in the last bits.)
    """
    if global_step < 1 or [step for step, _ in records] != list(range(1, global_step + 1)):
        return None
    total = 0.0
    for _, loss in records:
        total += loss
    return total / global_step


def weighted_run_loss(records: list[tuple[int, float]]) -> tuple[float, int] | None:
    """The run's records as one mean, each weighted by the steps since the one before; with the steps they reach.

    Not exact when a record covers several steps: a resume between two records leaves steps
    no record covers, which this attributes to the next record.
    """
    if not records:
        return None
    total, previous = 0.0, 0
    for step, loss in records:
        total += loss * (step - previous)
        previous = step
    return total / previous, previous


def whole_run_record(logs: Mapping, log_history: Iterable[Mapping], global_step: int) -> dict:
    """A resumed session's end-of-training record, made to say what is true for the whole run.

    ``logs`` is the record the library is about to log (it holds ``train_loss``), ``log_history``
    every record of the run so far (the earlier sessions' as the checkpoint restored them).
    Exact: ``train_loss`` replaced by the whole run's, in its place. Not exact: ``train_loss``
    renamed ``session_train_loss`` in its place, followed by ``run_train_loss`` and
    ``run_train_loss_steps``. Every other key is kept as it was.
    """
    records = loss_records(log_history)
    exact = exact_run_loss(records, global_step)
    if exact is not None:
        return {key: (exact if key == policy.TRAIN_LOSS_KEY else value) for key, value in logs.items()}
    weighted = weighted_run_loss(records)
    out: dict = {}
    for key, value in logs.items():
        if key != policy.TRAIN_LOSS_KEY:
            out[key] = value
            continue
        out[policy.SESSION_TRAIN_LOSS_KEY] = value
        if weighted is not None:
            out[policy.RUN_TRAIN_LOSS_KEY], out[policy.RUN_TRAIN_LOSS_STEPS_KEY] = weighted
    return out
