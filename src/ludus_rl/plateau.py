"""Stop on a dev plateau: the rule, apart from the run that applies it.

Why it exists: a long RL run on one card should not spend its
hours after the dev accuracy has stopped rising. The recipe's ``dev.patience`` and
``dev.min_delta`` (``ludus_rl.config.RLDevConfig``) set the rule; the dev monitor
(``train.make_dev_monitor``) asks it after each dev evaluation and ends training when it holds,
and the run then closes ``done`` with stop reason ``rl_policy.RL_STOP_DEV_PLATEAU`` and its
``final/`` stamped from the current weights (``train._train``).

**The rule.** The dev evaluations so far, in order, are ``a_0, ..., a_n`` (strict dev accuracy;
the first is the one at step 0 of a fresh run). The run is on a plateau after ``a_n`` when there
are more than ``patience`` of them and none of the last ``patience`` beats the best of those
before them by more than ``min_delta``: ``max(a_{n-patience+1}, ..., a_n) <= max(a_0, ...,
a_{n-patience}) + min_delta``. The best before the window is the reference, so an accuracy that
creeps up by less than ``min_delta`` at each evaluation, but more than that over the window,
counts as rising. ``patience`` 0 is off. The accuracies come from the Trainer's log history,
which checkpoints carry, so a resumed run applies the rule to every evaluation since its start.
"""

from __future__ import annotations

from collections.abc import Sequence


def reached(accuracies: Sequence[float], patience: int, min_delta: float) -> bool:
    """Whether the dev accuracies so far (in evaluation order) are on a plateau: the module docstring's rule."""
    if patience <= 0 or len(accuracies) <= patience:
        return False
    reference = max(accuracies[:-patience])
    return max(accuracies[-patience:]) <= reference + min_delta


def dev_accuracies(log_history: Sequence[dict]) -> list[float]:
    """The strict dev accuracy of every dev evaluation in a Trainer's log history, in order (``dev_accuracy`` entries)."""
    return [entry["dev_accuracy"] for entry in log_history if "dev_step" in entry]


def best(devs: Sequence[tuple[int, float]]) -> tuple[int, float] | None:
    """The (step, accuracy) of the best dev evaluation, the earliest of equals; None without one."""
    if not devs:
        return None
    top = max(accuracy for _, accuracy in devs)
    return next((step, accuracy) for step, accuracy in devs if accuracy == top)
