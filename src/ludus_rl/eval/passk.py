"""pass@k over tasks, from per-completion evaluation records.

When ``ludus-rl eval --samples k`` draws k completions per task, the per-completion accuracy
answers "how often is one sample right"; pass@k answers "how often does a task get at least
one right answer in k tries". A task passes when any of its k samples is correct. The unit
that passes or fails is the task, so the interval is a Wilson interval over tasks, computed
by the same function as the per-completion interval (``eval.summary.wilson_interval``, its
one home).

This is the plain pass@k of exactly k samples, not the unbiased estimator that draws k of
n > k samples. ``verdict`` names the record field that says a sample is right: ``correct``
(the strict reader, the reward and the headline) by default, or ``lenient_correct`` for the
lenient reader's diagnostic pass@k. Pure: no torch, no I/O; it reads the records
``eval.run`` writes.
"""

from __future__ import annotations

from collections.abc import Sequence

from ludus_rl.eval.summary import DEFAULT_CONFIDENCE, wilson_interval


STRICT_VERDICT = "correct"


def samples_by_task(records: Sequence[dict], verdict: str = STRICT_VERDICT) -> dict[str, dict[int, bool]]:
    """Group records into {task id: {sample number: verdict}}, in first-seen task order.

    Refuses a record whose verdict is not a bool (a truthy string must not count as a
    pass) and a sample number seen twice for one task (it would be counted twice).
    """
    tasks: dict[str, dict[int, bool]] = {}
    for record in records:
        task_id, sample, correct = record["task_id"], record["sample"], record[verdict]
        if not isinstance(correct, bool):
            raise ValueError(f"{task_id} sample {sample}: {verdict} must be a bool, got {correct!r}")
        samples = tasks.setdefault(task_id, {})
        if sample in samples:
            raise ValueError(f"{task_id}: sample {sample} appears twice")
        samples[sample] = correct
    return tasks


def common_k(tasks: dict[str, dict[int, bool]]) -> int:
    """The number of samples every task has; refuses tasks that differ or have gaps.

    pass@k compares tasks on equal terms only when each had the same k tries, numbered
    0 to k-1. A task with fewer samples than the others would be judged on fewer tries.
    """
    ks = {len(samples) for samples in tasks.values()}
    if len(ks) != 1:
        raise ValueError(f"tasks have different numbers of samples: {sorted(ks)}")
    k = ks.pop()
    for task_id, samples in tasks.items():
        if set(samples) != set(range(k)):
            raise ValueError(f"{task_id}: samples are {sorted(samples)}, expected 0 to {k - 1}")
    return k


def pass_at_k(records: Sequence[dict], confidence: float = DEFAULT_CONFIDENCE, *, verdict: str = STRICT_VERDICT) -> dict:
    """Return pass@k under one reader's verdict, with its Wilson interval over tasks.

    Keys: k, n_tasks, passed (tasks with at least one correct sample), pass_at_k, ci_low,
    ci_high, confidence, verdict (the field read). Refuses an empty list.
    """
    if not records:
        raise ValueError("cannot compute pass@k over zero records")
    tasks = samples_by_task(records, verdict)
    k = common_k(tasks)
    passed = sum(1 for samples in tasks.values() if any(samples.values()))
    low, high = wilson_interval(passed, len(tasks), confidence)
    return {
        "k": k,
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_at_k": passed / len(tasks),
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "verdict": verdict,
    }
