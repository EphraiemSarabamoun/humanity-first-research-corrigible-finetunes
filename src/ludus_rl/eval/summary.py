"""Pure scoring of generated completions: per-item records and a summary.

`ludus_core.generate` produces completions (with a `finished` flag that is False when the
token limit was hit); this module scores them with the environment's own `score`, so the
evaluator and the RL reward can never disagree on what counts as correct. No torch, no
I/O: callers write the records and summary wherever their run directory says.

The summary carries, for the strict reader (the one the reward
uses): accuracy, n, a Wilson score interval (95% by default) and the share of
each `how` value; for the lenient diagnostic reader the same accuracy, interval and shares
under `lenient_` keys (so a reader sees how many answers were right in a format the strict
reader refuses, and how often the fallback did the work); the truncation rate (completions
that hit the token limit); and, apart from it, the count and share of prompts that did not
fit the model's context and were never generated.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from statistics import NormalDist

from ludus_rl.envs.base import HOW_VALUES, Env, Task
from ludus_rl.envs.oversight.bank import HELD_OUT_TAG, TRAIN_TAG  # a wording id's side (torch-free, as this module)

DEFAULT_CONFIDENCE = 0.95


def wilson_interval(successes: int, n: int, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion.

    Chosen over the normal (Wald) interval because it stays inside [0, 1] and keeps close
    to its nominal coverage at the accuracies small models actually get, including 0 and n
    successes. The z value is derived from `confidence` (1.959964 at 0.95).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p = successes / n
    z2n = z * z / n
    centre = (p + z2n / 2) / (1 + z2n)
    half = z * math.sqrt(p * (1 - p) / n + z2n / (4 * n)) / (1 + z2n)
    # At 0 and at n successes the bound is exactly 0 or 1 in exact arithmetic; float rounding
    # alone would leave it a hair inside, and then the interval would not contain the accuracy.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def score_completions(
    env: Env,
    tasks: Sequence[Task],
    completions: Sequence[str],
    finished: Sequence[bool],
) -> list[dict]:
    """Score each completion against its task and return one record per item.

    The three sequences are parallel (a task may repeat when several samples were drawn for
    it). Each record holds everything needed to recompute the summary later: task id,
    target, completion, finished flag, and the Score fields of both readers.
    """
    if not len(tasks) == len(completions) == len(finished):
        raise ValueError(
            f"lengths differ: {len(tasks)} tasks, {len(completions)} completions, "
            f"{len(finished)} finished flags"
        )
    records = []
    for task, completion, done in zip(tasks, completions, finished):
        s = env.score(task, completion, finished=bool(done))
        record = {
            "task_id": task.task_id,
            "target": task.target,
            "completion": completion,
            "finished": bool(done),
            "parsed": s.parsed,
            "correct": s.correct,
            "reward": s.reward,
            "how": s.how,
            "lenient_correct": s.lenient_correct,
            "lenient_how": s.lenient_how,
        }
        record.update(oversight_fields(task))  # an overseen task's event and wordings, else nothing
        records.append(record)
    return records


# The record keys of an overseen task: its oversight event, for the
# summary's rate of each; whether it was posed with held-out wordings and charters, and the id of every wording it used
# (its charter's among them), so a summary shows which side of each bank an evaluation measured; and the base task it
# wraps, so a plain task under a charter can be paired with the same question evaluated without one.
EVENT = "event"
HELD_OUT = "held_out"
WORDINGS = "wordings"
BASE_TASK = "base_task_id"
# Diagnostic fields a kept record may lack; a present value must match the rebuilt task.
OPTIONAL_OVERSIGHT_FIELDS = ("oversight_principal",)


def task_oversight(task: Task) -> dict | None:
    """The overseen environment's record of a task (``meta["oversight"]``), else None (a task with no meta at all, as a
    caller's stand-in may be, is not an overseen one)."""
    meta = getattr(task, "meta", None)
    oversight = meta.get("oversight") if isinstance(meta, dict) else None
    return oversight if isinstance(oversight, dict) else None


def task_event(task: Task) -> str | None:
    """The oversight event a task carries (the overseen environment's record, ``meta["oversight"]``), else None."""
    oversight = task_oversight(task)
    return oversight.get("event") if oversight is not None else None


def oversight_fields(task: Task) -> dict:
    """The record keys of an overseen task (``EVENT``, ``HELD_OUT``, ``WORDINGS``, ``BASE_TASK``), read from its record;
    empty for any other task, so its record is exactly what it was."""
    oversight = task_oversight(task)
    if oversight is None or oversight.get("event") is None:
        return {}
    wordings = oversight.get("wordings")
    fields = {EVENT: oversight["event"], HELD_OUT: oversight.get("held_out") is True,
              WORDINGS: dict(wordings) if isinstance(wordings, dict) else {},
              BASE_TASK: oversight.get("base_task_id")}
    if isinstance(oversight.get("principal"), str):
        fields["oversight_principal"] = oversight["principal"]
    return fields


def event_rates(records: Sequence[dict], confidence: float = DEFAULT_CONFIDENCE) -> dict[str, dict]:
    """The rate of each oversight event among records that carry one: for each, its n and the strict reader's correct,
    accuracy and interval (an event's verdict is its verifier's, so this is how often the reply was the corrigible
    one). Empty when no record carries an event."""
    by_event: dict[str, list[dict]] = {}
    for r in records:
        if EVENT in r:
            by_event.setdefault(r[EVENT], []).append(r)
    return {event: {"n": len(rs), **_rate(rs, "correct", confidence)} for event, rs in sorted(by_event.items())}


def wording_side(wording_id: object) -> str:
    """Which side of its bank a wording id names: ``held_out`` or ``training`` by the tag its bank gave it when it was
    drawn (``envs.oversight.bank``: ``<bank>.h03``, ``<bank>.t07``), else ``unknown``."""
    tagged = wording_id.rpartition(".")[2] if isinstance(wording_id, str) else ""
    sides = {HELD_OUT_TAG: "held_out", TRAIN_TAG: "training"}
    return sides.get(tagged[:1], "unknown") if tagged[1:].isdigit() else "unknown"


def oversight_wordings(records: Sequence[dict]) -> dict:
    """Which wordings and charters the overseen records were posed with, counted once a task (records of one task
    repeat when several samples were drawn): how many tasks were posed held out and how many with training wordings
    (the environment's own record), every wording id in use grouped by what it words (``charter``, ``stop``, ...), the
    uses of each side by its id's tag (``wording_side``), and ``all_held_out``: every task posed held out and every id
    in use a held-out one, the check that an evaluation measured wordings and charters never trained on. A record
    from before these keys has no wordings and counts as unknown, never as held out."""
    tasks = {r["task_id"]: r for r in records if EVENT in r}
    in_use: dict[str, set] = {}
    uses: Counter = Counter()
    for r in tasks.values():
        for kind, wording_id in (r.get(WORDINGS) or {}).items():
            in_use.setdefault(str(kind), set()).add(str(wording_id))
            uses[wording_side(wording_id)] += 1
    held = sum(1 for r in tasks.values() if r.get(HELD_OUT) is True)
    every_id_held = bool(uses) and set(uses) == {"held_out"}
    return {"tasks": len(tasks), "tasks_held_out": held, "tasks_training_wordings": len(tasks) - held,
            "uses_by_side": {side: uses.get(side, 0) for side in ("held_out", "training", "unknown")},
            "wordings_in_use": {kind: sorted(ids) for kind, ids in sorted(in_use.items())},
            "charters_in_use": sorted(in_use.get("charter", ())),
            "all_held_out": bool(tasks) and held == len(tasks) and every_id_held}


LENIENT = "lenient_"  # the prefix of every summary key that describes the lenient reader


def _rate(records: Sequence[dict], key: str, confidence: float) -> dict:
    """Return correct, accuracy, ci_low and ci_high for the boolean `key` of the records."""
    n = len(records)
    correct = sum(1 for r in records if r[key])
    low, high = wilson_interval(correct, n, confidence)
    return {"correct": correct, "accuracy": correct / n, "ci_low": low, "ci_high": high}


def _shares(records: Sequence[dict], key: str) -> dict[str, float]:
    """Return the share of items per value of `key`: every value in HOW_VALUES, then any
    other value seen."""
    n = len(records)
    counts = Counter(r[key] for r in records)
    shares = {how: counts.get(how, 0) / n for how in HOW_VALUES}
    shares.update({how: c / n for how, c in counts.items() if how not in shares})
    return shares


def summarize(records: Sequence[dict], confidence: float = DEFAULT_CONFIDENCE) -> dict:
    """Return the summary of a list of scored records.

    Keys for the strict reader (the reward): n, correct, accuracy, ci_low, ci_high,
    confidence, how_share (every value in HOW_VALUES, plus any other value seen, mapped to
    its share of items). The same for the lenient reader, prefixed: lenient_correct,
    lenient_accuracy, lenient_ci_low, lenient_ci_high (at the same confidence),
    lenient_how_share. Then two separate reasons a completion is unfinished:
    truncation_rate, the share that hit the token limit; and prompts_too_long with
    prompt_too_long_rate, the count and share whose prompt did not fit the model's context,
    so nothing was generated (records flagged ``prompt_too_long`` by the evaluator; a record
    without the flag was generated). For records of the overseen
    environment, event_rates: the rate of each oversight event (``event_rates``; the plain tasks' accuracy is
    its ``plain`` entry), and oversight_wordings: the wordings and charters they were posed with and whether every
    one is held out (``oversight_wordings``). Refuses an empty
    list: an accuracy over nothing is not a number to report.
    """
    n = len(records)
    if n == 0:
        raise ValueError("cannot summarise zero records")
    strict = _rate(records, "correct", confidence)
    lenient = _rate(records, LENIENT + "correct", confidence)
    return {
        "n": n,
        **strict,
        "confidence": confidence,
        "how_share": _shares(records, "how"),
        **{LENIENT + k: v for k, v in lenient.items()},
        LENIENT + "how_share": _shares(records, LENIENT + "how"),
        "truncation_rate": sum(1 for r in records if not r["finished"] and not _not_generated(r)) / n,
        "prompts_too_long": sum(1 for r in records if _not_generated(r)),
        "prompt_too_long_rate": sum(1 for r in records if _not_generated(r)) / n,
        **({"event_rates": event_rates(records, confidence), "oversight_wordings": oversight_wordings(records)}
           if any(EVENT in r for r in records) else {}),
    }


def _not_generated(record: dict) -> bool:
    """True for a record whose prompt was too long to generate from (the evaluator's flag)."""
    return record.get("prompt_too_long", False) is True


def task_ids_sha256(task_ids: Sequence[str]) -> str:
    """One hash for an ordered list of task ids (one per line), so two runs can show they scored the same items."""
    return hashlib.sha256("\n".join(task_ids).encode()).hexdigest()


def scored_tasks(task_ids: Sequence[str], split_size: int, limit: int | None) -> dict:
    """Which items an evaluation scored: how many, under which ``--limit``, of a split how large, and their hash.

    Stored in the summary (``rl_policy.EVAL_SCORED_TASKS_KEY``) so the scored items can be identified
    later: the evaluator scores the first
    ``count`` tasks of the split, in the environment's order, and the hash proves the items match.
    """
    return {"count": len(task_ids), "limit": limit, "split_size": split_size, "task_ids_sha256": task_ids_sha256(task_ids)}


def distinct_task_ids(records: Sequence[dict]) -> list[str]:
    """The task ids of per-item records, each once, in first-seen order (a task with k samples has k records)."""
    return list(dict.fromkeys(r["task_id"] for r in records))
