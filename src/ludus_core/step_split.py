"""The split of one optimizer step's examples between the workers: one rule, one home.

Why: an optimizer step always takes the recipe's effective batch, the same examples in the same
order for a given seed, whatever the number of cards. Each worker trains on its share of that
step, so a run on 1 card and a run on 8 take the same steps on the same data and differ only by
floating-point rounding. That holds only if every pipeline splits a step the same way, so the
rule lives here and nowhere else.

**The rule: a snake over runs of n.** Cut the step's ordered examples into runs of ``n``
consecutive examples, the ``k``-th run being positions ``k * n`` to ``k * n + n - 1``. Worker
``r`` of ``n`` takes one example from every run: position ``k * n + r`` in an even run and
``k * n + (n - 1 - r)`` in an odd one. The shares are disjoint, cover the step, are equal in size
(``len(step) / n``) and keep the step's order; a step that ``n`` does not divide is refused,
naming the worker counts that do (``SplitRefused``). Why this rule: when a step's examples are
sorted by length, a run holds examples of similar lengths, so every worker gets one example of
every length band; and because the direction turns at every run, the worker that took the
longest of one run takes the shortest of the next, so no worker carries a systematic excess,
where plain striding (every ``n``-th example) always gives its last worker the longest of every run.
It is not the order ``torch.utils.data.DistributedSampler`` deals indices in, so a pipeline gives
each worker its share from ``step_share`` and not from that sampler.

Pure: no I/O, no torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from ludus_core.phases import Refusal

T = TypeVar("T")


class SplitRefused(Refusal, ValueError):
    """A step cannot be split evenly over the workers: a refusal (``phases.Refusal``), still a ValueError."""


def split_counts(size: int) -> tuple[int, ...]:
    """Every number of workers that splits a step of ``size`` examples evenly: the divisors of ``size``, smallest first."""
    small = [d for d in range(1, int(size**0.5) + 1) if size % d == 0]
    return tuple(sorted({*small, *(size // d for d in small)}))


def check_split(size: int, workers: int, what: str = "examples") -> int:
    """How many of a step's ``size`` ``what`` each of ``workers`` takes; refused unless the split is even.

    The check a pipeline's validation makes on its recipe's numbers before anything runs ("32
    prompts over 12 cards" is refused in one line, naming the counts that work), and the one
    ``step_share`` makes on the step itself.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise SplitRefused(f"the number of workers must be a whole number of at least 1, got {workers!r}")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise SplitRefused(f"a step must hold at least one of its {what}, got {size!r}")
    if size % workers:
        counts = ", ".join(str(c) for c in split_counts(size))
        raise SplitRefused(f"a step of {size} {what} cannot be split evenly over {workers} workers; the worker counts "
                           f"that split it: {counts}")
    return size // workers


def step_share(examples: Sequence[T], worker: int, workers: int) -> list[T]:
    """Worker ``worker``'s share of one step's ordered ``examples`` when ``workers`` share it, by the snake rule (module doc).

    The shares of the workers ``0 .. workers - 1`` are disjoint, cover the step and are equal in
    size (``check_split``); each keeps the step's order.
    """
    runs = check_split(len(examples), workers)
    if isinstance(worker, bool) or not isinstance(worker, int) or not 0 <= worker < workers:
        raise SplitRefused(f"worker must be one of 0 to {workers - 1}, got {worker!r}")
    return [examples[k * workers + (worker if k % 2 == 0 else workers - 1 - worker)] for k in range(runs)]
