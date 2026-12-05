"""A step of the recipe, and on several cards which examples each worker takes.

**The step is the recipe's.** Optimizer step ``k`` takes the ``k``-th run of ``effective_batch`` examples of the
one-card order for (seed, epoch), which ``trainer.order_sampler`` draws as the recipe's ``order`` asks:
``trainer.EpochSeededShuffle`` for ``shuffled`` (the order both released recipes use) or
``trainer.EpochSeededLengthSampler`` for ``length_grouped``. The last step of an epoch takes what is left
(transformers' rule). ``step_shares`` gives every worker its share of one step, in rank order; with one worker the
share is the whole step.

**A full step** splits evenly, by the library's one rule (``ludus_core.step_split.step_share``); validation refuses a
count that does not divide it (``config.card_accumulation``).

**An epoch's short last step** need not split evenly: its first ``(n // workers) * workers`` examples go by
``step_share``, and each of the rest to workers 0, 1, ... in order, so the first workers take one more and a worker
may get none (a last step of 58 examples on 8 cards, for example). The step's loss is divided by its supervised tokens
counted over every worker (transformers' ``average_tokens_across_devices``), so the update is the one-card one over
that step's examples whatever the split.

**How a share becomes micro-batches** depends on the hardware profile:

* With a token budget (``sft_micro_batch_tokens``, which the released profile ``configs/hardware/sft_gpu32.yaml``
  sets), on one card as on several: ``trainer.StepBatchSampler`` hands each worker its share of a step as one loader
  item, and ``trainer.StepCollator`` packs it into micro-batches within the budget (a ``trainer.StepBatch``); a
  worker with no example of the step runs one filler pass. Workers may run different numbers of micro-batches: the
  trainer gathers the count of tokens seen once a step (``SeededTrainer._track_num_input_tokens``).
* With fixed micro-batches (no token budget) on several cards: ``trainer.CardBatchSampler`` hands each worker its
  share in the profile's micro-batches (``worker_batches``). Here every worker takes the same number of micro-batches
  in every step, because transformers 5.23 gathers the count of tokens seen across the workers at every micro-batch,
  so workers that ran different numbers would wait for each other for ever. A worker whose share needs fewer
  micro-batches than the step's most, or that has no example of it, takes empty ones (``trainer.PaddingCollator.empty``:
  one pad token, no token to learn) up to that count. With fixed micro-batches on one card nothing here is used: the
  Trainer takes ``trainer.order_sampler``'s order in its own micro-batches.

Pure: no torch, no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence

from ludus_core import step_split


def step_shares(step: Sequence[int], workers: int, effective_batch: int) -> list[list[int]]:
    """Every worker's share of one step, in rank order: ``step_share`` for a full step, the rule above for a short one.

    A step of ``effective_batch`` examples is a full step: shared by the library's ``step_share``
    (refused there when the count does not divide it). A shorter one is an epoch's last: its first
    whole multiple of ``workers`` by ``step_share``, each of the rest to the next worker from 0, so
    the first workers take one more and a worker may take none.
    """
    step = list(step)
    if len(step) == effective_batch or len(step) % workers == 0:
        return [step_split.step_share(step, worker, workers) for worker in range(workers)]
    whole = len(step) // workers * workers
    shares = [step_split.step_share(step[:whole], worker, workers) if whole else [] for worker in range(workers)]
    for worker, example in enumerate(step[whole:]):
        shares[worker].append(example)
    return shares


def worker_batches(order: Sequence[int], effective_batch: int, micro: int, workers: int, worker: int) -> list[list[int]]:
    """Worker ``worker``'s micro-batches of one epoch's ``order``: each step's share in micro-batches of ``micro``.

    A share that is not a whole number of micro-batches (a short step's) ends in a smaller one; a worker
    whose share needs fewer micro-batches than the step's most (``step_batch_count``), or that has no
    example of it, takes empty ones up to that count (the module doc: every worker runs as many forwards).
    """
    batches: list[list[int]] = []
    for start in range(0, len(order), effective_batch):
        shares = step_shares(order[start:start + effective_batch], workers, effective_batch)
        mine = [shares[worker][first:first + micro] for first in range(0, len(shares[worker]), micro)]
        batches.extend(mine + [[]] * (step_batch_count(shares, micro) - len(mine)))
    return batches


def step_batch_count(shares: Sequence[Sequence[int]], micro: int) -> int:
    """How many micro-batches every worker takes in a step: the most any share needs, and at least one."""
    return max(1, *(-(-len(share) // micro) for share in shares))


def worker_batch_count(examples: int, effective_batch: int, micro: int, workers: int, worker: int) -> int:
    """How many micro-batches ``worker_batches`` gives worker ``worker`` for an epoch of ``examples``, without the order."""
    full, last = divmod(examples, effective_batch)
    count = full * (-(-(effective_batch // workers) // micro))
    if last:  # the largest share of a short step is the first worker's; every worker takes as many micro-batches
        count += max(1, -(-(-(-last // workers)) // micro))
    return count
