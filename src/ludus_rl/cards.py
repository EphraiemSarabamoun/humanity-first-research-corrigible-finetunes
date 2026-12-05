"""RL on several cards: the batch plan per card, the stream dataset and the share-ordered sampler.

Why: an optimizer step is the recipe's P prompts times G samples whatever the cards, and each worker trains on its
``step_share`` of every step's prompts, a prompt's whole group on one worker, so that the step's prompts, and with
keyed sampling (``keyed_sampling``) its completions, are the same for every number of cards. Three pieces, each pure
(no torch, no TRL, no I/O):

* ``cards_plan``: how the recipe's step maps onto each card's batch, accumulation and generation
  (``rl_micro_batch`` and ``rl_generation_batch`` are numbers per card), with the refusals of a step the cards cannot
  split (only prompts per step must divide by the number of cards) or a card's batch numbers do not fit,
  each one line. With one worker its numbers are ``train.batch_plan``'s.
* ``stream_rows``: the training dataset as one row per position of the run's prompt stream, each carrying its
  position (``policy.STREAM_POSITION_COLUMN``), so a row says where in the run it sits: the key of its
  completions' noise, and of their comparison. A prompt that appears twice in a step at an epoch
  boundary holds two positions, so two keys.
* ``ShareSampler``: the positions in the order that hands every worker exactly its share. accelerate's
  ``BatchSamplerShard`` (which ``Trainer`` puts around every training dataloader) gives worker ``w`` the ``w``-th of
  every N dataloader batches, and TRL's dataloader batch is one card's generation batch; so for every generate
  call the sampler yields worker 0's chunk of its share, then worker 1's, and so on. With one worker it yields
  the stream's positions in order, chunk by chunk. A resume skips whole batches,
  and the layout is a function of the step alone, so a resume, on any number of workers, reads the
  positions an uninterrupted run would.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ludus_core.phases import Refusal
from ludus_core.step_split import check_split, step_share
from ludus_rl import policy


class CardsPlanRefused(Refusal, ValueError):
    """A card's batch numbers do not fit the recipe's step on this number of cards: a refusal, one line."""


@dataclass(frozen=True)
class CardsPlan:
    """How one optimizer step of P prompts x G samples maps onto N workers, each card's numbers its own.

    ``micro_batch`` and ``generation_batch`` are per card (completions per forward and backward, and per generate
    call); ``gradient_accumulation_steps``, ``steps_per_generation`` and ``generate_calls_per_step`` are per worker.
    TRL counts its generation batch over every process, so ``trl_arguments`` gives it ``generation_batch`` times the
    workers.
    """

    workers: int
    prompts_per_step: int
    samples_per_prompt: int
    completions_per_step: int
    prompts_per_worker: int
    completions_per_worker: int
    micro_batch: int
    generation_batch: int
    gradient_accumulation_steps: int
    steps_per_generation: int
    generate_calls_per_step: int

    def trl_arguments(self) -> dict[str, int]:
        """The batch settings of TRL's ``GRPOConfig`` for this plan (trl 1.18.2: the generation batch is global,
        micro-batch and accumulation per process, ``grpo_config.py`` ``__post_init__``)."""
        return {"per_device_train_batch_size": self.micro_batch,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "generation_batch_size": self.generation_batch * self.workers,
                "num_generations": self.samples_per_prompt}


def fitting_generation_batches(completions_per_worker: int, samples_per_prompt: int, micro_batch: int) -> list[int]:
    """Every per-card generation batch that fits: a multiple of the group and of the micro-batch that divides a worker's step.

    Such a batch is ``unit * k`` for ``unit`` the least common multiple of the two and ``k`` a divisor of the worker's
    completions over ``unit`` (none when ``unit`` does not divide them), so the divisors are found by trial up to the
    square root, not by walking every multiple up to the worker's completions: a recipe's numbers can be very large
    (a walk over every multiple would then not end in any useful time), and the limits validation puts on them,
    checked first, bound them.
    """
    unit = math.lcm(samples_per_prompt, micro_batch)
    if completions_per_worker % unit:
        return []
    whole = completions_per_worker // unit
    small = [k for k in range(1, math.isqrt(whole) + 1) if whole % k == 0]
    return [unit * k for k in sorted(set(small) | {whole // k for k in small})]


def cards_plan(*, prompts_per_step: int, samples_per_prompt: int, micro_batch: int, generation_batch: int | None,
               workers: int, profile: str) -> CardsPlan:
    """The plan of one step on ``workers`` cards, or one line refusing it (for validation, before anything runs).

    In order: the step's prompts must split evenly over the workers (the library's ``check_split``, whose line names
    the counts that work: 32 prompts on 12 cards are refused, 48 are not; samples per prompt need not divide, a group
    stays whole on one worker); then, per card, the generation batch (a worker's whole share when the profile names
    none, as on one card) must hold whole groups, be a whole number of micro-batches, and divide a worker's
    completions per step, which keeps every completion trained on by the weights that sampled it. The lines name the
    profile, the cards and the numbers, and the generation batches that would fit.
    """
    per_worker = check_split(prompts_per_step, workers, "prompts")
    completions = prompts_per_step * samples_per_prompt
    worker_completions = per_worker * samples_per_prompt
    generation = generation_batch or worker_completions
    cards = f"{workers} card{'s' if workers != 1 else ''}"
    where = f"batch plan for {prompts_per_step} prompts x {samples_per_prompt} samples on {cards} of profile {profile!r}"
    def fits() -> str:  # only a refusal names them
        return ", ".join(map(str, fitting_generation_batches(worker_completions, samples_per_prompt, micro_batch))) or "none"

    if generation % samples_per_prompt:
        raise CardsPlanRefused(f"{where}: rl_generation_batch ({generation}) is not a multiple of samples per prompt "
                               f"({samples_per_prompt}): a generate call holds whole groups; the generation batches that fit: {fits()}")
    if generation % micro_batch:
        raise CardsPlanRefused(f"{where}: rl_generation_batch ({generation}) is not a multiple of rl_micro_batch "
                               f"({micro_batch}); the generation batches that fit: {fits()}")
    if worker_completions % generation:
        raise CardsPlanRefused(f"{where}: each card's {worker_completions} completions per step are not a multiple of "
                               f"rl_generation_batch ({generation}); the generation batches that fit: {fits()}")
    return CardsPlan(workers, prompts_per_step, samples_per_prompt, completions, per_worker, worker_completions,
                     micro_batch, generation, worker_completions // micro_batch, generation // micro_batch,
                     worker_completions // generation)


def stream_rows(rows: Sequence[Mapping], stream, *, steps: int, prompts_per_step: int) -> list[dict]:
    """The training dataset as one row per stream position: row ``i`` is the task at position ``i``, with its position.

    ``rows`` are the tasks' dataset rows (``train.task_rows``': prompt and task id), in task order; ``stream`` is
    the run's ``train.PromptStream`` (anything with ``positions(start, count)``), the one home of the prompt order.
    The dataset covers the run's ``steps`` x ``prompts_per_step`` positions. A row that already has the position
    column is refused, so the column cannot shadow a field of the data.
    """
    column = policy.STREAM_POSITION_COLUMN
    if any(column in row for row in rows):
        raise ValueError(f"the tasks' rows already hold a column named {column!r}")
    order = stream.positions(0, steps * prompts_per_step)
    return [{**rows[index], column: position} for position, index in enumerate(order)]


def dev_block(items: int, worker: int, workers: int) -> slice:
    """Worker ``worker``'s contiguous block of a dev subset of ``items``, the first ``items % workers`` blocks one larger.

    The dev evaluation of RL is shared out between the workers and gathered: it
    is greedy, so an item's result does not depend on where it runs, and the split allows a remainder (200 or 500 dev
    items on 12 cards). Blocks in rank order are the subset in its order, every item once; with one worker, all of it.
    """
    if not 0 <= worker < workers:
        raise ValueError(f"worker {worker} of {workers}")
    q, r = divmod(items, workers)
    start = worker * q + min(worker, r)
    return slice(start, start + q + (1 if worker < r else 0))


def worker_positions(step: int, worker: int, workers: int, prompts_per_step: int) -> list[int]:
    """The stream positions worker ``worker`` of ``workers`` trains on at optimizer step ``step``: its ``step_share``."""
    return step_share(list(range(step * prompts_per_step, (step + 1) * prompts_per_step)), worker, workers)


class ShareSampler:
    """The stream dataset's positions in the order that hands every worker its share of every step (the module doc).

    For each step and each of a worker's generate calls (``plan.generate_calls_per_step``), the chunk of
    ``plan.generation_batch / G`` prompts of every worker's share, worker 0's first, each chunk ``repeat_count``
    times (TRL's ``num_iterations x steps_per_generation``: its dataloader serves one generation batch per micro-step
    and generates on the first of them), each prompt G times in a row. The run is one Trainer epoch.
    """

    def __init__(self, plan: CardsPlan, *, steps: int, repeat_count: int):
        if steps < 1 or repeat_count < 1:
            raise ValueError(f"a sampler needs at least one step and one repeat, not {steps} and {repeat_count}")
        self.plan, self.steps, self.repeat_count = plan, steps, repeat_count

    def set_epoch(self, epoch: int) -> None:
        """The whole stream is Trainer epoch 0; any other epoch means the step count was not ours."""
        if epoch != 0:
            raise RuntimeError(f"the prompt stream is one Trainer epoch of {self.steps} steps; epoch {epoch} was requested")

    def __iter__(self):
        plan = self.plan
        chunk = plan.generation_batch // plan.samples_per_prompt
        for step in range(self.steps):
            shares = [worker_positions(step, w, plan.workers, plan.prompts_per_step) for w in range(plan.workers)]
            for start in range(0, plan.prompts_per_worker, chunk):
                for _ in range(self.repeat_count):
                    for share in shares:
                        for position in share[start:start + chunk]:
                            for _ in range(plan.samples_per_prompt):
                                yield position

    def __len__(self) -> int:
        return self.steps * self.plan.completions_per_step * self.repeat_count
