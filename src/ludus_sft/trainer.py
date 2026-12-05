"""The SFT stage's Trainer pieces: its arguments, its seeded trainer and sampler, the collator, validation loss.

Every caller of these is in the SFT pipeline. What every
training stage shares (model loading, ``run_arguments``, ``StampSafeSave``, the stop and
checkpoint callbacks, stamps, retention, ``write_final``) lives in ``ludus_core.stage``.

* ``training_arguments``: the SFT Trainer's arguments, the shared part from
  ``stage.run_arguments`` plus the recipe's optimisation settings.
* ``EpochSeededLengthSampler`` and ``SeededTrainer``: a length-grouped data order that depends
  only on (seed, epoch), so a resumed run sees exactly the order the uninterrupted one would.
* ``StepPlan``, ``StepBatchSampler``, ``StepCollator`` and ``StepBatch``: with a token budget one
  loader item a step, its micro-batches packed within the budget, which ``SeededTrainer`` trains in turn.
* ``EpochSeededShuffle`` and ``order_sampler``: the recipe's order of examples, shuffled or grouped.
* ``create_optimizer``: the optimizer training would build, for the probe (not part of this snapshot).
* ``PaddingCollator``: right padding of ids and labels, with the attention mask from true lengths.
* ``ValidationLoss``: the token-weighted held-out loss every ``eval_every_steps`` steps.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import BatchRebalanceSampler

from ludus_core import policy as core_policy
from ludus_core import agree, runs, workers
from ludus_core.stage import StageTrainerMixin, run_arguments
from ludus_sft import cards, packing, policy, train_loss
# The rules live in config.py; card_accumulation, the one-card and several-card rule without a budget, is re-exported.
from ludus_sft.config import SFTConfig, SFTHardware, card_accumulation, step_accumulation  # noqa: F401


# ---------------------------------------------------------------------------------------
# Accumulation and TrainingArguments
# ---------------------------------------------------------------------------------------


def training_arguments(sft: SFTConfig, hardware: SFTHardware, run: runs.Run) -> TrainingArguments:
    """Build the SFT Trainer's arguments from the merged config and the run directory.

    The shared part comes from ``run_arguments``. The accumulation is each card's micro-batches
    of its share of the step (``config.card_accumulation``) for the number of workers this process
    is one of (``ludus_core.workers.worker_count``: 1 outside a run of several workers, so one card
    is exactly as before). ``remove_unused_columns`` is off so the
    length-grouped sampler can read the cache's precomputed ``length`` column; the collator
    picks the model inputs itself. transformers' filter that hides a non-finite loss from the
    log is off (``ludus_core.policy.LOG_NONFINITE_LOSS_FILTERED``), so the library's
    ``stage.NonFiniteStop`` sees it.
    """
    train = sft.train
    micro = hardware.sft_micro_batch
    return TrainingArguments(
        **run_arguments(hardware, run, seed=train.seed, log_every_steps=train.log_every_steps),
        per_device_train_batch_size=card_batch(train.effective_batch, hardware),
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=step_accumulation(train.effective_batch, hardware, workers.worker_count()),
        num_train_epochs=train.epochs,
        max_steps=train.max_steps,
        learning_rate=train.learning_rate,
        lr_scheduler_type=train.lr_scheduler,
        warmup_steps=train.warmup_ratio,  # transformers 5.23: a float in [0, 1) is a ratio
        weight_decay=train.weight_decay,
        max_grad_norm=clipping_norm(train),
        train_sampling_strategy=policy.SFT_SAMPLING_STRATEGY,
        length_column_name=policy.LENGTH_COLUMN,
        remove_unused_columns=False,
        include_num_input_tokens_seen=policy.TOKENS_SEEN_MODE,
        logging_nan_inf_filter=core_policy.LOG_NONFINITE_LOSS_FILTERED,  # the loss logged is the loss
        data_seed=train.seed,
        **several_workers_arguments(),
    )


def card_batch(effective_batch: int, hardware: SFTHardware) -> int:
    """The Trainer's ``per_device_train_batch_size``: the profile's micro-batch, as always; with a token budget a card's share of the step, the examples it takes in its one loader item a step, so the Trainer's own
    throughput figures (``train_samples_per_second``) count the step's examples. No loader reads it: the stage's
    batch samplers say what each item holds."""
    if hardware.sft_micro_batch_tokens is None:
        return hardware.sft_micro_batch
    return effective_batch // workers.worker_count()


def several_workers_arguments() -> dict:
    """What only a run on several workers sets in the Trainer's arguments; nothing on one card, whose arguments stay as
    they were. Buffers are not broadcast between workers (``ddp_broadcast_buffers`` off); our models' buffers
    are constants, each worker keeps its own, and a model whose buffers training changes is refused there
    (the library's ``stage.refuse_changing_buffers``)."""
    if workers.worker_count() == 1:
        return {}
    return {"ddp_broadcast_buffers": policy.SEVERAL_WORKERS_BROADCAST_BUFFERS}


def clipping_norm(train) -> float:
    """The Trainer's ``max_grad_norm`` for a recipe: its own norm, or transformers' value for no clipping when it names none.

    A recipe's ``max_grad_norm: null`` means no clipping (``config.SFTTrainConfig``); the Trainer
    spells that ``policy.NO_CLIPPING_MAX_GRAD_NORM``.
    """
    return train.max_grad_norm if train.max_grad_norm is not None else policy.NO_CLIPPING_MAX_GRAD_NORM


# ---------------------------------------------------------------------------------------
# Trainer with a resumable data order
# ---------------------------------------------------------------------------------------


class EpochSeededLengthSampler(torch.utils.data.Sampler):
    """Length-grouped example order that depends only on (seed, epoch).

    transformers' LengthGroupedSampler draws its shuffle from torch's global RNG when an
    epoch's iterator is created. On resume the Trainer restores the RNG only after that, so
    the rest of the interrupted epoch would see a different order than the original run, and
    the final weights would differ. Seeding each epoch's shuffle
    from (seed, epoch) makes the data position restorable exactly. The Trainer and
    accelerate call ``set_epoch`` before every epoch, the resumed one included.

    This order is the definition of every step on any number of cards: several workers each take their share of it through ``CardBatchSampler``.
    """

    def __init__(self, lengths: list[int], batch_size: int, seed: int):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's order the next iteration yields."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.lengths)

    def __iter__(self):
        from transformers.trainer_pt_utils import get_length_grouped_indices

        generator = torch.Generator().manual_seed(self.seed * core_policy.EPOCH_SEED_STRIDE + self.epoch)
        return iter(get_length_grouped_indices(self.lengths, self.batch_size, generator=generator))


class EpochSeededShuffle(torch.utils.data.Sampler):
    """A shuffled example order that depends only on (seed, epoch): the recipe's order ``shuffled``.

    A permutation of the training split drawn from its own generator, seeded as ``EpochSeededLengthSampler``'s is
    (``seed * EPOCH_SEED_STRIDE + epoch``), never from torch's global random state, so a resume sees exactly the order
    the uninterrupted run would, and every worker computes the same order whatever their number. Steps are its
    consecutive runs of the recipe's examples, as with the length-grouped order; with a token budget a
    shuffled step is still packed efficiently, because packing sorts inside the step.
    """

    def __init__(self, lengths, seed: int):
        self.count = len(lengths)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's order the next iteration yields."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * core_policy.EPOCH_SEED_STRIDE + self.epoch)
        return iter(torch.randperm(self.count, generator=generator).tolist())


def order_sampler(order: str, lengths, effective_batch: int, seed: int):
    """The one-card order of a recipe's examples for (seed, epoch): ``EpochSeededLengthSampler`` for ``length_grouped``
    (exactly as before), ``EpochSeededShuffle`` for ``shuffled``."""
    if order == "shuffled":
        return EpochSeededShuffle(lengths, seed)
    if order != policy.DEFAULT_SFT_ORDER:
        raise ValueError(f"unknown order {order!r}; the orders: {', '.join(policy.SFT_ORDERS)}")
    return EpochSeededLengthSampler(lengths, effective_batch, seed)


class CardBatchSampler(BatchRebalanceSampler):
    """One worker's micro-batches of every step on several cards: its share of the one-card order.

    The order is ``EpochSeededLengthSampler``'s, the one-card order for (seed, epoch), cut into the
    recipe's steps; this worker's part of each is ``cards.worker_batches``' (the library's
    ``step_split.step_share`` for a full step, ``cards.step_shares``' rule for an epoch's short last step, an
    empty micro-batch when it has none of it). It is a ``BatchRebalanceSampler`` only so that
    transformers 5.23 passes it to the data loader as its ``batch_sampler`` and switches off
    accelerate's re-sharding of it (``Trainer._get_dataloader``, read in the installed source): it is
    already this worker's, and its micro-batches may differ in size. None of that class's balancing
    is used (its constructor is not called); every worker computes the same order from the same seed.
    """

    def __init__(self, lengths: list[int], effective_batch: int, seed: int, *, micro: int, workers: int, worker: int,
                 order: str = policy.DEFAULT_SFT_ORDER):
        torch.utils.data.Sampler.__init__(self)
        self.order = order_sampler(order, lengths, effective_batch, seed)
        self.effective_batch, self.micro, self.workers, self.worker = effective_batch, micro, workers, worker

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's order the next iteration takes its shares of (the Trainer calls it every epoch)."""
        self.order.set_epoch(epoch)

    def __len__(self) -> int:
        return cards.worker_batch_count(len(self.order), self.effective_batch, self.micro, self.workers, self.worker)

    def __iter__(self):
        return iter(cards.worker_batches(list(self.order), self.effective_batch, self.micro, self.workers, self.worker))


@dataclass(frozen=True)
class StepPlan:
    """What a step is, for ``SeededTrainer``: the recipe's examples a step, and the profile's token budget (or None).

    ``token_budget`` set (``sft_micro_batch_tokens``): each card's share of every step is packed into
    micro-batches within it, one loader item a step (``StepBatchSampler``, ``StepCollator``, ``StepBatch``). None:
    the Trainer's own micro-batches, exactly as before.
    """

    effective_batch: int
    token_budget: int | None = None
    order: str = policy.DEFAULT_SFT_ORDER  # the recipe's order of examples (order_sampler)


def step_plan(sft: SFTConfig, hardware: SFTHardware) -> StepPlan:
    """The step plan of a run's recipe and profile (``StepPlan``)."""
    return StepPlan(sft.train.effective_batch, hardware.sft_micro_batch_tokens, sft.train.order)


class StepBatch(list):
    """One worker's micro-batches of one optimizer step under a token budget: the loader's item for a step.

    With a budget the number of micro-batches in a step varies with its examples' lengths, so the Trainer is given one
    item a step (``gradient_accumulation_steps`` 1: the step, the resume position, the epoch figure and the timed
    checkpoint count steps, never micro-batches) and ``SeededTrainer.training_step`` runs its micro-batches. A ``list``
    of collated micro-batches; a ``FillerBatch`` alone when the worker has no example of the step.
    """


class StepBatchSampler(BatchRebalanceSampler):
    """One worker's share of every step, one item a step, under a token budget.

    The order is the one-card order (``order``, for the run's seed and the epoch), cut into the recipe's steps; this
    worker's part of each is ``cards.step_shares``' (the whole step on one card; the library's ``step_share`` for a
    full step on several, its own rule for an epoch's short last step), yielded as one list of indices, which
    ``StepCollator`` packs. A ``BatchRebalanceSampler`` only so the Trainer hands it to the loader as its batch
    sampler and switches off accelerate's re-sharding, as ``CardBatchSampler`` is.
    """

    def __init__(self, order, effective_batch: int, *, workers: int, worker: int):
        torch.utils.data.Sampler.__init__(self)
        self.order, self.effective_batch, self.workers, self.worker = order, effective_batch, workers, worker

    def set_epoch(self, epoch: int) -> None:
        """Choose which epoch's order the next iteration takes its steps from (the Trainer calls it every epoch)."""
        self.order.set_epoch(epoch)

    def __len__(self) -> int:
        return -(-len(self.order) // self.effective_batch)  # the epoch's steps, the last one short

    def __iter__(self):
        order = list(self.order)
        for start in range(0, len(order), self.effective_batch):
            step = order[start:start + self.effective_batch]
            yield cards.step_shares(step, self.workers, self.effective_batch)[self.worker]


@dataclass(frozen=True)
class StepCollator:
    """A worker's share of a step, packed into micro-batches within the token budget (``packing.pack_step``), each
    collated by ``collate`` (the stage's ``PaddingCollator``, whose padding multiple ``multiple`` is): a ``StepBatch``.
    An empty share is ``collate([])``, the filler pass."""

    collate: Callable
    token_budget: int
    multiple: int = policy.PAD_TO_MULTIPLE_OF

    def __call__(self, examples: list[dict]) -> StepBatch:
        if not examples:
            return StepBatch([self.collate([])])
        lengths = [len(example["input_ids"]) for example in examples]
        return StepBatch(self.collate([examples[i] for i in batch])
                         for batch in packing.pack_step(lengths, self.token_budget, self.multiple))


def micro_batches(items) -> list:
    """The micro-batches of a step's loader items: each ``StepBatch``'s, or the item itself."""
    return [batch for item in items for batch in (item if isinstance(item, StepBatch) else [item])]


class SeededTrainer(StageTrainerMixin, Trainer):
    """transformers' Trainer with an exactly resumable data order, stamp-safe saves and a whole-run summary loss.

    Three changes to the library's behaviour: the length-grouped sampler is replaced by
    ``EpochSeededLengthSampler``, saves are stamp-safe, and a resumed session's end-of-training
    record reports the whole run's training loss, not only its own steps' (``log``,
    ``ludus_sft.train_loss``). The library's ``stage.StageTrainerMixin`` comes first: it
    is ``StampSafeSave`` with the agreed step end and the random-state notice, so on several workers
    every step's save and stop is agreed before the Trainer acts on it; with one worker it behaves
    exactly as ``StampSafeSave`` alone.
    """

    def __init__(self, *args, step_plan: StepPlan | None = None, **kwargs):
        """The Trainer, told what a step is (``StepPlan``); without one (the probe's optimizer), the Trainer's own steps."""
        self.step_plan = step_plan
        super().__init__(*args, **kwargs)
        if self.token_budget is not None and not self.model_accepts_loss_kwargs:
            from ludus_sft.config import ConfigError

            raise ConfigError("a token budget (sft_micro_batch_tokens) needs a model that takes the step's token count "
                              "(transformers' model_accepts_loss_kwargs): without it each micro-batch's mean would be "
                              "weighted alike, and the packed update would not be the recipe's")

    @property
    def token_budget(self) -> int | None:
        """The run's padded tokens a micro-batch, or None."""
        return None if self.step_plan is None else self.step_plan.token_budget

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """The library's log, with a resumed session's end-of-training record speaking for the whole run.

        The record is the one log that holds ``train_loss``. A session is a resume when it
        started past step 0 (the library's ``_initial_global_step``, the step it counts this
        call's steps from). Every other record, and a first session's summary, is logged as
        the library wrote it.
        """
        if policy.TRAIN_LOSS_KEY in logs and getattr(self, "_initial_global_step", 0) > 0:
            logs = train_loss.whole_run_record(logs, self.state.log_history, self.state.global_step)
        super().log(logs, start_time)

    def _get_train_sampler(self, train_dataset=None):
        if self.args.train_sampling_strategy != policy.SFT_SAMPLING_STRATEGY:
            return super()._get_train_sampler(train_dataset)
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        order = self.step_plan.order if self.step_plan is not None else policy.DEFAULT_SFT_ORDER
        lengths = dataset[self.args.length_column_name]
        if self.token_budget is not None:  # one item a step, on any number of cards
            batch = self.step_plan.effective_batch
            self._card_sampler = StepBatchSampler(order_sampler(order, lengths, batch, seed), batch,
                                                  workers=self.args.world_size, worker=self.args.process_index)
            return self._card_sampler
        if self.args.world_size == 1:  # one card: the order and its batches exactly as they always were
            return order_sampler(order, lengths, self.args.train_batch_size * self.args.gradient_accumulation_steps, seed)
        micro = self.args.per_device_train_batch_size
        self._card_sampler = CardBatchSampler(lengths, micro * self.args.gradient_accumulation_steps * self.args.world_size,
                                              seed, micro=micro, workers=self.args.world_size,
                                              worker=self.args.process_index, order=order)
        return self._card_sampler

    def get_train_dataloader(self):
        """The Trainer's loader; with a token budget, its collator packs each step's share (``StepCollator``)."""
        if self.token_budget is None:
            return super().get_train_dataloader()
        collate = self.data_collator
        self.data_collator = StepCollator(collate, self.token_budget)
        try:
            return super().get_train_dataloader()
        finally:
            self.data_collator = collate

    def _get_num_items_in_batch(self, batch_samples: list, device):
        """The step's supervised tokens, counted over each ``StepBatch``'s micro-batches (and every worker's) as the
        library counts them over its own micro-batches: the step's loss is their sum divided by this."""
        return super()._get_num_items_in_batch(micro_batches(batch_samples), device)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """One micro-batch as the library trains it; a ``StepBatch``'s micro-batches one after another.

        Each micro-batch's loss is its supervised tokens' sum divided by the step's count (``num_items_in_batch``), its
        backward adds to the gradient, and only the last one's backward is synchronised between workers (DDP's
        ``no_sync`` for the others, accelerate's ``no_sync``: nothing on one card), so a worker may run as many
        micro-batches as its share needs: one all-reduce a step whatever the count. The step's loss is their sum.
        """
        if not isinstance(inputs, StepBatch):
            return super().training_step(model, inputs, num_items_in_batch)
        losses = []
        for index, batch in enumerate(inputs):
            last = index == len(inputs) - 1
            with contextlib.nullcontext() if last else self.accelerator.no_sync(model):
                losses.append(super().training_step(model, batch, num_items_in_batch))
        return torch.stack(losses).sum()

    def floating_point_ops(self, inputs) -> int:
        """The library's estimate of a micro-batch's operations; a ``StepBatch``'s is its micro-batches' sum."""
        if isinstance(inputs, StepBatch):
            return sum(super(SeededTrainer, self).floating_point_ops(batch) for batch in inputs)
        return super().floating_point_ops(inputs)

    def _track_num_input_tokens(self, inputs):
        """The library's count of tokens seen, leaving out a filler pass's pad token.

        A ``FillerBatch`` adds nothing, but still takes part in the workers' gather of the count, as every micro-batch
        does (transformers 5.23 gathers it at each one), so the workers stay in step. Every other micro-batch is
        counted as the library counts it (``policy.TOKENS_SEEN_MODE``, its attention mask). One card has no filler.
        """
        if isinstance(inputs, StepBatch) and self.args.include_num_input_tokens_seen != "no":
            # One gather a step (the workers' micro-batch counts may differ), of its real examples' tokens.
            counted = sum(int(batch["attention_mask"].sum()) for batch in inputs if not isinstance(batch, FillerBatch))
            tokens = torch.tensor(counted, device=self.args.device, dtype=torch.int64)
            self.state.num_input_tokens_seen += self.accelerator.gather(tokens).sum().item()
            return
        if isinstance(inputs, FillerBatch) and self.args.include_num_input_tokens_seen != "no":
            nothing = torch.zeros((), device=self.args.device, dtype=torch.int64)
            self.state.num_input_tokens_seen += self.accelerator.gather(nothing).sum().item()
            return
        super()._track_num_input_tokens(inputs)

    def _run_epoch(self, **kwargs):
        """The library's pass over one epoch, with this trainer's step sampler told the epoch first.

        transformers 5.23 calls this once per epoch with keyword arguments (``_inner_training_loop``, read in the
        installed source) and then reaches the sampler's ``set_epoch`` through the loader's wrappers. On a resume
        it first wraps the loader in accelerate's ``SkipBatchSampler`` (``skip_first_batches``), and that call no
        longer reaches a step sampler two wrappers down, so a run resumed in a later epoch would take the first epoch's
        order. So the epoch is set here, from the loop's own number, on whichever step sampler ``_get_train_sampler``
        made: a ``StepBatchSampler`` under a token budget, on one card as on several, or a ``CardBatchSampler`` for
        fixed micro-batches on several cards. Only fixed micro-batches on one card (no token budget) use no step
        sampler, the Trainer taking ``order_sampler``'s order itself: there this changes nothing.
        """
        card_sampler = getattr(self, "_card_sampler", None)
        if card_sampler is not None:
            card_sampler.set_epoch(kwargs["epoch"])
        return super()._run_epoch(**kwargs)


def create_optimizer(model, args: TrainingArguments):
    """The optimizer a training stage would build for ``model`` under ``args``.

    Built by the Trainer's own ``create_optimizer`` (same class, same decay groups) on a
    SeededTrainer, so the probe measures the optimizer training will actually use.
    """
    return SeededTrainer(model=model, args=args).create_optimizer()


# ---------------------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PaddingCollator:
    """Right-pad a batch of SFT examples: ids with the pad id, labels with the ignore index.

    Reads only ``input_ids`` and ``labels`` from each example (the cache's other columns
    are bookkeeping) and builds the attention mask from the true lengths, so padding is
    never attended to, never trained on and never counted as a token seen.
    """

    pad_id: int
    ignore_index: int = core_policy.IGNORE_INDEX
    pad_to_multiple_of: int = policy.PAD_TO_MULTIPLE_OF

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        if not examples:  # a worker's part of a short step with no example in it (cards.worker_batches)
            return self.empty()
        longest = max(len(ex["input_ids"]) for ex in examples)
        width = -(-longest // self.pad_to_multiple_of) * self.pad_to_multiple_of
        ids = torch.full((len(examples), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(examples), width), self.ignore_index, dtype=torch.long)
        mask = torch.zeros((len(examples), width), dtype=torch.long)
        for row, ex in enumerate(examples):
            n = len(ex["input_ids"])
            if len(ex["labels"]) != n:
                raise ValueError("an example's labels and input_ids differ in length")
            ids[row, :n] = torch.as_tensor(ex["input_ids"], dtype=torch.long)
            labels[row, :n] = torch.as_tensor(ex["labels"], dtype=torch.long)
            mask[row, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    def empty(self) -> "FillerBatch":
        """A micro-batch with no token to learn: one pad token, attended, its label the ignore index.

        On several cards a worker that has no example of an epoch's short last step still takes part in
        it (its peers' gradient is averaged with its own, which is zero), so the update is the one-card
        update: the step's loss is divided by its supervised tokens counted over every worker, and this
        adds none. It is a ``FillerBatch``, so the count of tokens seen leaves its pad token out.
        """
        return FillerBatch(input_ids=torch.full((1, 1), self.pad_id, dtype=torch.long),
                           labels=torch.full((1, 1), self.ignore_index, dtype=torch.long),
                           attention_mask=torch.ones((1, 1), dtype=torch.long))


class FillerBatch(dict):
    """A micro-batch that holds no example: run only so a worker takes part in a step it has no example of.

    A worker whose share of an epoch's short last step is empty, or needs fewer micro-batches than its peers', still
    runs forward and backward passes so the step's collectives meet. Its one pad token has the ignore index as its
    label, so it adds nothing to the loss or to the step's count of supervised tokens; and since it is of this type,
    ``SeededTrainer`` leaves it out of the logged count of tokens seen (the count is of the examples a run
    trained on). A ``dict`` in every other way: the Trainer, accelerate and the model read it as one, and both keep
    the type when they move a batch to its device (``type(batch)(...)``, read in their installed sources).
    """


# ---------------------------------------------------------------------------------------
# Validation loss
# ---------------------------------------------------------------------------------------


class ValidationLoss(TrainerCallback):
    """Token-weighted validation loss every ``every`` steps and at the last step.

    Runs ``measure`` (the SFT stage passes ``ludus_sft.val_loss.validation_loss``: total NLL
    over all supervised held-out tokens divided by their count) on the held-out split, writes
    it to metrics.jsonl as an ``eval`` record and to the Trainer's log history, which
    checkpoints carry, so a resumed run's summary still sees the evaluations made before
    the stop. The measure is passed in.

    On several workers the first worker measures on its own card and
    writes the record (``runs.is_writer``), and every other worker waits for it at a barrier at the
    same step; the first worker's log history, the one its checkpoints carry, holds the record. An
    evaluation is due by the step's number alone, the same in every worker, and reads no stop flag,
    a worker's own or the agreed one: so every worker enters the wait at a step or none does.
    """

    def __init__(self, run: runs.Run, examples, collate, every: int, batch_size: int, autocast_bf16: bool, measure: Callable):
        self.run = run
        self.examples = examples
        self.collate = collate
        self.every = every
        self.batch_size = batch_size
        self.autocast_bf16 = autocast_bf16
        self.measure = measure

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.every == 0 or state.global_step >= state.max_steps:
            if runs.is_writer():  # the first worker's card alone; with one card, the one process
                result = self.measure(model, self.examples, self.collate, self.batch_size, autocast_bf16=self.autocast_bf16)
                record = {"step": state.global_step, "eval_loss": result.loss, "eval_tokens": result.tokens,
                          "eval_examples": result.examples}
                state.log_history.append(dict(record))
                runs.append_metrics(self.run, {"kind": "eval", "epoch": state.epoch, **record})
            agree.barrier()  # the other workers wait for it at the same step (nothing with one worker)
        return control
