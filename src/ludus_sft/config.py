"""The SFT pipeline's configuration: its recipe and its hardware profile, registered with the shared loader.

``ludus_core.config`` loads, layers and validates YAML (``inherit:``, ``key=value``
overrides, strict types); it knows a section kind only once a pipeline registers it.
This module holds the dataclasses of the SFT recipe
and the SFT hardware profile, and registers both when it is imported:

* ``sft``: ``SFTConfig``, one recipe (data, filters, decontamination, cut, holdout, training);
* ``sft_hardware``: ``SFTHardware``, the shared profile fields (on the library's several-card base,
  ``config.CardsHardwareConfig``) plus ``sft_micro_batch``. The
  kind has the pipeline's name so that both pipelines can be imported in one
  process; what a user sees still says ``hardware``.

**Decontamination names the benchmark**. A recipe says ``benchmark: gsm8k`` and ``split: test``; the pinned
source (repository, configuration, revision) comes from ``ludus_core.benchmarks``, the one
home both pipelines read, so the GSM8K test set SFT removes is by construction the one RL
evaluates on. The resolved source is kept in the recipe as ``decontam.source``: a run's
config.yaml and provenance record the exact revision, and a stored source that
differs from the pin is refused rather than silently replaced.

**A recipe's batch shape is checked against the profile when both are loaded**: ``check_batch_shape``, which the stage's sections run as they are built,
so a mismatched pair refuses before any run directory or data build.

**A model is named by a file or by a shipped name**:
``model_config_file`` turns a ``--model`` value into the model config file it names.

**Everything a run would trip on later is refused as the configuration is built**: every seed through the library's ``check_seed`` (0 to 2**32 - 1), and a
recipe's name through ``check_directory_name``, because it names the data cache's directory.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

from ludus_core import benchmarks, models
from ludus_core import config as core_config
from ludus_core import policy as core_policy
from ludus_core.config import (CardsHardwareConfig, ConfigError, DatasetSource, LoraConfig, _check_choice,
                               _check_non_negative, _check_positive, check_seed)
from ludus_sft import policy

# The section kinds this pipeline registers.
SFT_KIND = "sft"
HARDWARE_KIND = "sft_hardware"


@dataclass(frozen=True)
class SFTFilters:
    """Row filters applied before tokenisation. Each rule is counted separately."""

    drop_sources: tuple[str, ...]
    drop_empty_assistant: bool


@dataclass(frozen=True)
class DecontamConfig:
    """Which benchmark's questions must not appear in SFT data: named by benchmark, pinned by the core.

    ``benchmark`` and ``split`` name a pin of ``ludus_core.benchmarks``; ``source`` is the
    pinned split they resolve to. A recipe leaves ``source`` out and it is filled in here; a
    stored config (a run's config.yaml) carries it, and it must equal the pin, so a moved pin
    refuses to load instead of quietly decontaminating against another test set.
    """

    benchmark: str
    split: str
    field: str
    expected_rows: int
    # A user turn sharing any run of this many consecutive words with a benchmark question
    # is dropped too, which catches near-verbatim quotes that whole-question containment misses.
    ngram_words: int
    source: DatasetSource | None = None

    def __post_init__(self) -> None:
        if self.ngram_words < 2:
            raise ConfigError(f"ngram_words must be at least 2, got {self.ngram_words}")
        _check_positive("expected_rows", self.expected_rows)
        pinned = benchmarks.source(self.benchmark, self.split)
        if self.source is None:
            object.__setattr__(self, "source", pinned)
        elif self.source != pinned:
            raise ConfigError(f"decontam.source {self.source} is not the pin of benchmark {self.benchmark!r} "
                              f"split {self.split!r} ({pinned}); the benchmark's pin lives in ludus_core.benchmarks")


@dataclass(frozen=True)
class SampleConfig:
    """A seeded sample: ``size`` rows drawn with ``seed``."""

    size: int
    seed: int

    def __post_init__(self) -> None:
        _check_positive("sample size", self.size)
        _check_non_negative("sample seed", self.seed)  # a negative seed is refused first, in this check's words
        check_seed("sample seed", self.seed)  # then the library's one range: a seed every generator takes


@dataclass(frozen=True)
class SFTTrainConfig:
    """SFT optimisation hyperparameters: starting points to sweep, not tuned values.

    ``max_grad_norm`` is the gradient norm the Trainer clips to; ``None`` (``null`` in a recipe)
    turns clipping off, as the Allen Institute's SFT of OLMo 2 1B trains.
    A number must be positive: 0.0 stays refused, since a mistyped clip should not silently mean
    none (``trainer.clipping_norm`` hands transformers its own value for off).
    """

    epochs: float
    max_steps: int  # -1: run for `epochs`; a positive value caps the optimizer steps
    learning_rate: float
    lr_scheduler: str
    warmup_ratio: float
    weight_decay: float
    max_grad_norm: float | None  # None: no gradient clipping
    effective_batch: int
    eval_every_steps: int  # validation loss on the holdout every N optimizer steps
    log_every_steps: int
    seed: int
    # The order of examples, one of policy.SFT_ORDERS; left out of the recipe's data at its default, so every
    # recipe that names none keeps its stored configuration and fingerprint.
    order: str = dataclasses.field(default=policy.DEFAULT_SFT_ORDER, metadata={core_config.OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        _check_positive("effective_batch", self.effective_batch)
        _check_positive("epochs", self.epochs)
        _check_positive("learning_rate", self.learning_rate)
        if self.max_grad_norm is not None:
            _check_positive("max_grad_norm", self.max_grad_norm)
        _check_non_negative("weight_decay", self.weight_decay)
        _check_non_negative("seed", self.seed)  # a negative seed is refused first, in this check's words
        check_seed("seed", self.seed)  # then the library's one range: transformers.set_seed takes 0 to 2**32 - 1
        _check_choice("lr_scheduler", self.lr_scheduler, core_policy.LR_SCHEDULERS)
        _check_choice("order", self.order, policy.SFT_ORDERS)
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ConfigError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ConfigError(f"max_steps must be -1 or positive, got {self.max_steps}")
        for key in ("eval_every_steps", "log_every_steps"):
            if getattr(self, key) <= 0:
                raise ConfigError(f"{key} must be positive, got {getattr(self, key)}")


@dataclass(frozen=True)
class SFTConfig:
    """One SFT recipe: the data, how it is filtered and cut, and how it is trained."""

    name: str
    dataset: DatasetSource
    filters: SFTFilters
    decontam: DecontamConfig
    max_len: int
    subset: SampleConfig | None
    holdout: SampleConfig
    train: SFTTrainConfig
    # Optional ordinary LoRA (ludus_core.config.LoraConfig): absent, the recipe trains every weight and the field is
    # left out of its data (config.yaml, fingerprints) entirely. Its
    # settings never enter the data cache (policy.DATA_CACHE_KEYS), which the data command builds without PEFT.
    lora: LoraConfig | None = dataclasses.field(default=None, metadata={core_config.OMITTED_AT_DEFAULT: True})
    # A planted turn is context, never a target:
    # the exact sources whose rows supervise only their LAST assistant turn. A
    # named row's earlier assistant turns keep their tokens in the input and lose their labels
    # (data.context_only_earlier_turns); every other row is encoded as before. Left out of the recipe's data while
    # unset, so every recipe without it keeps its stored configuration, fingerprint, data cache key and encoded
    # examples byte for byte. It is a data setting only:
    # packing, the trainer and the LoRA or QLoRA path read the labels as they always did.
    supervise_last_turn_only: tuple[str, ...] | None = dataclasses.field(
        default=None, metadata={core_config.OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        check_directory_name("name", self.name)  # the data cache's directory is named after the recipe
        if self.max_len <= 0:
            raise ConfigError(f"max_len must be positive, got {self.max_len}")
        check_source_names("supervise_last_turn_only", self.supervise_last_turn_only)
        if self.subset is not None and self.subset.size <= self.holdout.size:
            raise ConfigError(
                f"subset of {self.subset.size} leaves nothing to train on after a "
                f"holdout of {self.holdout.size}"
            )


@dataclass(frozen=True)
class SFTHardware(CardsHardwareConfig):
    """The SFT pipeline's hardware profile: the shared fields, the cards, and the SFT micro-batch.

    ``sft_micro_batch`` must be positive (else ConfigError). A profile carrying the RL pipeline's fields
    (``rl_micro_batch``, ``rl_generation_batch``) refuses to load here, by design.

    **Any number of cards**: the profile derives from the
    library's ``config.CardsHardwareConfig``, so it may name its cards pinned (``gpu:`` with one, as
    always, or ``gpus:`` with a list of UUIDs) or by kind (``gpus:`` with ``count``, ``name`` and
    ``min_memory_mib``, for a rented machine). ``gpus`` is left out of the profile's data while it is
    unset, so every ``gpu:`` and cpu profile is stored, fingerprinted and recorded byte for byte as
    one without the field.
    ``sft_micro_batch`` is a number per card: what one card's memory holds.
    """

    sft_micro_batch: int
    # The padded tokens a micro-batch may hold (width times count); set, a step's examples are packed into micro-batches
    # within it (``ludus_sft/packing.py``). Left out of the profile's data while unset, so every profile without it is
    # stored and fingerprinted as before. ``sft_micro_batch`` then sizes only the dev evaluation's batches.
    sft_micro_batch_tokens: int | None = dataclasses.field(default=None, kw_only=True,
                                                           metadata={core_config.OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sft_micro_batch <= 0:
            raise ConfigError(f"sft_micro_batch must be positive, got {self.sft_micro_batch}")
        budget = self.sft_micro_batch_tokens
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0):
            raise ConfigError(f"sft_micro_batch_tokens must be a positive number of tokens, got {budget!r}")


def check_source_names(what: str, names) -> None:
    """Refuse a list of row sources that is set but names nothing usable: empty, a blank or non-text entry, or a
    name given twice (``supervise_last_turn_only``). Unset (None) is the default and always allowed. The names
    are exact sources, never prefixes: a typo would otherwise silently leave the planted turns supervised, so the data
    path also reports, per name, how many rows it found (``data._build``'s manifest)."""
    if names is None:
        return
    if not names:
        raise ConfigError(f"{what} must name at least one source when it is set (leave it out to supervise every turn)")
    for name in names:
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ConfigError(f"{what} entries must be exact source names, got {name!r}")
    if len(set(names)) != len(names):
        raise ConfigError(f"{what} names a source twice: {list(names)}")


def check_directory_name(what: str, value: str) -> None:
    """Refuse a name that cannot be one component of a directory's name (``policy.RUN_NAME_PATTERN``).

    A recipe's name becomes part of its data cache's directory (``data_cache/sft-<name>-<key>/``),
    as a run's name becomes part of its run directory, so it obeys the same rule: letters,
    digits, ``.``, ``_`` and ``-``, starting with a letter or digit, at most
    ``policy.RUN_NAME_MAX_CHARS``. A ``/`` would nest the cache (``..`` leave the cache root) and a
    NUL or an overlong name would fail only when the directory is made, after the run began.
    """
    if not re.fullmatch(policy.RUN_NAME_PATTERN, value) or len(value) > policy.RUN_NAME_MAX_CHARS:
        raise ConfigError(f"{what} must be 1 to {policy.RUN_NAME_MAX_CHARS} letters, digits, '.', '_' or '-', "
                          f"starting with a letter or digit (it names a directory), got {value!r}")


def gradient_accumulation(effective_batch: int, micro_batch: int) -> int:
    """Micro-batches per optimizer step; the effective batch must be a whole multiple (else a ConfigError: a refusal).

    The rule's one home: the Trainer's arguments read the count from here
    (``trainer.training_arguments``), and ``check_batch_shape`` asks it as the configuration loads.
    """
    if effective_batch % micro_batch:
        raise ConfigError(f"effective batch {effective_batch} is not a multiple of micro-batch {micro_batch}")
    return effective_batch // micro_batch


def card_accumulation(effective_batch: int, micro_batch: int, workers: int) -> int:
    """Micro-batches each card takes per optimizer step: its share of the step in the profile's micro-batches.

    One card: ``gradient_accumulation``, exactly as always. Several: the step stays the recipe's ``effective_batch`` examples, split between the cards by the
    library's one rule (``step_split.check_split``: refused, naming the card counts that work, when
    the count does not divide the step); each card's share must then be a whole number of its
    micro-batches, refused naming the micro-batches that divide it. The Trainer's arguments read the
    count from here (``trainer.training_arguments``).
    """
    if workers == 1:
        return gradient_accumulation(effective_batch, micro_batch)
    from ludus_core import step_split

    share = step_split.check_split(effective_batch, workers, "examples")
    if share % micro_batch:
        fits = ", ".join(str(count) for count in step_split.split_counts(share))
        raise ConfigError(f"a step of {effective_batch} examples over {workers} cards is {share} examples per card, "
                          f"which micro-batch {micro_batch} does not divide; the micro-batches that do: {fits}")
    return share // micro_batch


def step_accumulation(effective_batch: int, hardware: SFTHardware, workers: int) -> int:
    """The Trainer's ``gradient_accumulation_steps`` for a profile on ``workers`` cards; refused when the step cannot be.

    Without a token budget: ``card_accumulation``, each card's share of the step in its micro-batches, exactly as
    before. With one (``sft_micro_batch_tokens``): 1, because the Trainer is given one loader item a step
    (``trainer.StepBatch``: the card's share packed into micro-batches whose number varies with the examples), after
    the library's check that the full step splits over the cards (``step_split.check_split``).
    """
    if hardware.sft_micro_batch_tokens is None:
        return card_accumulation(effective_batch, hardware.sft_micro_batch, workers)
    if workers > 1:
        from ludus_core import step_split

        step_split.check_split(effective_batch, workers, "examples")
    return 1


def check_batch_shape(sft: SFTConfig, hardware: SFTHardware) -> None:
    """Refuse a recipe whose step is not a whole number of the profile's micro-batches on each of its cards.

    A property of two files, the recipe (``sft.train.effective_batch``) and the hardware profile
    (``sft_micro_batch``, and its cards: ``config.worker_count``), so it is checked where both are
    first known, when a run's sections are built (``train.SFTSections``), not when the Trainer's
    arguments are made after the run directory and the data build. With one card the refusal is
    ``gradient_accumulation``'s, word for word; with several, ``card_accumulation``'s; with a token budget
    the step's split over the cards (``step_accumulation``), and the budget against the recipe's longest
    allowed example (``check_token_budget``).
    """
    step_accumulation(sft.train.effective_batch, hardware, core_config.worker_count(hardware))
    check_token_budget(sft, hardware)


def check_token_budget(sft: SFTConfig, hardware: SFTHardware) -> None:
    """Refuse (``ConfigError``, one line) a token budget smaller than the recipe's longest allowed example, padded.

    A micro-batch is padded to its longest example rounded up to the collator's multiple
    (``policy.PAD_TO_MULTIPLE_OF``), so an example of ``max_len`` tokens takes that width alone; a budget below it
    could not hold such an example in any micro-batch (``packing.pack_step``). Nothing to check without a budget.
    """
    from ludus_sft import packing

    budget = hardware.sft_micro_batch_tokens
    if budget is None:
        return
    widest = packing.padded_width(sft.max_len, policy.PAD_TO_MULTIPLE_OF)
    if budget < widest:
        raise ConfigError(f"sft_micro_batch_tokens {budget} is smaller than the recipe's longest allowed example: "
                          f"max_len {sft.max_len} tokens, padded to {widest} (a multiple of {policy.PAD_TO_MULTIPLE_OF}), "
                          f"must fit one micro-batch; give at least {widest}")


def model_config_file(value: str | Path) -> Path:
    """The model config file a ``--model`` value names: a path, as before, or the name of a model the library ships.

    In order: a value that is an existing file is that file (so a file in the working
    directory wins over a shipped name it happens to share). A bare name (no directory part,
    no ``.yaml`` or ``.yml`` ending) is a shipped model's, resolved by the core's
    ``ludus_core.models.model_config_path``, the one way any repository finds one; an unknown name refuses there
    (``ConfigError``) and lists the shipped names (this snapshot ships none). Anything else is a path, returned as given, which ``config.load`` refuses if
    it does not exist.
    """
    path = Path(value)
    if path.is_file():
        return path
    if path.name == str(value) and path.suffix not in policy.MODEL_CONFIG_FILE_SUFFIXES:
        return models.model_config_path(str(value))
    return path


core_config.register_section(SFT_KIND, SFTConfig)
core_config.register_section(HARDWARE_KIND, SFTHardware)
