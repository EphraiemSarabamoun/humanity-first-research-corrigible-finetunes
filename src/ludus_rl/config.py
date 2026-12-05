"""The RL pipeline's config sections: the recipe (``rl``) and the hardware profile (``rl_hardware``).

The shared loader (``ludus_core.config``: layering, strict validation, overrides, dumping) knows
only the section kinds a package registers. Importing this module registers the RL recipe as
``rl`` and the RL hardware profile as ``rl_hardware`` (each pipeline has a hardware kind of its own, so that one
process can import both pipelines). What a user sees still says ``hardware``: ``--hardware``,
``--set hardware.KEY=VALUE`` and the ``hardware`` section of a run's config.yaml, which the
stage rebuilds with ``RLHardware``.

``RLHardware`` is the shared base profile plus the two fields only RL reads, with their checks
in its ``__post_init__``. It derives from the library's
``CardsHardwareConfig``, so a profile may name one card
(``gpu:``), a list of cards or a kind of card (``gpus:``); the two fields are
numbers per card, which is what a card's memory decides. The recipe classes follow it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from ludus_core import policy
from ludus_core.config import (OMITTED_AT_DEFAULT, CardsHardwareConfig, ConfigError, LoraConfig, _check_choice,
                               _check_non_negative, _check_positive, check_seed, register_section)
from ludus_rl import policy as rl_policy


@dataclass(frozen=True)
class RLHardware(CardsHardwareConfig):
    """Where an RL run executes (one card or several), and the batch shape of its training and generation on each card.

    The step stays the recipe's, prompts times samples, whatever the cards; each card takes its share of a step's
    prompts (``ludus_rl.cards``) and trains and generates it in the sizes below.
    """

    rl_micro_batch: int  # completions per RL forward/backward micro-batch, on each card
    # Completions per RL generate call on each card (TRL's generation_batch_size counts every card). The KV cache of one
    # call grows with it, so it is the card's limit on generation; None generates a card's whole share of an optimizer
    # step in one call. Defaulted so configs written before it existed still load.
    rl_generation_batch: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rl_micro_batch <= 0:
            raise ConfigError(f"rl_micro_batch must be positive, got {self.rl_micro_batch}")
        if self.rl_generation_batch is not None:
            _check_positive("rl_generation_batch", self.rl_generation_batch)


@dataclass(frozen=True)
class RLEnvConfig:
    """The RL environment, by registry name, with options for its own config dataclass.

    The options are checked by the environment's registry (``envs.registry.make``), which
    refuses unknown keys; this layer only insists on a mapping with string keys.
    """

    name: str
    options: dict


@dataclass(frozen=True)
class RLTrainConfig:
    """GRPO hyperparameters: starting points to sweep, not tuned values.

    One optimizer step uses ``prompts_per_step`` prompts with ``samples_per_prompt`` sampled
    completions each; ``train.batch_plan`` maps that onto TRL's batch, accumulation and generation
    settings. ``clip`` is PPO's epsilon (both sides). ``loss_type`` is TRL's loss name, stated
    here so it is recorded with every run instead of left to the library default.
    """

    learning_rate: float
    lr_scheduler: str
    warmup_ratio: float
    weight_decay: float
    max_grad_norm: float
    prompts_per_step: int
    samples_per_prompt: int
    temperature: float
    max_new_tokens: int
    clip: float
    loss_type: str
    scale_rewards: str
    epochs: float
    max_steps: int  # -1: run for `epochs`; a positive value caps the optimizer steps
    log_every_steps: int
    seed: int

    def __post_init__(self) -> None:
        for key in ("learning_rate", "max_grad_norm", "prompts_per_step", "temperature", "max_new_tokens",
                    "clip", "epochs", "log_every_steps"):
            _check_positive(key, getattr(self, key))
        _check_non_negative("weight_decay", self.weight_decay)
        check_seed("seed", self.seed)  # the library's one range: transformers' set_seed seeds numpy, 0 to 2**32 - 1
        _check_choice("lr_scheduler", self.lr_scheduler, policy.LR_SCHEDULERS)
        _check_choice("loss_type", self.loss_type, rl_policy.RL_LOSS_TYPES)
        _check_choice("scale_rewards", self.scale_rewards, rl_policy.RL_SCALE_REWARDS)
        if self.samples_per_prompt < rl_policy.RL_MIN_SAMPLES_PER_PROMPT:
            raise ConfigError(f"samples_per_prompt must be at least {rl_policy.RL_MIN_SAMPLES_PER_PROMPT} "
                              f"(a group advantage needs two samples), got {self.samples_per_prompt}")
        if not self.clip < 1.0:
            raise ConfigError(f"clip must be below 1, got {self.clip}")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ConfigError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ConfigError(f"max_steps must be -1 or positive, got {self.max_steps}")

    @property
    def completions_per_step(self) -> int:
        """Sampled completions in one optimizer step."""
        return self.prompts_per_step * self.samples_per_prompt


@dataclass(frozen=True)
class RLDevConfig:
    """Dev monitoring during RL: greedy completions on a fixed seeded subset of dev tasks.

    ``every_steps`` 0 switches monitoring off; otherwise it runs at step 0, every
    ``every_steps`` optimizer steps and at the last step.

    ``patience`` and ``min_delta`` stop a run on a dev plateau (``ludus_rl.plateau``): after a dev
    evaluation, when the best strict dev accuracy before the last ``patience`` evaluations has not
    been beaten by more than ``min_delta`` in any of them, the run ends cleanly, ``done``, with
    stop reason ``dev plateau`` and ``final/`` stamped from the current weights. ``patience`` 0, the
    default, is off: the run never stops on a plateau. A patience needs dev monitoring to act on, and
    ``min_delta`` is a margin of accuracy (a share of the dev items), zero or more and below
    ``rl_policy.RL_PLATEAU_MIN_DELTA_BELOW``.
    """

    every_steps: int
    size: int
    seed: int
    max_new_tokens: int
    patience: int = 0
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        _check_non_negative("dev.every_steps", self.every_steps)
        _check_positive("dev.size", self.size)
        check_seed("dev.seed", self.seed)
        _check_positive("dev.max_new_tokens", self.max_new_tokens)
        _check_non_negative("dev.patience", self.patience)
        if not 0 <= self.min_delta < rl_policy.RL_PLATEAU_MIN_DELTA_BELOW:
            raise ConfigError(f"dev.min_delta must be zero or more and below {rl_policy.RL_PLATEAU_MIN_DELTA_BELOW:g} "
                              f"(a margin of dev accuracy), got {self.min_delta!r}")
        if self.patience > 0 and self.every_steps == 0:
            raise ConfigError(f"dev.patience {self.patience} stops a run on a dev plateau, which needs dev monitoring: "
                              f"dev.every_steps is 0 (set it above 0, or dev.patience to 0)")


@dataclass(frozen=True)
class RLConfig:
    """One RL recipe: the environment, the GRPO hyperparameters and the dev monitoring."""

    name: str
    env: RLEnvConfig
    train: RLTrainConfig
    dev: RLDevConfig
    # Optional ordinary LoRA (ludus_core.config.LoraConfig): absent, the recipe is a
    # full-parameter one, and the field is left out of its data (config.yaml, fingerprints) entirely.
    lora: LoraConfig | None = dataclasses.field(default=None, metadata={OMITTED_AT_DEFAULT: True})


# The section kinds this pipeline adds to the shared loader (registering again is a no-op).
register_section("rl", RLConfig)
register_section("rl_hardware", RLHardware)
