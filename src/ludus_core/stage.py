"""What the training stages share: model loading, the optimizer choice, the Trainer arguments
every stage uses, the callbacks, checkpoint bookkeeping, ``final/`` and its origin file.

Code that only one pipeline uses lives in that pipeline:
what only the SFT stage uses (its TrainingArguments, its seeded trainer and sampler, the
padding collator, validation loss, gradient accumulation) is in ``ludus_sft``. Reading
``ludus_model.json`` stays here beside writing it, the one exception: a versioned format has one home for both directions. So does the rule
that reads it for prompting (``classify_model_origin``): whether a
model directory is foreign, this project's current model, an older one of this project, or
contradicts itself, decided once for every command that prompts a model.

The callbacks each do one job:

* ``GracefulStop``: SIGTERM, SIGINT or a STOP file means finish the current step, save a
  checkpoint and stop. The signal handler only sets a flag, so a save in
  progress is never interrupted.
* ``DiskGuard``: stops the same way when free disk falls to the policy floor.
* ``TimedCheckpoint``: asks for a checkpoint every ``policy.TIMED_CHECKPOINT_MINUTES``.
* ``CheckpointStamp``: stamps a checkpoint once the Trainer has finished writing it, with the
  name, size and SHA-256 of every file. transformers writes ``checkpoint-N/`` in place (no
  temporary directory), so a process killed mid-save leaves a partial directory; resume
  only uses a checkpoint that matches its stamp, falling back to older stamped ones.
* ``CheckpointRetention``: after the stamp, keeps the newest ``CHECKPOINTS_KEPT`` stamped
  checkpoints (the library's own limit is off: it deleted old checkpoints before the new
  one was stamped).
* ``DiskRoom`` (with a ``disk.DiskPlan``): just before a
  checkpoint is written, when it would not fit above the floor, removes the oldest stamped
  checkpoints first, never leaving fewer than one stamped (``RoomBeforeSave`` calls it, in the
  first worker alone). With room the order stays: the new one stamped, then the oldest pruned.
  When the new one could not be written at all even so, the run refuses in one line before the save.
* ``KeepResumed``: only a checkpoint that verifies counts. A resume sets aside every
  newer checkpoint that does not match its stamp (``choose_checkpoint``, into
  ``policy.SET_ASIDE_DIR``), and neither the room nor the pruning removes the checkpoint the run
  resumed from until a newer one is stamped and verified.
* ``Throughput``: real (non-padding) tokens per second and elapsed time into metrics.jsonl.
* ``MetricsLog``: every Trainer log (train loss, learning rate, eval loss) into metrics.jsonl.

GracefulStop and DiskGuard share a ``StopRequest`` so the stage can tell, after
``Trainer.train`` returns, whether the run finished or was asked to stop, and why.

**After training**. From the moment training ends until ``final/`` is
written, a stop that is asked for is answered by a checkpoint of the ended state, agreed by every worker, and the
run is recorded as stopped: a stage calls ``stop_after_training`` in every worker right after ``Trainer.train``
returns and closes the run as stopped when it gives a reason. A checkpoint saved where training ended by plan (a
registered flag, or the last step) records that end (``policy.TRAINING_ENDED_FILE``), so a resume from it goes
straight to ``final/`` (``EndOfTraining``: ``train`` loads it and trains nothing).

**Several workers**. What ends, saves or stops a step is
agreed by every worker at that step's end: ``StepFlags`` (a callback of ``stage_callbacks``) holds the
stop request and the flags a pipeline registers by name, and the trainer mixin ``StageTrainerMixin``
(in place of ``StampSafeSave`` in a stage's bases) reduces them at every step's end, after every callback's
``on_step_end`` and before the Trainer logs and saves (``agree_step_end``), so every worker saves together,
stops at the same step and knows why. ``CheckpointStamp`` waits at a barrier until every worker's files of
the checkpoint have landed, then the first worker alone stamps and ``CheckpointRetention`` prunes; the stamp
attests every worker's file. ``NonFiniteStop`` agrees its verdict, so a figure that is not finite in any
worker ends every worker at that log. Writers of a run directory act in the first worker only
(``runs.is_writer``): the stamp, the prune, ``final/`` and its origin file. With one worker none of this
makes a collective call or changes anything (``ludus_core.agree``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, TrainerCallback

from ludus_core import agree, chat, config, disk, guards, hub, policy, runs, workers
from ludus_core.config import HardwareConfig, ModelConfig, RandomInit
from ludus_core.phases import Refusal, one_line

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


# ---------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------


def load_model(path_or_repo: str | Path, weights_dtype: str = "float32", *, revision: str | None = None,
               local_files_only: bool = False, quantization: "config.QLoraConfig | None" = None,
               remote_code: "dict[str, str] | None" = None):
    """Load a causal LM's weights in the requested dtype (fp32 unless the profile says bf16), through ``hub.load_weights``.

    The dtype is always passed explicitly: transformers 5 otherwise loads a checkpoint in
    its stored dtype, and Qwen3's base weights are stored in bf16. ``local_files_only`` (a local
    model directory's load, ``model_for``) tells the model library never to read the Hub, so a
    directory can never be mistaken for a repository id and downloaded; unset, the call is the one it
    always was.

    The library has one loader of weights, so the refusal of weights that cannot be loaded holds whichever door a
    caller uses. transformers is asked for its load report, with a shape it cannot match reported rather
    than raised (``output_loading_info``, ``ignore_mismatched_sizes``), and ``hub.load_weights``
    reads it: weights that cannot be had, a corrupt file, or one the library cannot map onto the
    architecture are ``hub.SourceUnavailable``, a refusal. It names the source in the words of the
    ``hub.fetching`` the caller loads inside, when there is one (so a pipeline's message is the one
    it always gave), else ``_weights_at``'s. ``model_for`` loads Hub weights through here.

    ``quantization`` (a QLoRA section's ``QLoraConfig``; None for every other load, whose call is unchanged)
    quantizes the original weights to 4 bits while they load onto the admitted card, in the same one call
    (``qlora.from_pretrained_kwargs``: the contract's ``quantization_config`` and the single-card ``device_map``),
    with the same load report read; a local directory whose ``config.json`` records a quantization of its own is
    refused before it loads, and the loaded model is proved packed as asked before it is returned
    (``qlora.check_loaded``). The original weights of a QLoRA load are loaded in the fixed float32
    (``policy.QLORA_LOAD_DTYPE``, ``qlora.load_dtype``): any other ``weights_dtype`` is refused before anything loads.

    ``remote_code`` (a model config's ``remote_code_sha256``, given by ``model_for`` only when the config sets
    ``trust_remote_code``) loads a model type the library does not know through its own files: they are hashed
    against the pins and ``policy.REMOTE_CODE`` first (``remote_code.verify``), the library is told
    ``trust_remote_code=True``, every module it then imports is checked again at the import point, its cached copy and
    the folder around it (``remote_code.guarded_imports``), and the class it built is checked against the modeling
    file's hash (``remote_code.check_loaded``). Without it the library is told ``trust_remote_code=False``: a model
    whose files carry code is refused by the library, never asked about on a terminal; any other model loads as before.
    """
    from ludus_core import qlora

    weights_dtype = qlora.load_dtype(quantization, weights_dtype)  # QLoRA: float32 or a refusal; else as asked
    local = {"local_files_only": True} if local_files_only else {}  # unset: the call's arguments as they always were
    if quantization is not None and Path(str(path_or_repo)).is_dir():
        qlora.refuse_prequantized_config(Path(str(path_or_repo)))
    quantized = qlora.from_pretrained_kwargs(quantization)  # {} without QLoRA: nothing imported, nothing added
    source = hub._enclosing_source() or _weights_at(path_or_repo, revision)
    # The model's own code only under its pins, proved on the files the load will read BEFORE it starts
    # (nothing of the model is imported or built until then, AutoConfig included); every other load refuses a model's own
    # code outright, so transformers never asks on a terminal and never runs unproved code
    proved = _remote_code_proved(path_or_repo, revision, remote_code, source)
    trusted = {"trust_remote_code": proved is not None}

    def load():
        return AutoModelForCausalLM.from_pretrained(str(path_or_repo), revision=revision, dtype=DTYPES[weights_dtype],
                                                    output_loading_info=True, ignore_mismatched_sizes=True, **local,
                                                    **quantized, **trusted)

    if proved is None:
        model = hub.load_weights(source, load)
    else:
        from ludus_core import remote_code

        # The proof again at the import point, for this load only (every file of each module the library is
        # about to import, in its module cache, an accepted one with its hash; restored afterwards, also on error)
        with remote_code.guarded_imports(proved, source):
            model = hub.load_weights(source, load)
    qlora.check_loaded(model, quantization)
    if proved is not None:
        remote_code.check_loaded(model, proved, source)
    return model


def _remote_code_proved(path_or_repo: str | Path, revision: str | None, pins: "dict[str, str] | None",
                        source: str) -> dict | None:
    """``remote_code.verify`` on the files the load will read, its record of what was proved; None without pins.

    Without pins, a model whose config.json names a type whose own code this library accepts is refused here, in this library's words
    (its model config must pin that code), before the library is asked (it would refuse too, as told
    ``trust_remote_code=False``, but in its own words). Any other model: None, and the load is the one it always was.
    """
    from ludus_core import remote_code

    if pins is None:
        config_path = _snapshot_paths(path_or_repo, revision, [policy.BASE_CONFIG_FILE])[policy.BASE_CONFIG_FILE]
        try:
            model_type = json.loads(config_path.read_text(encoding="utf-8")).get(policy.MODEL_TYPE_KEY)
        except (OSError, ValueError, AttributeError):   # no readable config.json here: the library's to judge, as before
            return None
        if remote_code.accepted_type(model_type) is not None:
            raise remote_code.RemoteCodeRefused(
                f"{source}: its config.json names the model type {model_type!r}, which loads only through its own code: "
                f"its model config must set trust_remote_code: true and remote_code_sha256")
        return None
    found = _snapshot_paths(path_or_repo, revision, [policy.BASE_CONFIG_FILE, *sorted(pins)])
    return remote_code.verify(found.pop(policy.BASE_CONFIG_FILE), found, pins, source)


def _snapshot_paths(path_or_repo: str | Path, revision: str | None, names: list[str]) -> dict[str, Path]:
    """Where a load of ``path_or_repo`` reads each of ``names``: a local directory's own files; for a Hub repository,
    the cached snapshot's at ``revision`` (``huggingface_hub.try_to_load_from_cache``, never a download; a file not on
    disk is a path that does not exist, so code that could not be hashed before it runs is refused)."""
    if Path(str(path_or_repo)).is_dir():
        return {name: Path(str(path_or_repo)) / name for name in names}
    from huggingface_hub import try_to_load_from_cache

    found = {}
    for name in names:
        hit = try_to_load_from_cache(str(path_or_repo), name, revision=revision)
        found[name] = Path(hit) if isinstance(hit, str) else Path("/nonexistent") / name
    return found


def _weights_at(path_or_repo: str | Path, revision: str | None) -> str:
    """How a refusal names weights loaded outside any ``hub.fetching``: the directory or repository, and its revision."""
    return f"the weights at {path_or_repo}" + (f" (revision {revision[:12]})" if revision else "")


def build_random_model(arch: RandomInit, tokenizer, weights_dtype: str = "float32"):
    """Build a seeded random-weight model of a known architecture on the tokenizer's vocabulary."""
    config = AutoConfig.for_model(
        arch.family,
        vocab_size=len(tokenizer),
        hidden_size=arch.hidden_size,
        intermediate_size=arch.intermediate_size,
        num_hidden_layers=arch.num_hidden_layers,
        num_attention_heads=arch.num_attention_heads,
        num_key_value_heads=arch.num_key_value_heads,
        head_dim=arch.head_dim,
        max_position_embeddings=arch.max_position_embeddings,
        tie_word_embeddings=arch.tie_word_embeddings,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=None,
    )
    torch.manual_seed(arch.seed)
    return AutoModelForCausalLM.from_config(config, trust_remote_code=False).to(DTYPES[weights_dtype])  # no model code


def model_for(model_cfg: ModelConfig, tokenizer, weights_dtype: str, *,
              quantization: "config.QLoraConfig | None" = None):
    """The starting model a config names: pinned Hub weights, the seeded random model, or a local directory's weights.

    A local full-model directory (``model_cfg.path``) is proved to be one first
    (``hub.local_model_directory``) and then loaded from its own files only, with no revision and
    ``local_files_only``: it never falls through to a Hub download. ``quantization`` (QLoRA) is handed to
    ``load_model``; a seeded random model has no original weights to quantize and is refused with it.
    """
    if model_cfg.random_init is not None:
        if quantization is not None:
            from ludus_core import qlora

            qlora.refuse_unsupported_source(model_cfg)
        return build_random_model(model_cfg.random_init, tokenizer, weights_dtype)
    # A config that trusts its model's own code passes its pins (the keyword only then, so every other call is
    # unchanged)
    remote = {"remote_code": dict(model_cfg.remote_code_sha256)} if model_cfg.trust_remote_code else {}
    if hub.is_local_model(model_cfg):
        directory = hub.local_model_directory(model_cfg)
        return load_model(directory, weights_dtype, revision=None, local_files_only=True, quantization=quantization,
                          **remote)
    return load_model(model_cfg.repo, weights_dtype, revision=model_cfg.revision, quantization=quantization, **remote)


# ---------------------------------------------------------------------------------------
# Full-parameter training: the loaded policy itself is checked, not its configuration
# ---------------------------------------------------------------------------------------


class FullParameterRefused(Refusal, ValueError):
    """A loaded policy cannot be trained in full: it has no parameters, some are frozen, or it is an adapter or quantized."""


def full_parameter_record(model) -> dict:
    """Prove a loaded policy trains in full, before any optimizer is built; return what was proved, for provenance.

    Every stage calls it once its policy's weights are loaded and before its optimizer exists (the
    SFT stage and its probe, the RL trainer's build). It reads the model as it is, never a
    configuration that says "full": it refuses (``FullParameterRefused``, one line) a model with no
    parameters, a PEFT model or one with an adapter loaded (``peft_problem``), a quantized model
    (``quantized_problem``), and any parameter that does not require gradients (a frozen layer would
    silently train a subset). It changes nothing: it never unfreezes a parameter, and it is never
    called on the RL stage's separate reference model. Tied weights (an input embedding shared with the
    output head) count once, as ``named_parameters`` lists them. Returns
    ``{"training_mode": "full_parameter", "total_parameters": n, "trainable_parameters": n}``.
    """
    named = list(model.named_parameters())
    total = sum(parameter.numel() for _, parameter in named)
    trainable = sum(parameter.numel() for _, parameter in named if parameter.requires_grad)
    if total <= 0:
        raise FullParameterRefused(f"the loaded policy ({type(model).__name__}) has no parameters to train")
    problem = peft_problem(model) or quantized_problem(model, named)
    if problem is not None:
        raise FullParameterRefused(f"full-parameter training needs full, unquantized weights, and the loaded policy "
                                   f"({type(model).__name__}) {problem}; start from a directory of the full model's "
                                   f"weights (merge an adapter into its base and save the merged model yourself)")
    frozen = [name for name, parameter in named if not parameter.requires_grad]
    if frozen:
        raise FullParameterRefused(f"full-parameter training updates every weight, but {len(frozen)} of the loaded "
                                   f"policy's {len(named)} parameter tensors do not require gradients (the first: "
                                   f"{frozen[0]}): refusing to train a subset of it")
    return {"training_mode": policy.TRAINING_MODE_FULL, "total_parameters": total, "trainable_parameters": trainable}


def peft_problem(model) -> str | None:
    """Why a model is a parameter-efficient (adapter) model rather than a full one, or None.

    Read from the model alone, without importing ``peft`` (no pipeline depends on it): a module of
    the ``peft`` package anywhere in it, a ``peft_config`` it carries, or transformers' own mark of a
    loaded adapter (``_hf_peft_config_loaded``).
    """
    if getattr(model, "peft_config", None):
        return "carries a PEFT configuration (an adapter model)"
    if getattr(model, "_hf_peft_config_loaded", False):
        return "has a PEFT adapter loaded"
    for name, module in model.named_modules():
        if type(module).__module__.split(".")[0] == "peft":
            return f"holds a PEFT module ({type(module).__name__} at {name or 'its root'})"
    return None


def quantized_problem(model, named: Sequence) -> str | None:
    """Why a model is quantized rather than held in full floating point, or None.

    The model library's own marks (``is_quantized``, ``hf_quantizer``, a ``quantization_config`` in
    its configuration), then each parameter: one stored in a type that is not floating point (8-bit
    or 4-bit storage) or as a quantization library's parameter class (bitsandbytes').
    """
    if getattr(model, "is_quantized", False) or getattr(model, "hf_quantizer", None) is not None:
        return "is quantized (the model library marks it so)"
    if getattr(getattr(model, "config", None), policy.QUANTIZATION_CONFIG_KEY, None):
        return f"is quantized (its configuration carries a {policy.QUANTIZATION_CONFIG_KEY})"
    for name, parameter in named:
        if not parameter.dtype.is_floating_point:
            return f"is quantized (its parameter {name} is stored as {parameter.dtype})"
        if type(parameter).__module__.split(".")[0] == "bitsandbytes":
            return f"is quantized (its parameter {name} is a {type(parameter).__name__})"
    return None


# ---------------------------------------------------------------------------------------
# Optimizer and the shared Trainer arguments
# ---------------------------------------------------------------------------------------


def optimizer_name(hardware: HardwareConfig) -> str:
    """The Trainer ``optim`` name for the profile: standard AdamW or bitsandbytes 8-bit AdamW.

    The profile's names are transformers' own OptimizerNames values, so this only checks
    the choice is one we support; Trainer builds the optimizer from it.
    """
    if hardware.optimizer not in policy.OPTIMIZERS:
        raise ValueError(f"unsupported optimizer {hardware.optimizer!r}")
    return hardware.optimizer


def bf16_autocast(hardware: HardwareConfig) -> bool:
    """bf16 autocast runs on CUDA only; on CPU every profile computes in fp32."""
    return hardware.device == "cuda" and hardware.precision == "bf16_autocast"


def run_arguments(hardware: HardwareConfig, run: runs.Run, *, seed: int, log_every_steps: int) -> dict:
    """The Trainer arguments every stage of this library shares: device, precision, checkpoints, logging.

    One home for how a run talks to the library, so SFT and RL cannot drift apart.
    Checkpoints are not step-based (``save_strategy="no"``): they are taken by the
    callbacks (every ``TIMED_CHECKPOINT_MINUTES``, and on a stop), written into the run's
    ``checkpoints/``, with the last ``CHECKPOINTS_KEPT`` kept. Precision and activation
    checkpointing are always passed explicitly from the profile: TRL's configs default both
    to on, which on CPU would mean bf16 autocast where the profile says fp32.
    """
    return dict(
        output_dir=str(run.checkpoints),
        optim=optimizer_name(hardware),
        bf16=bf16_autocast(hardware),
        use_cpu=hardware.device == "cpu",
        # transformers 5.23 renamed gradient_checkpointing* to activation_checkpointing*.
        activation_checkpointing=hardware.gradient_checkpointing,
        activation_checkpointing_kwargs=dict(policy.GRADIENT_CHECKPOINTING_KWARGS),
        # The library's evaluation loop is off in every stage: each stage measures with its
        # own callback (SFT: ValidationLoss; RL: the dev monitor).
        eval_strategy="no",
        logging_strategy="steps",
        logging_steps=log_every_steps,
        logging_first_step=True,
        save_strategy="no",
        # Retention is ours (CheckpointRetention, after the stamp): the library's limit deletes
        # old checkpoints before the new one is stamped, which can leave none usable.
        save_total_limit=None,
        report_to="none",
        disable_tqdm=True,
        seed=seed,
        dataloader_num_workers=0,
    )


# ---------------------------------------------------------------------------------------
# Saving into a stamped checkpoint directory
# ---------------------------------------------------------------------------------------


class StampSafeSave:
    """Trainer mixin: a save into a checkpoint directory that holds a stamp removes the stamp first.

    So a failed overwrite can never leave stale files carrying a valid stamp. Every stage's trainer puts this first in its bases.
    """

    def _save_checkpoint(self, model, trial):
        if runs.is_writer():  # the stamp has one writer, so one remover
            folder = Path(self.args.output_dir) / f"{policy.CHECKPOINT_PREFIX}{self.state.global_step}"
            (folder / policy.CHECKPOINT_STAMP_FILE).unlink(missing_ok=True)
        return super()._save_checkpoint(model, trial)


class RandomStateNotice:
    """Trainer mixin: a worker whose checkpoint holds no random-state file of its own says so, then continues.

    A checkpoint stamped under N workers resumes under M. transformers 5.23 restores each worker's
    random state from ``rng_state_<process index>.pth`` (``rng_state.pth`` for one process) and, when that file
    is missing, logs it at info level only (``Trainer._load_rng_state``), which nobody sees. This prints
    ``policy.RNG_STATE_NOTICE`` on standard error first, so a resume on more workers, or on one, says that the
    worker continues from its own seeded state. Files of workers that no longer exist are left where they are,
    attested by the stamp. The file name is transformers' own rule, read in that method.
    """

    def _load_rng_state(self, checkpoint):
        if checkpoint is not None:
            index, count = self.args.process_index, self.args.world_size
            name = f"rng_state_{index}.pth" if count > 1 else "rng_state.pth"
            if not (Path(checkpoint) / name).is_file():
                print(policy.RNG_STATE_NOTICE.format(checkpoint=Path(checkpoint).name, worker=index, count=count, file=name),
                      file=sys.stderr)
        return super()._load_rng_state(checkpoint)


class AgreedStepEnd:
    """Trainer mixin: every step's end is agreed by all workers before the Trainer logs and saves.

    The Trainer runs every callback's ``on_step_end`` and then ``_maybe_log_save_evaluate``, which logs, then
    saves when ``control.should_save`` is set; the loop then leaves when ``control.should_training_stop`` is.
    This runs ``agree_step_end`` between the two, with the run's ``StepFlags`` (found among the trainer's
    callbacks at construction), so every worker's control and stop reason are the agreed ones. Read in
    transformers 5.23 (``_inner_training_loop``, ``_maybe_log_save_evaluate``). With one worker it changes
    nothing. With several, a trainer built without ``StepFlags`` among its callbacks is refused at
    construction (``RuntimeError``): without them the workers could leave the loop at different steps.

    A worker changes course only at an agreement. The step's own call
    takes the decisions again in every worker, whatever that worker's control says (no branch on a worker's own
    state skips an agreement); then ``settle_step_end`` gives the agreed end what it carries (an asked stop its
    checkpoint, a registered flag the end of training). The epoch's end comes here once more for the same step:
    it only agrees what stands, so the step's checkpoint is never saved twice. With several workers a stop a
    worker sets on its own after the agreement (in a log or save callback) cannot make it leave alone: the
    agreed value stands for this step, and the stop is carried into the next step's agreement.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._decided_step: int | None = None  # the step whose own call has taken its decisions
        self._step_flags = next((cb for cb in self.callback_handler.callbacks if isinstance(cb, StepFlags)), None)
        if self._step_flags is not None:
            self._step_flags.installed = True
            put_first_at_step_end(self.callback_handler.callbacks, self._step_flags)
        elif workers.worker_count() > 1:
            raise RuntimeError("a stage on several workers needs stage.StepFlags among its trainer's callbacks "
                               "(stage.stage_callbacks provides it): its steps' ends cannot be agreed without it")

    def _maybe_log_save_evaluate(self, *args, **kwargs):
        if self._step_flags is None:
            return super()._maybe_log_save_evaluate(*args, **kwargs)
        flags = self._step_flags
        own_call = self._decided_step != self.state.global_step  # the epoch's end comes here once more, same step
        self._decided_step = self.state.global_step
        if own_call and decided_by_agreement():
            agree_decisions(self.control, flags)  # in every worker, whatever its own control says
        else:
            agree_step_end(self.control, flags)
        if own_call:
            settle_step_end(self.control, flags)
            flags.step_end = step_end_record(self.control, flags, self.state)  # how the step ended
            flags.close_step()  # a flag raised from now on counts at the next step's agreement
        agreed_end = self.control.should_training_stop
        ended = super()._maybe_log_save_evaluate(*args, **kwargs)
        if decided_by_agreement() and self.control.should_training_stop and not agreed_end:
            # a stop this worker set on its own after the agreement (a log or save callback): not alone, and not lost
            self.control.should_training_stop = False
            flags.carry_stop()
        return ended


def put_first_at_step_end(callbacks: list, flags: "StepFlags") -> None:
    """Move ``flags`` right after the Trainer's own ``DefaultFlowCallback`` in its callback list (in place), so the
    step's agreement runs before every other step-end action of the stage. transformers 5.23 puts its
    default callbacks first and runs every callback's ``on_step_end`` in list order (``Trainer.__init__``,
    ``CallbackHandler``); ``DefaultFlowCallback`` only ever raises its flags, so after it is as early as needed."""
    from transformers import DefaultFlowCallback

    callbacks.remove(flags)
    at = next((i + 1 for i, cb in enumerate(callbacks) if isinstance(cb, DefaultFlowCallback)), 0)
    callbacks.insert(at, flags)


class RoomBeforeSave:
    """Trainer mixin: just before a checkpoint is written, the first worker makes room for it.

    It finds the run's ``DiskRoom`` among the trainer's callbacks at construction (``stage_callbacks`` adds one when a
    stage gives it a ``disk.DiskPlan``) and calls it at every save, before ``StampSafeSave`` and the Trainer write:
    when the new checkpoint would not fit above the floor, the oldest stamped checkpoints go first. Without a
    ``DiskRoom`` it does nothing, so a stage that gives no plan saves exactly as before.

    With several workers this is part of the agreed step end: the Trainer reaches ``_save_checkpoint``
    only from ``_maybe_log_save_evaluate`` and only when ``control.should_save`` is set, which ``AgreedStepEnd`` has
    made the agreed value just before, so the room is made for a save every worker agreed on, never for one worker's
    own flag. It is measured at the last moment before the write (after the log, which can write too), by the first
    worker alone (``DiskRoom.make_room``), the one that stamps and prunes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._disk_room = next((cb for cb in self.callback_handler.callbacks if isinstance(cb, DiskRoom)), None)

    def _save_checkpoint(self, model, trial):
        if self._disk_room is not None:
            refuse_unless_room(self._disk_room, Path(self.args.output_dir), self.state.global_step)
        return super()._save_checkpoint(model, trial)


def refuse_unless_room(room: "DiskRoom", checkpoints_dir: Path, step: int) -> None:
    """Make room for checkpoint ``step`` (``DiskRoom.make_room``, the first worker's), and refuse before the save when
    it cannot be written at all: ``disk.DiskRefused``, one line with the figures, in every worker alike.

    The first worker alone measures and decides; with several workers its verdict (the line, or nothing) is handed to
    every worker (``agree.gather``, one collective at each save a plan watches), so every worker refuses at the same
    save and none starts writing a checkpoint another will not. With one worker no collective call is made.
    """
    try:
        room.make_room(checkpoints_dir, step=step)
        line = None
    except disk.DiskRefused as refused:
        line = str(refused)
    if agree.several():
        line = agree.first_raised(agree.gather(line))
    if line is not None:
        raise disk.DiskRefused(line)


@dataclass(frozen=True)
class StepEnd:
    """How a step's agreed end ended, recorded once per step by ``AgreedStepEnd``
    after the step's own agreement, alike in every worker (``step_end_record``).

    ``stop_answered``: a stop stood then and this step's checkpoint answers it (the agreed control saves and leaves
    the loop). ``planned``: the planned end that ended training at this step, in words (a registered flag,
    ``policy.TRAINING_ENDED_FLAG``, or the last step, ``policy.TRAINING_ENDED_LAST_STEP``), or None; a checkpoint of
    this step records it (``EndOfTraining``).
    """

    step: int
    stop_answered: bool
    planned: str | None


def step_end_record(control, flags: "StepFlags", state) -> StepEnd:
    """The ``StepEnd`` of the step whose own agreement has just been taken: what its agreed control and flags say."""
    planned = None
    if control.should_training_stop:
        raised = [name for name in flags.names if flags.agreed(name)]
        if raised:
            planned = policy.TRAINING_ENDED_FLAG.format(name=raised[0])
        elif state.max_steps > 0 and state.global_step >= state.max_steps:
            planned = policy.TRAINING_ENDED_LAST_STEP
    answered = flags.stop.reason is not None and bool(control.should_save) and bool(control.should_training_stop)
    return StepEnd(state.global_step, answered, planned)


class EndOfTraining:
    """Trainer mixin: what a run's end needs from its trainer.

    * A checkpoint saved at a step where training ended by plan (``StepEnd.planned``: a registered flag, or the last
      step) records that end in ``policy.TRAINING_ENDED_FILE``, written by the first worker before the stamp, which
      attests it (``write_training_ended``).
    * A resume from such a checkpoint goes straight to ``final/``: ``train(resume_from_checkpoint=...)`` loads its
      weights as the Trainer does (``Trainer.train`` loads them before the loop, transformers 5.23) and its trainer
      state, then returns without training (``_inner_training_loop``), so the stage stamps ``final/`` from it.
    * It knows which step this session's trainer holds a checkpoint of (one it saved, or the one it resumed from), so
      the checkpoint of the ended state is never saved twice (``save_ended_state``).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._checkpointed_step: int | None = None

    def _save_checkpoint(self, model, trial):
        ended = super()._save_checkpoint(model, trial)
        flags = getattr(self, "_step_flags", None)
        end = None if flags is None else flags.step_end
        if end is not None and end.step == self.state.global_step and end.planned is not None:
            write_training_ended(Path(self.args.output_dir) / f"{policy.CHECKPOINT_PREFIX}{end.step}", end.step,
                                 end.planned)
        self._checkpointed_step = self.state.global_step
        return ended

    def _inner_training_loop(self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None,
                             ignore_keys_for_eval=None):
        if resume_from_checkpoint is not None:
            self._checkpointed_step = checkpoint_step(Path(resume_from_checkpoint))
            if training_ended_at(resume_from_checkpoint) is not None:
                return self._ended_resume(Path(resume_from_checkpoint))
        return super()._inner_training_loop(batch_size=batch_size, args=args, resume_from_checkpoint=resume_from_checkpoint,
                                            trial=trial, ignore_keys_for_eval=ignore_keys_for_eval)

    def _ended_resume(self, checkpoint: Path):
        """A resume from a checkpoint whose training had ended: its trainer state, and no step (the weights are loaded)."""
        from transformers import TrainerState
        from transformers.trainer import TRAINER_STATE_NAME
        from transformers.trainer_utils import TrainOutput

        self.state = TrainerState.load_from_json(str(checkpoint / TRAINER_STATE_NAME))
        self.is_in_train = False
        loss = next((r["train_loss"] for r in reversed(self.state.log_history) if "train_loss" in r), 0.0)
        return TrainOutput(self.state.global_step, loss, {})


def write_training_ended(folder: Path, step: int, end: str) -> None:
    """Record in checkpoint ``folder`` that training ended at ``step`` by ``end`` (``policy.TRAINING_ENDED_FILE``);
    the first worker only, before the stamp."""
    if runs.is_writer():
        runs.write_json(Path(folder) / policy.TRAINING_ENDED_FILE,
                        {"format": policy.TRAINING_ENDED_FORMAT, "step": step, "end": end})


def training_ended_at(checkpoint: str | Path) -> str | None:
    """The planned end a checkpoint records (``policy.TRAINING_ENDED_FILE``), or None: training goes on from it.

    A record that cannot be read, of another format or naming another step than the checkpoint's is None too: the
    checkpoint verified against its stamp, which attests this file, so such a record was never one of ours.
    """
    path = Path(checkpoint) / policy.TRAINING_ENDED_FILE
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if (not isinstance(record, dict) or record.get("format") != policy.TRAINING_ENDED_FORMAT
            or record.get("step") != checkpoint_step(Path(checkpoint)) or not isinstance(record.get("end"), str)):
        return None
    return record["end"]


def stop_after_training(trainer, callbacks: "StageCallbacks") -> str | None:
    """The stop a run's end must answer: its reason, or None to go on to ``final/``.

    A stage calls it in every worker right after ``trainer.train()`` returns, before it decides how to close the run,
    and closes the run as stopped when it gives a reason (``final/`` is not written then).

    * A stop the last step's agreed end answered with its checkpoint (``StepEnd.stop_answered``) stands: the run
      is stopped when that step is before the last, and goes on to ``final/`` at the last step. No collective call.
    * Otherwise training ended by plan (a registered flag, or the last step), or a resume found it ended: a stop asked
      since (a signal, the STOP file) is agreed by every worker (the lowest-ranked asker's reason) and
      answered by a checkpoint of the ended state (``save_ended_state``: the step's own when one was saved or resumed
      from, else one saved now), which records the planned end, so a resume goes straight to ``final/``.

    A stop asked once this has chosen ``final/`` does not interrupt it: the stage writes ``final/`` and the run is done.
    With one worker no collective call is made.

    What counts as a stop asked here is a signal or the STOP file (``GracefulStop.pending``), never the disk floor
    (as the comment beside ``policy.STOP_REASON_ORDER`` says): the floor keeps room for a
    stop's checkpoint and for ``final/``, and once training has ended ``final/`` is what that room is for. A floor
    reading after the last agreement asks for nothing, and ``final/`` is written.
    """
    flags, stop = callbacks.flags, callbacks.stop
    end = None if flags is None else flags.step_end
    if end is not None and end.stop_answered and end.step == trainer.state.global_step:
        return stop.reason if trainer.state.global_step < trainer.state.max_steps else None
    pending = callbacks.graceful.pending()
    if agree.several():
        if not agree.any_raised([pending])[0]:
            return None
        stop.agree(agree.first_raised(agree.gather(stop.asked if pending else None)))
    elif not pending:
        return None
    save_ended_state(trainer)
    return stop.reason


def save_ended_state(trainer) -> None:
    """Save the checkpoint of the state training ended in, through the trainer's own save (the room, the stamp-safe
    write, every worker's files, the stamp after the barrier, the pruning), in every worker alike; nothing when this
    session's trainer already holds a checkpoint of this step (``EndOfTraining``: saved at it, or resumed from it)."""
    if getattr(trainer, "_checkpointed_step", None) == trainer.state.global_step:
        return
    trainer._save_checkpoint(trainer.model_wrapped, None)
    trainer.control = trainer.callback_handler.on_save(trainer.args, trainer.state, trainer.control)


class StrictAdapterResume:
    """Trainer mixin: a LoRA policy resumes its adapter from a checkpoint strictly; any other model exactly as before.

    transformers resumes a PEFT model through ``load_adapter``, which reads the checkpoint's own adapter configuration
    and only warns about keys it could not place. A LoRA run's policy already holds the recipe's adapter, so here the
    checkpoint's standard ``adapter_config.json`` must be ordinary LoRA (``adapter.check_ordinary_config``: no variant
    option, no unknown field, a causal LM) and that policy's own (``adapter.check_checkpoint_config``: rank, scale,
    dropout, targets, bound base), before any of its tensors is read, and its weights, read as bytes with a strictly checked header, are put in by
    ``lora.load_adapter_state`` (every tensor present, none extra, shapes and values exact); nothing else is
    consulted. The checkpoint's stamp was verified when the stage chose it (``choose_checkpoint``), and ``Trainer.train``
    calls this before it builds the optimizer (transformers 5.23). A model that is not a PEFT model takes the Trainer's
    own path, unchanged.
    """

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        target = self.model if model is None else model
        if not getattr(target, "peft_config", None) or type(target).__module__.split(".")[0] != "peft":
            return super()._load_from_checkpoint(resume_from_checkpoint, model)
        from ludus_core import adapter, lora

        adapter.check_checkpoint_config(Path(resume_from_checkpoint), target)
        stored = adapter.read_checkpoint_tensors(Path(resume_from_checkpoint))
        lora.load_adapter_state(target, stored)
        return None


class StageTrainerMixin(StrictAdapterResume, AgreedStepEnd, EndOfTraining, RandomStateNotice, RoomBeforeSave,
                        StampSafeSave):
    """What a stage's trainer puts first in its bases: a LoRA policy's strict resume, the agreed step end, the end of
    training, the random-state notice, room before a save and stamp-safe saves.

    It replaces ``StampSafeSave`` there (``class Trainer(StageTrainerMixin, transformers.Trainer)``); each part has
    one job and its own docstring. With one worker and no disk plan the step's agreement makes no collective call and
    no room is made before a save; the end of training, the random-state notice and, for a LoRA policy, the strict
    resume still apply, and a full-parameter model never takes ``StrictAdapterResume``'s path.
    """


# ---------------------------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------------------------


@dataclass
class StopRequest:
    """Why a run was asked to stop (None while it should keep going). Shared by the stop callbacks.

    One reason stands for the stop. Within a worker, when several are asked
    for, the one first in ``policy.STOP_REASON_ORDER`` (a reason it does not name ranks after those it does, in the
    order asked); across workers, the one the step's agreement hands it (``agree``), the lowest-ranked asking
    worker's, so every worker records the same reason.

    What this worker itself asked (``asked``) is kept apart from what an agreement handed it: an
    agreement reduces over the workers' own requests alone, so a reason received from an earlier agreement is never
    taken for a request of this worker's. ``reason`` is what the worker records: the agreed reason once an agreement
    has handed one, else its own (with one worker, always its own).
    """

    _asked: dict = field(default_factory=dict, repr=False)  # kind -> (order asked, the reason's words)
    _agreed: str | None = field(default=None, repr=False)  # the reason the last agreement handed this worker

    @property
    def asked(self) -> str | None:
        """This worker's own request: of the reasons it was asked, the first in the fixed order; None when it was asked none."""
        if not self._asked:
            return None
        return min(self._asked.items(), key=lambda item: (stop_reason_rank(item[0]), item[1][0]))[1][1]

    @property
    def reason(self) -> str | None:
        """The stop's reason as this worker records it: the agreed one when an agreement handed one, else its own."""
        return self._agreed if self._agreed is not None else self.asked

    def request(self, reason: str, kind: str | None = None) -> None:
        """Record that this worker was asked to stop, for ``reason`` (its kind, ``kind`` or the words themselves)."""
        kind = kind or reason
        self._asked.setdefault(kind, (len(self._asked), reason))

    def agree(self, reason: str) -> None:
        """Take the reason every worker agreed on (``agree_step_end``, ``agree_start``); this worker's own request stays its own."""
        self._agreed = reason


def stop_reason_rank(kind: str) -> int:
    """A stop reason's place in the fixed order (``policy.STOP_REASON_ORDER``); one it does not name comes after all."""
    order = policy.STOP_REASON_ORDER
    return order.index(kind) if kind in order else len(order)


def decided_by_agreement() -> bool:
    """True with several workers, where the stage's step-end decisions are taken by the agreement at the head of the
    step's end (``StepFlags.on_step_end``) and the deciding callbacks do nothing in their own."""
    return workers.worker_count() > 1


def stop_now(control) -> None:
    """Tell the Trainer to save a checkpoint after this step and then leave the loop."""
    control.should_save = True
    control.should_training_stop = True


class GracefulStop(TrainerCallback):
    """SIGTERM, SIGINT or a STOP file: finish the current step, checkpoint, stop.

    ``arm()`` installs the signal handlers (the stage arms it before anything heavy loads,
    so a signal during data or model loading is not lost) and ``disarm()`` restores the
    previous handlers. The handler only records the signal; the decision happens at the
    next step end, where the Trainer can save safely.

    When the stop lands: a stop during tokenizer or
    data loading ends the run before training (stopped at step 0, nothing to save). A
    signal that arrives while the model is loading, or while a checkpoint is being saved,
    is acted on at the next step boundary, so one more optimizer step may run before the
    stop checkpoint. It never interrupts a save.

    SIGQUIT forces an end. With several workers the supervisor kills them (``workers``); with one, the
    stage runs in the command's own process, so ``arm()`` also installs ``_on_force`` there: the run failed, one line,
    exit code ``policy.EXIT_FORCED``, as on several. SIGINT and SIGTERM are handled as above.
    """

    def __init__(self, run: runs.Run, stop: StopRequest, signals: tuple[str, ...] = policy.STOP_SIGNALS):
        self.run = run
        self.stop = stop
        self.signals = tuple(getattr(signal, name) for name in signals)
        self._previous: dict[int, object] = {}

    def arm(self) -> None:
        """Install the stop handlers, remembering the ones they replace; with one worker SIGQUIT's too."""
        for sig in self.signals:
            self._previous[sig] = signal.signal(sig, self._on_signal)
        if workers.worker_count() <= 1:
            self._previous[signal.SIGQUIT] = signal.signal(signal.SIGQUIT, self._on_force)

    def disarm(self) -> None:
        """Put back the handlers that were installed before ``arm``."""
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous.clear()

    def _on_signal(self, signum, frame) -> None:
        self.stop.request(signal.Signals(signum).name)

    def _on_force(self, signum, frame) -> None:
        """SIGQUIT on one worker: end now, as several workers do. The run is closed failed
        (``runs.finish``), ``policy.STAGE_FORCED`` is written straight to stderr's descriptor, and the process exits
        ``policy.EXIT_FORCED`` without unwinding: nothing more is saved or stamped, so a checkpoint the signal cut short
        has no stamp, never verifies, and is never counted. A run already closed (done, stopped) keeps its
        status; the exit happens even if closing the run fails.
        """
        try:
            if runs.read_status(self.run) == "running":  # a run already closed keeps its end
                runs.finish(self.run, "failed")
        finally:
            os.write(2, (policy.STAGE_FORCED + "\n").encode())
            os._exit(policy.EXIT_FORCED)

    def pending(self) -> bool:
        """True when a signal arrived or someone created the STOP file: this worker's own request (``StopRequest.asked``)."""
        if runs.stop_requested(self.run):
            self.stop.request(policy.STOP_FILE_REASON)
        return self.stop.asked is not None

    def decide(self, control):
        """This worker's decision at a step's end: a pending stop means save, then leave the loop."""
        if self.pending():
            stop_now(control)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        return control if decided_by_agreement() else self.decide(control)


class StepFlags(TrainerCallback):
    """The flags a step's end is agreed on: the stop request, and the names a pipeline registers.

    Shared, as the ``StopRequest`` is, by the stage's callbacks and its trainer (``AgreedStepEnd`` finds it among
    the trainer's callbacks and puts it first at a step's end). With several workers it takes the stage's
    step-end decisions itself, first (``conditions``: the stop, the disk floor, the timed checkpoint), and agrees
    them; what the rest of the step reads is ``agreed_stop`` and ``agreed``. A pipeline registers a flag of its own by name before training (``register``,
    such as RL's dev plateau) and raises it in its ``on_step_end`` (``raise_flag``), setting the control flag it
    means as well (a plateau sets ``should_training_stop``); after the step's agreement ``agreed`` says whether
    any worker raised it. The raised and agreed sets are cleared at every step's beginning, but for a flag raised after
    the step's own agreement (in a log or save callback), which counts at the next step's agreement. With
    one worker ``agreed`` is what this worker raised.
    """

    def __init__(self, stop: StopRequest, conditions: Sequence = ()):
        self.stop = stop
        self.conditions = tuple(conditions)  # the stage's step-end decisions (each has decide(control)), agreed first
        self._names: set[str] = set()
        self._checkpointed: set[str] = set()  # the registered flags that ask for a checkpoint with their end
        self._carried = False  # a stop this worker set on its own after a step's agreement, for the next agreement
        self.raised: set[str] = set()
        self._agreed: set[str] = set()
        self._agreed_stop: str | None = None
        self.installed = False  # set by AgreedStepEnd when the trainer carries it
        self.step_end: StepEnd | None = None  # how the last step's agreed end ended (AgreedStepEnd)
        self._closed = False  # the step's own agreement is taken: a flag raised now counts at the next one
        self._late: set[str] = set()  # flags raised after the step's own agreement, for the next step

    def register(self, name: str, *, checkpoint: bool = False) -> None:
        """Make ``name`` a flag of the agreement; every worker registers the same names (the same code does).

        A registered flag is how a stage ends training of its own accord: when any worker raises it,
        every worker leaves the loop at that step (``settle_step_end``), and the stage never sets the trainer's stop
        itself. ``checkpoint`` asks for that step's checkpoint with the end; by default there is none, as a planned
        end such as RL's plateau goes on to ``final/``.
        """
        if not isinstance(name, str) or not name or name in policy.AGREED_STEP_FLAGS:
            raise ValueError(f"a step flag needs a name of its own, not {name!r}")
        if not isinstance(checkpoint, bool):
            raise ValueError(f"checkpoint must be True or False, not {checkpoint!r}")
        self._names.add(name)
        if checkpoint:
            self._checkpointed.add(name)

    @property
    def names(self) -> tuple[str, ...]:
        """The registered names, sorted, so every worker lays the reduction out alike."""
        return tuple(sorted(self._names))

    def raise_flag(self, name: str) -> None:
        """Raise a registered flag for this step, in this worker; raised after the step's own agreement (in a log or
        save callback), it counts at the next step's agreement, never lost (a worker changes course only
        at an agreement)."""
        if name not in self._names:
            raise ValueError(f"step flag {name!r} is not registered (registered: {self.names})")
        (self._late if self._closed else self.raised).add(name)

    def close_step(self) -> None:
        """The step's own agreement is taken (``AgreedStepEnd``): a flag raised from now on is the next step's."""
        self._closed = True

    def agreed(self, name: str) -> bool:
        """Whether any worker raised ``name`` at this step (known once the step's end is agreed; with one worker,
        whether this one did)."""
        if workers.worker_count() <= 1:
            return name in self.raised
        return name in self._agreed

    @property
    def agreed_stop(self) -> str | None:
        """The stop every worker agreed on at the head of this step's end, or None.

        What a step-end callback reads, never the run's live ``StopRequest``, which a signal can change in one worker
        after the agreement: a callback that makes a collective call of its own (a shared dev evaluation, a wait
        while the first worker evaluates) then is entered by every worker or skipped by every worker. With one
        worker it is the live reason.
        """
        if workers.worker_count() <= 1:
            return self.stop.reason
        return self._agreed_stop

    def settle(self, agreed: set[str]) -> None:
        """Record the step's agreed flags (``agree_step_end``)."""
        self._agreed = set(agreed)

    def asks_checkpoint(self, name: str) -> bool:
        """Whether the registered flag ``name`` asks for its step's checkpoint with the end it brings (``register``)."""
        return name in self._checkpointed

    def carry_stop(self) -> None:
        """Keep a stop this worker set on its own after a step's agreement for the next step's agreement."""
        self._carried = True

    def take_carried_stop(self) -> bool:
        """The carried stop, once: what ``agree_step_end`` adds to this worker's own wish to leave the loop."""
        carried, self._carried = self._carried, False
        return carried

    def on_train_begin(self, args, state, control, **kwargs):
        """Refuse to train on several workers with a trainer that does not agree its steps' ends (no ``AgreedStepEnd``)."""
        if workers.worker_count() > 1 and not self.installed:
            raise RuntimeError("a stage on several workers needs stage.StageTrainerMixin first in its trainer's bases: "
                               "its steps' ends cannot be agreed without it")
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        self.raised.clear()
        self.raised |= self._late  # what was raised after the last step's own agreement counts at this one
        self._late.clear()
        self._closed = False
        self._agreed.clear()
        self._agreed_stop = None
        return control

    def on_step_end(self, args, state, control, **kwargs):
        """With several workers, the agreement first, before every other step-end action: this worker's
        stage decisions (the stop asked for, the disk floor, a checkpoint due: each condition's ``decide``), then
        ``agree_step_end``; what follows in the step reads the agreed flags (``agreed_stop``, ``agreed``). The
        conditions do nothing in their own ``on_step_end`` then (``decided_by_agreement``). With one worker nothing
        happens here: each condition decides in its own ``on_step_end``, as before."""
        if not decided_by_agreement():
            return control
        agree_decisions(control, self)
        self._agreed_stop = self.stop.reason
        return control


def agree_decisions(control, flags: StepFlags) -> None:
    """With several workers: this worker's stage decisions (each of ``flags.conditions``' ``decide``), then their
    agreement (``agree_step_end``). Taken at the head of a step's end and again just before the Trainer logs and
    saves, so a stop that arises in between (a signal, a STOP file made during the step's end) still ends that step,
    while every callback in between ran on the head's agreed view."""
    for condition in flags.conditions:
        condition.decide(control)
    agree_step_end(control, flags)


def agree_step_end(control, flags: StepFlags) -> None:
    """Make every worker's control and stop reason at this step's end the agreed ones.

    Each worker contributes, in ``policy.AGREED_STEP_FLAGS``' order then the registered names': whether it would
    save now (a checkpoint due, a stop asked for), whether it would leave the loop, whether a stop was asked
    of it (a signal, a STOP file, the disk floor), and each registered flag. One reduction ORs them
    (``agree.any_raised``); every worker then saves when any would, leaves when any would, and takes as its
    stop reason the lowest-ranked asking worker's, in place of its own (one more collective, only at a step where a
    stop was asked). "Asked" is what each worker itself asked (``StopRequest.asked``): a reason an
    earlier agreement of the same step handed a worker is not a request of its own, so a later agreement takes the
    lowest-ranked actual asker's. A stop this worker set on its own after the last agreement
    (``StepFlags.carry_stop``) counts as its wish to leave the loop, once. With
    one worker nothing changes: no collective call, and the registered flags agreed are the ones raised.
    """
    names = flags.names
    if not agree.several():
        flags.settle(flags.raised)
        return
    local = [control.should_save, control.should_training_stop or flags.take_carried_stop(), flags.stop.asked is not None,
             *(name in flags.raised for name in names)]
    agreed = agree.any_raised(local)
    control.should_save, control.should_training_stop = agreed[0], agreed[1]
    if agreed[2]:  # over what each worker itself asked: a reason an earlier agreement handed it is not a request
        flags.stop.agree(agree.first_raised(agree.gather(flags.stop.asked)))
    flags.settle({name for name, up in zip(names, agreed[len(policy.AGREED_STEP_FLAGS):]) if up})


def settle_step_end(control, flags: StepFlags) -> None:
    """What a step's agreed end carries, taken once per step in every worker alike.

    * A stop asked in any worker (the agreed reason: a signal, a STOP file, the disk floor) saves this step's
      checkpoint and leaves the loop in every worker, whatever was raised beside it: a stop always carries its
      checkpoint. With one worker the asking condition has done so in its own ``on_step_end`` already, so
      nothing changes there.
    * A registered flag raised in any worker (``StepFlags.agreed``) leaves the loop in every worker, and saves
      too only when it was registered with ``checkpoint=True``: a planned end goes on to ``final/`` as on one card.
    * The natural end (the Trainer's own ``should_training_stop`` at ``max_steps``, alike in every worker) adds
      nothing: no checkpoint more than before.
    ``AgreedStepEnd`` calls it after the step's own agreement and not again at the epoch's end, so nothing saves twice.
    """
    if decided_by_agreement() and flags.stop.reason is not None:
        stop_now(control)
    raised = [name for name in flags.names if flags.agreed(name)]
    if raised:
        control.should_training_stop = True
        if any(flags.asks_checkpoint(name) for name in raised):
            control.should_save = True


def agree_start(callbacks: "StageCallbacks") -> str | None:
    """The stop agreed before the first step: the reason, or None to train.

    A stage calls it once, in every worker, right after the workers' process group exists (the Trainer's
    arguments start it) and before the first step; with several workers a stage must not return on a stop of its
    own before this call, or its peers wait at the group's rendezvous for a worker that has left. Each worker
    contributes whether a stop is pending (``GracefulStop.pending``: a signal received during set-up, a STOP file
    already there); when any has one, every worker takes the lowest-ranked asker's reason and the stage closes
    the run as stopped before its first step (the first worker records it, ``runs.is_writer``), so the command
    exits 0. With one worker it is that worker's own check, as before: no collective call.
    """
    pending = callbacks.graceful.pending()
    if not agree.several():
        return callbacks.stop.reason if pending else None
    if not agree.any_raised([pending])[0]:
        return None
    callbacks.stop.agree(agree.first_raised(agree.gather(callbacks.stop.asked if pending else None)))
    return callbacks.stop.reason


class DiskGuard(TrainerCallback):
    """Stop cleanly (as GracefulStop does) when free disk falls to the policy floor."""

    def __init__(
        self,
        path: Path,
        stop: StopRequest,
        free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
        floor_gb: float = policy.DISK_FLOOR_GB,
    ):
        self.path = path
        self.stop = stop
        self.free_bytes = free_bytes
        self.floor_gb = guards.check_threshold("disk floor (GB)", floor_gb)  # fail at construction

    def decide(self, control):
        """This worker's decision at a step's end: free disk at the floor means stop, as a STOP file does."""
        if guards.disk_below_floor(self.path, free_bytes=self.free_bytes, floor_gb=self.floor_gb):
            self.stop.request(policy.DISK_FLOOR_REASON.format(floor_gb=self.floor_gb), kind=policy.DISK_FLOOR_KIND)
            stop_now(control)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        return control if decided_by_agreement() else self.decide(control)


class TimedCheckpoint(TrainerCallback):
    """Ask for a checkpoint once ``minutes`` have passed since the last one (or the start)."""

    def __init__(self, minutes: float = policy.TIMED_CHECKPOINT_MINUTES, clock: Callable[[], float] = time.monotonic):
        self.seconds = minutes * 60
        self.clock = clock
        self.last = clock()

    def on_train_begin(self, args, state, control, **kwargs):
        self.last = self.clock()
        return control

    def decide(self, control):
        """This worker's decision at a step's end: a checkpoint is due once ``minutes`` have passed."""
        if self.clock() - self.last >= self.seconds:
            control.should_save = True
        return control

    def on_step_end(self, args, state, control, **kwargs):
        return control if decided_by_agreement() else self.decide(control)

    def on_save(self, args, state, control, **kwargs):
        self.last = self.clock()
        return control


class CheckpointStamp(TrainerCallback):
    """Stamp ``checkpoint-<step>/`` once the Trainer has written all of it.

    The stamp attests to the files (name, size and SHA-256 of each), so resume can tell a
    complete checkpoint from one that was cut short or changed after it was written.
    """

    def on_save(self, args, state, control, **kwargs):
        agree.barrier()  # every worker has written its files of this checkpoint (its save ends before on_save)
        if not runs.is_writer():
            return control
        folder = Path(args.output_dir) / f"{policy.CHECKPOINT_PREFIX}{state.global_step}"
        if (folder / "trainer_state.json").is_file():  # the Trainer writes this file last
            write_stamp(folder, state.global_step)
        return control


class CheckpointRetention(TrainerCallback):
    """After a checkpoint is stamped, keep the newest ``keep`` stamped checkpoints and no others.

    Runs after CheckpointStamp in the callback order, so a failure before or during stamping
    never deletes anything: the previous stamped checkpoints are still there. With a ``KeepResumed``
    (``stage_callbacks`` gives it one), the checkpoint the run resumed from is not pruned until a
    newer one is stamped and verified.
    """

    def __init__(self, keep: int = policy.CHECKPOINTS_KEPT, keeper: "KeepResumed | None" = None):
        self.keep = keep
        self.keeper = keeper

    def on_save(self, args, state, control, **kwargs):
        if runs.is_writer():  # one pruner, after the one stamper
            checkpoints_dir = Path(args.output_dir)
            prune_checkpoints(checkpoints_dir, self.keep,
                              may_remove=None if self.keeper is None else self.keeper.remover(checkpoints_dir))
        return control


class KeepResumed(TrainerCallback):
    """The checkpoint a run resumed from stays until a newer one is stamped and verified.

    A resume verified that checkpoint (``choose_checkpoint``) and set aside every newer one that did not, so it is the
    run's one checkpoint known to be good. The room (``remove_oldest_for_room``) and the pruning (``prune_checkpoints``)
    ask ``may_remove`` before they remove anything: the resumed checkpoint may go only once a newer stamped one passes
    ``verify_stamp`` (checked then, once; from that moment the protection ends for the session, since every later
    checkpoint is newer still). Which checkpoint the run resumed from is read when training begins: the Trainer has
    restored its step then, and names a checkpoint ``checkpoint-<step>`` in its output folder (transformers 5.23,
    ``_save_checkpoint``). A fresh run resumed from nothing, so nothing changes for it.
    """

    def __init__(self, verify: Callable[[Path], str | None] | None = None):
        self.resumed: Path | None = None
        self.verify = verify  # None: verify_stamp, looked up when used

    def on_train_begin(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f"{policy.CHECKPOINT_PREFIX}{state.global_step}"
        self.resumed = folder if state.global_step > 0 and (folder / policy.CHECKPOINT_STAMP_FILE).is_file() else None
        return control

    def protected(self, checkpoints_dir: Path) -> Path | None:
        """The checkpoint no removal may take now: the resumed one while no newer stamped one verifies, else None."""
        if self.resumed is None or not self.resumed.is_dir():
            return None
        step = checkpoint_step(self.resumed)
        newer = [p for p in stamped_checkpoints(checkpoints_dir) if checkpoint_step(p) > step]
        if newer and (self.verify or verify_stamp)(newer[-1]) is None:
            self.resumed = None  # a newer one is stamped and verified: the resumed one is an old checkpoint from now on
            return None
        return self.resumed

    def remover(self, checkpoints_dir: Path) -> Callable[[Path], bool]:
        """What a removal asks of a checkpoint in ``checkpoints_dir``: whether it may go (only the protected one may not).
        Lazy: a newer checkpoint is verified only when the resumed one is the one about to go."""
        return lambda path: self.resumed is None or Path(path) != self.resumed or self.protected(checkpoints_dir) is None


class DiskRoom(TrainerCallback):
    """The run's disk plan at a save: when the new checkpoint would not fit above the floor, the oldest go.

    ``RoomBeforeSave`` calls ``make_room`` just before every checkpoint is written, which with several workers is a
    save they all agreed on. Only the first worker measures and decides (``runs.is_writer``, the
    one-writer rule); the others never read the disk for it or remove anything. It has no hook of its
    own: the Trainer's callback list only carries it to the mixin. The plan's floor is not decided here: it is the
    disk guard's, one of the conditions the step's agreement decides (``stage_callbacks``).
    """

    def __init__(self, run: runs.Run, plan, free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
                 keeper: "KeepResumed | None" = None):
        self.run = run
        self.plan = plan
        self.free_bytes = free_bytes
        self.keeper = keeper  # the checkpoint the run resumed from stays until a newer one verifies

    def make_room(self, checkpoints_dir: Path, step: int | None = None) -> list[Path]:
        """Remove the oldest stamped checkpoints that may go (``remove_oldest_for_room``) and record each removal in
        metrics.jsonl; then refuse (``disk.DiskRefused``, one line) when checkpoint ``step`` could not be written at all
        even so (``room_shortfall``), before anything of it is written."""
        if not runs.is_writer():
            return []
        may_remove = None if self.keeper is None else self.keeper.remover(checkpoints_dir)
        removed = remove_oldest_for_room(checkpoints_dir, self.plan, path=self.run.path, free_bytes=self.free_bytes,
                                         may_remove=may_remove)
        for path, free, needed in removed:
            runs.append_metrics(self.run, {"kind": policy.ROOM_MADE_KIND, "removed": path.name, "free_bytes": free,
                                           "needed_bytes": needed})
        short = room_shortfall(checkpoints_dir, self.plan, path=self.run.path, free_bytes=self.free_bytes)
        if short is not None:
            raise disk.DiskRefused(no_room_line(checkpoints_dir, step, *short, path=self.run.path, plan=self.plan,
                                                kept=None if self.keeper is None else self.keeper.resumed))
        return [path for path, _, _ in removed]


class Throughput(TrainerCallback):
    """Real tokens per second and elapsed time, at each log, into metrics.jsonl.

    Counts the Trainer's ``num_input_tokens_seen`` in ``non_padding`` mode (attention-mask
    tokens), so padding never inflates the rate. On resume the count continues from the
    checkpoint, and the rate is measured within this session only.
    """

    def __init__(self, run: runs.Run, clock: Callable[[], float] = time.monotonic):
        self.run = run
        self.clock = clock
        self.start = self.last_time = clock()
        self.last_tokens = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = self.last_time = self.clock()
        self.last_tokens = state.num_input_tokens_seen
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        now, tokens = self.clock(), state.num_input_tokens_seen
        elapsed = now - self.last_time
        if elapsed > 0 and tokens > self.last_tokens:
            runs.append_metrics(
                self.run,
                {
                    "kind": "throughput",
                    "step": state.global_step,
                    "tokens_seen": tokens,
                    "tokens_per_second": round((tokens - self.last_tokens) / elapsed, 1),
                    "elapsed_seconds": round(now - self.start, 1),
                },
            )
            self.last_time, self.last_tokens = now, tokens
        return control


class MetricsLog(TrainerCallback):
    """Every Trainer log (train loss, learning rate, grad norm, eval loss) into metrics.jsonl."""

    def __init__(self, run: runs.Run):
        self.run = run

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            kind = "eval" if any(key.startswith("eval_") for key in logs) else "train"
            runs.append_metrics(self.run, {"kind": kind, "step": state.global_step, "epoch": state.epoch, **logs})
        return control


# ---------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------


def stamped_checkpoints(checkpoints_dir: Path) -> list[Path]:
    """Complete checkpoints in a run, oldest step first (a name that is not a checkpoint's is skipped)."""
    found = []
    for path in Path(checkpoints_dir).glob(f"{policy.CHECKPOINT_PREFIX}*"):
        step = checkpoint_step(path)
        if step is not None and (path / policy.CHECKPOINT_STAMP_FILE).is_file():
            found.append((step, path))
    return [path for _, path in sorted(found)]


def file_digest(path: Path, *, fsync: bool = policy.STAMP_FSYNC) -> dict:
    """Size and SHA-256 of one file, flushed to disk first when ``fsync`` is set."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        if fsync:
            os.fsync(fh.fileno())
        for chunk in iter(lambda: fh.read(policy.HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def is_stamp_file(path: Path) -> bool:
    """The stamp and any temporary file of it (``LUDUS_STAMPED.tmp``): never part of what a stamp attests.

    A stamp that listed itself, or the temporary file it is published from, could never
    verify.
    """
    return path.name == policy.CHECKPOINT_STAMP_FILE or path.name.startswith(policy.CHECKPOINT_STAMP_FILE + ".")


def checkpoint_manifest(folder: Path, *, fsync: bool = policy.STAMP_FSYNC) -> dict[str, dict]:
    """Every file under a checkpoint directory (the stamp and its temporaries excluded), with size and hash."""
    files = sorted(p for p in Path(folder).rglob("*") if p.is_file() and not is_stamp_file(p))
    return {p.relative_to(folder).as_posix(): file_digest(p, fsync=fsync) for p in files}


def write_stamp(folder: Path, step: int) -> dict:
    """Hash every file of a finished checkpoint and write the stamp atomically (temp file, rename).

    The first worker only (``runs.is_writer``); another worker writes nothing and gets None.
    """
    if not runs.is_writer():
        return None
    record = {"format": policy.STAMP_FORMAT, "step": step, "files": checkpoint_manifest(folder)}
    runs.write_json(Path(folder) / policy.CHECKPOINT_STAMP_FILE, record)
    return record


def verify_stamp(folder: Path) -> str | None:
    """None when a checkpoint matches its stamp exactly; otherwise the first reason it does not.

    Exactly means: the stamp is readable and of our format, names this directory's step,
    every file it lists is present with the recorded size and SHA-256, and no file is
    present that it does not list. Verification never raises: a file that cannot be read, a stamp entry of the wrong shape or any other surprise
    is a reason to reject this checkpoint, so resume falls back to an older one.
    """
    try:
        return _verify_stamp(Path(folder))
    except Exception as err:  # noqa: BLE001 - every failure is a rejection, by rule
        return f"verification failed ({type(err).__name__}: {err})"


def _verify_stamp(folder: Path) -> str | None:
    """The checks of verify_stamp; may raise, and verify_stamp turns that into a reason."""
    import json

    try:
        record = json.loads((folder / policy.CHECKPOINT_STAMP_FILE).read_text())
    except (OSError, ValueError) as err:
        return f"stamp unreadable ({type(err).__name__})"
    if not isinstance(record, dict) or record.get("format") != policy.STAMP_FORMAT or not isinstance(record.get("files"), dict):
        return "stamp is not in the current format"
    if record.get("step") != checkpoint_step(folder):
        return f"stamp names step {record.get('step')}, directory is {folder.name}"
    listed = record["files"]
    for name, want in listed.items():
        reason = _malformed_entry(name, want)
        if reason:
            return reason
    present = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and not is_stamp_file(p)}
    for name in sorted(present - set(listed)):
        return f"{name} is not attested by the stamp"
    for name, want in sorted(listed.items()):
        path = folder / name
        if not path.is_file():
            return f"{name} is missing"
        size = path.stat().st_size
        if size != want["size"]:
            return f"{name} is {size} bytes, the stamp says {want['size']}"
        try:
            digest = file_digest(path, fsync=False)["sha256"]
        except OSError as err:
            return f"{name} cannot be read ({err.strerror or err})"
        if digest != want["sha256"]:
            return f"{name} does not match its SHA-256 in the stamp"
    return None


def _malformed_entry(name, want) -> str | None:
    """Why one stamp entry is not ``relative/path: {"size": int, "sha256": str}``, or None."""
    if not isinstance(name, str) or not name or name.startswith("/") or ".." in Path(name).parts:
        return f"stamp lists a file name that is not a path inside the checkpoint: {name!r}"
    if not isinstance(want, dict):
        return f"stamp entry for {name} is {type(want).__name__}, not a size and hash"
    size, sha = want.get("size"), want.get("sha256")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0 or not isinstance(sha, str):
        return f"stamp entry for {name} is malformed: {want!r}"
    return None


def latest_verified_checkpoint(checkpoints_dir: Path) -> tuple[Path | None, list[tuple[Path, str]]]:
    """The newest stamped checkpoint that matches its stamp, and the newer ones that did not."""
    rejected = []
    for path in reversed(stamped_checkpoints(checkpoints_dir)):
        reason = verify_stamp(path)
        if reason is None:
            return path, rejected
        rejected.append((path, reason))
    return None, rejected


def checkpoint_step(path: Path) -> int | None:
    """The step a ``checkpoint-<step>`` directory name records, or None when the name is not a checkpoint's.

    The one place a step is read from a name: listing, pruning, the stamp's step check and
    resume's choice all ask this. A step is plain ASCII digits and nothing else (the check ``guards`` makes of nvidia-smi's numbers). ``str.isdigit`` alone also accepts
    superscripts and the digits of other scripts, and ``int`` then raises on some of them
    (``checkpoint-²`` beside real checkpoints made the listing raise) and reads others as a
    step this code never wrote (``checkpoint-１２``); such a directory is not a checkpoint at
    all. A directory name is at most 255 bytes, far below where ``int`` refuses a digit string.
    """
    name = Path(path).name
    if not name.startswith(policy.CHECKPOINT_PREFIX):
        return None
    suffix = name[len(policy.CHECKPOINT_PREFIX) :]
    return int(suffix) if suffix.isascii() and suffix.isdigit() else None


def prune_checkpoints(checkpoints_dir: Path, keep: int, *, may_remove: Callable[[Path], bool] | None = None) -> list[Path]:
    """Delete checkpoints beyond the newest ``keep`` stamped ones; return what was deleted.

    An unstamped directory never counts toward ``keep``. Unstamped directories older than
    the newest stamped checkpoint are leftovers of an interrupted save and are deleted;
    newer ones are left alone. With no stamped checkpoint at all nothing is deleted, since
    nothing could be shown to be safe to keep. ``may_remove`` (``KeepResumed.remover``) is asked
    of each stamped checkpoint before it goes: one it says no to stays.
    """
    if keep <= 0:
        raise ValueError(f"keep must be positive, got {keep}")
    if not runs.is_writer():  # one pruner
        return []
    stamped = stamped_checkpoints(checkpoints_dir)
    if not stamped:
        return []
    newest = checkpoint_step(stamped[-1])
    doomed = [path for path in stamped[:-keep] if may_remove is None or may_remove(path)]
    for path in Path(checkpoints_dir).glob(f"{policy.CHECKPOINT_PREFIX}*"):
        step = checkpoint_step(path)
        if path.is_dir() and step is not None and step < newest and path not in stamped:
            doomed.append(path)
    for path in doomed:
        shutil.rmtree(path)
    return sorted(doomed, key=lambda p: checkpoint_step(p))


def remove_oldest_for_room(checkpoints_dir: Path, plan, *, path: str | Path,
                           free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
                           may_remove: Callable[[Path], bool] | None = None) -> list[tuple[Path, int, int]]:
    """Before a checkpoint is written: while it would not fit above the plan's floor, remove the oldest stamped one.

    A new checkpoint needs its size (``next_checkpoint_bytes``) above the floor (``plan.floor_bytes``), read at
    ``path``. While the free space falls short and more than one stamped checkpoint is there, the oldest that may go is
    removed (never the newest, so at every instant at least one stamped checkpoint remains, and never one
    ``may_remove`` says no to: the checkpoint the run resumed from, until a newer one verifies). A free
    space that cannot be read removes nothing (the disk guard stops the run at the step's end for it). Returns each
    removal with the free and needed bytes that called for it. With room it removes nothing: the order stays, the new
    one stamped and then the oldest pruned (``CheckpointRetention``).
    """
    removed = []
    while True:
        stamped = stamped_checkpoints(Path(checkpoints_dir))
        if len(stamped) <= 1:
            return removed
        try:
            free = int(free_bytes(path))
        except Exception:
            return removed
        needed = next_checkpoint_bytes(checkpoints_dir, plan) + plan.floor_bytes
        if free >= needed:
            return removed
        oldest = next((p for p in stamped[:-1] if may_remove is None or may_remove(p)), None)
        if oldest is None:
            return removed
        shutil.rmtree(oldest)
        removed.append((oldest, free, needed))


def next_checkpoint_bytes(checkpoints_dir: Path, plan) -> int:
    """What the next checkpoint will take: the plan's estimate, or the newest stamped one's as it lies, when larger."""
    stamped = stamped_checkpoints(Path(checkpoints_dir))
    return max(plan.sizes.checkpoint_bytes, disk.folder_bytes(stamped[-1]) if stamped else 0)


def room_shortfall(checkpoints_dir: Path, plan, *, path: str | Path,
                   free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes) -> tuple[int, int] | None:
    """(free, needed) when the next checkpoint could not be written at all, its whole size more than the free space;
    None when it can, or when the free space cannot be read (as for the room: the disk guard answers that).

    Between its size and its size above the floor the save goes ahead: the floor is the reserve
    the floor's own stop writes its checkpoint into, and the disk guard stops the run at the next step's end.
    """
    try:
        free = int(free_bytes(path))
    except Exception:
        return None
    needed = next_checkpoint_bytes(checkpoints_dir, plan)
    return (free, needed) if free < needed else None


def no_room_line(checkpoints_dir: Path, step: int | None, free: int, needed: int, *, path: str | Path, plan,
                 kept: Path | None) -> str:
    """The refusal of a save that cannot be written, one line with the figures: what it needs, what is
    free, what stays and why, and what the checkpoints a resume set aside hold."""
    checkpoints_dir = Path(checkpoints_dir)
    name = f"{policy.CHECKPOINT_PREFIX}{step}" if step is not None else "the next checkpoint"
    stamped = stamped_checkpoints(checkpoints_dir)
    if kept is not None and kept in stamped:
        stays = (f"{kept.name} ({disk.gb(disk.folder_bytes(kept))} GB) stays: the run resumed from it, and it goes only "
                 f"once a newer checkpoint is stamped and verified")
    elif stamped:
        stays = f"{stamped[-1].name} ({disk.gb(disk.folder_bytes(stamped[-1]))} GB) stays: the run's last stamped checkpoint"
    else:
        stays = "no stamped checkpoint is left to remove"
    aside = checkpoints_dir.parent / policy.SET_ASIDE_DIR
    held = [p for p in aside.iterdir() if p.is_dir()] if aside.is_dir() else []
    beside = (f"; {len(held)} checkpoint{'s' if len(held) != 1 else ''} a resume set aside in {aside} hold "
              f"{disk.gb(sum(disk.folder_bytes(p) for p in held))} GB" if held else "")
    return (f"{name} cannot be written: it needs {disk.gb(needed)} GB and {disk.gb(free)} GB is free at {path} with "
            f"every checkpoint that may go removed (the floor is {disk.gb(plan.floor_bytes)} GB); {stays}{beside}; "
            f"free {disk.gb(needed - free)} GB or more and resume the run")


def latest_stamped_checkpoint(checkpoints_dir: Path) -> Path | None:
    """The newest complete checkpoint, or None when the run has none."""
    stamped = stamped_checkpoints(checkpoints_dir)
    return stamped[-1] if stamped else None


def choose_checkpoint(checkpoints_dir: Path, *, plan: "disk.DiskPlan | None" = None,
                      free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes, keep_hint: str | None = None):
    """The newest checkpoint that matches its stamp; each newer one that does not is set aside, saying so.

    With the run's disk ``plan``, the resume's disk check is made again here, once the
    rejected checkpoints are set aside and before any step: ``disk.refuse_unless_room_to_resume`` on the run
    directory (``checkpoints_dir``'s parent), crediting none of the rejected ones, read by ``free_bytes``;
    ``disk.DiskRefused`` when the room is not there. A pipeline that hands its plan here cannot forget the second
    check. Only the first worker measures and decides (``runs.is_writer``, the one-writer rule, as for the
    room at a save): another worker reading the disk once the first has reopened the run could disagree by the bytes
    it wrote, and the first worker's refusal ends them all.
    Without a plan, nothing is checked.

    Shared by every stage's ``--resume``. Refuses (RunError, before the run is touched, nothing
    moved) when stamped checkpoints exist but none matches its stamp: continuing from step 0 then
    would silently discard the training done. A run with no stamped checkpoint at all (stopped
    before its first save) starts over.

    Only a checkpoint that verifies counts: before the run
    goes on, every newer one that was rejected is moved out of the checkpoints (``set_aside``), so
    nothing later counts its stale stamp, resumes from it or overwrites it, and the one line said for
    it names where it went. The first worker moves it and says so (``runs.is_writer``); the others
    only read. Returns the chosen checkpoint and the rejected ones as they were found (their
    original paths, each with its reason).
    """
    checkpoint, rejected = latest_verified_checkpoint(checkpoints_dir)
    if checkpoint is None and rejected:
        for path, reason in rejected:
            print(f"ludus_core: {path.name} does not match its stamp ({reason})", file=sys.stderr)
        details = "; ".join(f"{p.name}: {r}" for p, r in rejected)
        raise runs.RunError(f"no stamped checkpoint in {checkpoints_dir} matches its stamp ({details})")
    for path, reason in rejected:
        aside = set_aside(path, reason)
        if aside is not None:
            print(f"ludus_core: {path.name} does not match its stamp ({reason}); falling back to an older checkpoint, "
                  f"{checkpoint.name}; {path.name} is set aside as {aside}", file=sys.stderr)
    if runs.is_writer():
        disk.refuse_unless_room_to_resume(Path(checkpoints_dir).parent, plan, free_bytes=free_bytes,
                                          excluding=[path for path, _ in rejected], keep_hint=keep_hint)
    return checkpoint, rejected


def set_aside(checkpoint: Path, reason: str) -> Path | None:
    """Move a checkpoint a resume rejected out of the run's checkpoints; where it went, or None in a worker
    other than the first, which moves nothing.

    Into ``policy.SET_ASIDE_DIR`` beside the checkpoints' folder (the run's own folder, so a rename, never a copy),
    named after the checkpoint and why (``checkpoint-4.does-not-match-its-stamp``; a number follows when that name is
    taken), with a record of the reason and the time beside it (the same name and ``policy.SET_ASIDE_RECORD_SUFFIX``).
    It is never counted, resumed from or removed by the library: what is in it is the person's to keep or delete.
    """
    if not runs.is_writer():
        return None
    checkpoint = Path(checkpoint)
    folder = checkpoint.parent.parent / policy.SET_ASIDE_DIR
    folder.mkdir(exist_ok=True)
    base = f"{checkpoint.name}{policy.SET_ASIDE_WHY}"
    target, number = folder / base, 1
    while target.exists() or target.with_name(target.name + policy.SET_ASIDE_RECORD_SUFFIX).exists():
        number += 1
        target = folder / f"{base}.{number}"
    os.rename(checkpoint, target)
    runs.write_json(target.with_name(target.name + policy.SET_ASIDE_RECORD_SUFFIX),
                    {"checkpoint": checkpoint.name, "reason": reason, "set_aside_at": runs.utc_now().isoformat()})
    return target


# ---------------------------------------------------------------------------------------
# final/
# ---------------------------------------------------------------------------------------


def write_final(trainer, tokenizer, run: runs.Run, *, pipeline: str, generation=None) -> None:
    """Write the model the next stage loads into ``run.final``: weights, tokenizer, generation config, origin.

    The generation config (``generation``, a run's own frozen copy, or else ``generation_config``)
    ends generation at either end token and pads with the pad token, so a loader needs no
    knowledge of how the model was trained. ``ludus_model.json`` says
    which pipeline and run wrote it, in which chat format, with the chat template's hash and the
    code's commit (``model_origin``). The format is the one the tokenizer carries
    (``chat.installed_format``: its template and its EOS), so a stage trained in ``tulu``
    records ``tulu`` without being told; a tokenizer carrying no format of this library is refused.
    Every training stage ends with this, so SFT's and RL's ``final/`` are the same shape. The first
    worker only (``runs.is_writer``): another writes nothing (transformers saves the model in process
    0 alone, so another worker would have written a ``final/`` without weights).
    """
    if not runs.is_writer():
        return
    final_dir = run.final
    model = trainer.model
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config = generation if generation is not None else generation_config(tokenizer)
    trainer.save_model(str(final_dir))  # safetensors weights, config, generation config, tokenizer
    tokenizer.save_pretrained(str(final_dir))
    chat_format = chat.installed_format(tokenizer)
    if chat_format is None:
        raise RuntimeError("final/ would be written without one of this library's chat formats")
    write_model_origin(final_dir, model_origin(pipeline, run, chat_format))


# ---------------------------------------------------------------------------------------
# Values that are not finite: training stops, and no such model is stamped. One home for both pipelines.
# ---------------------------------------------------------------------------------------


class TrainingDiverged(Refusal, RuntimeError):
    """Training produced a value that is not a finite number: the run stops, failed, in one line.

    A logged training figure the stage watches that is NaN, infinite or not a number at all ends
    the run at that step (``NonFiniteStop``), and weights holding such a value are never written
    to ``final/`` (``refuse_non_finite_weights``). A refusal of the run: the stage
    records it and closes the run ``failed``, and the command ends with one line, exit code 2.
    """


def is_finite_number(value) -> bool:
    """True for a finite int or float; a bool, None, NaN, an infinity or anything else is not one."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def non_finite_logged(logs: Mapping, watched: Sequence[str]) -> list[tuple[str, object]]:
    """Every watched figure of one training step's log that is present and not a finite number, in ``watched`` order.

    A figure that is absent is not a finding (transformers logs the gradient norm only when it
    computes one). A value of None is one (TRL logs None for a reward none of whose values was a
    number), and so is anything that is not an int or a float. A record of an evaluation (a key
    starting ``policy.EVAL_LOG_PREFIX``) is not a training step and is not read; neither are the
    end-of-training summary's keys (``train_loss``), which no stage watches.
    """
    if any(str(key).startswith(policy.EVAL_LOG_PREFIX) for key in logs):
        return []
    return [(key, logs[key]) for key in watched if key in logs and not is_finite_number(logs[key])]


def diverged_at(step: int, found: Sequence[tuple[str, object]]) -> TrainingDiverged:
    """The refusal of a run whose logged step ``step`` holds the figures ``found``, not finite: one line naming each.

    Words from ``policy.NONFINITE_WATCH_WORDS`` (a figure it does not name is named by its key):
    ``training stopped at step 3: its loss is nan and its gradient norm is nan, not a finite number;
    the run is failed and no final/ is written``.
    """
    what = " and ".join(f"its {policy.NONFINITE_WATCH_WORDS.get(key, key)} is {value!r}" for key, value in found)
    return TrainingDiverged(f"training stopped at step {step}: {what}, not a finite number; the run is failed and no "
                            f"final/ is written")


class NonFiniteStop(TrainerCallback):
    """At the first logged training step one of whose watched figures is not a finite number, end the run.

    ``watched`` is the stage's own list of log keys, in the order the refusal names them: the SFT
    stage watches its loss and gradient norm (``("loss", "grad_norm")``); the RL stage its gradient
    norm and mean reward before its loss (``("grad_norm", "reward", "loss")``), because GRPO's logged
    loss is zero by construction (the advantages are centred within each prompt's group) and says
    nothing alone. Raises ``TrainingDiverged`` (``diverged_at``) from ``on_log``. Install it after the
    stage's metrics log, so the step is on record first; the Trainer logs a step before it saves
    one, so no checkpoint of the diverged step is written. A stage that watches its loss passes
    ``logging_nan_inf_filter=policy.LOG_NONFINITE_LOSS_FILTERED`` to its Trainer arguments, or
    transformers logs a non-finite step's loss as the mean of its window's other steps. It only
    reads, so a healthy run is unchanged.
    """

    def __init__(self, watched: Sequence[str]):
        watched = tuple(watched)
        if not watched or not all(isinstance(key, str) and key for key in watched):
            raise ValueError(f"NonFiniteStop needs the log keys it watches, got {watched!r}")
        self.watched = watched

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Read one log record; raise ``TrainingDiverged`` when a watched figure is not finite.

        With several workers the verdict is agreed (across workers): every worker logs at the
        same steps, so each contributes whether it found one, and when any did, every worker raises the same
        line, the lowest-ranked finder's, at this log. So no worker trains on, saves, or stamps a ``final/``.
        """
        found = non_finite_logged(logs or {}, self.watched)
        if agree.several():
            if agree.any_raised([bool(found)])[0]:
                raise diverged_at(state.global_step, agree.first_raised(agree.gather(found or None)))
            return control
        if found:
            raise diverged_at(state.global_step, found)
        return control


def non_finite_values(model) -> tuple[int, int, str | None]:
    """How many of the values the model saves are not finite, of how many, and the first tensor holding one.

    Every floating-point tensor of the state dict (what saving the model writes), in its order; a
    tensor tied to another (a tied output head is the input embedding) is one tensor in memory and
    is saved once, so it is counted once. Each is read in chunks of ``policy.NONFINITE_CHECK_CHUNK``
    elements, so the check needs little memory beside the weights at the end of a run on a full card.
    """
    bad, total, first, seen = 0, 0, None, set()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if not tensor.is_floating_point() or tensor.numel() == 0 or tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            flat = tensor.detach().reshape(-1)
            count = sum(int((~torch.isfinite(chunk)).sum()) for chunk in flat.split(policy.NONFINITE_CHECK_CHUNK))
            total += tensor.numel()
            if count and first is None:
                first = name
            bad += count
    return bad, total, first


def refuse_non_finite_weights(model, *, step: int | None = None) -> None:
    """Refuse (``TrainingDiverged``) to write ``final/`` from a model any of whose saved values is not finite.

    Called by a stage just before ``write_final``. The line says how much of the model is lost and
    names the first tensor, and the step after which it was found when the caller gives it:
    ``final/ is not written: after step 3, 1 of the trained model's <N> values are not finite (the
    first in <tensor>); the run is failed``.
    """
    bad, total, first = non_finite_values(model)
    if bad:
        after = f"after step {step}, " if step is not None else ""
        raise TrainingDiverged(f"final/ is not written: {after}{bad:,} of the trained model's {total:,} values are not "
                               f"finite (the first in {first}); the run is failed")


# ---------------------------------------------------------------------------------------
# Random training layers, and parts whose buffers training changes: a run on several workers
# needs none. One home for both pipelines.
# ---------------------------------------------------------------------------------------


class RandomLayersRefused(Refusal, ValueError):
    """A run on several workers was asked of a model that draws random numbers while training."""


def random_training_layers(model) -> list[tuple[str, float]]:
    """Every part of ``model`` that draws random numbers while training, as (its dotted name, its probability).

    A dropout draws from each process's own random stream, so with a dropout above zero the gradients of a step
    differ with the number of workers by more than rounding, whatever the sampler does. Two forms are found, in
    module order: a torch dropout module (``torch.nn.Dropout`` and its kin) with ``p`` above zero, named by its
    module; and a number above zero held by a module under a name containing one of
    ``policy.DROPOUT_ATTRIBUTE_WORDS``, which is how transformers' attention keeps its dropout and passes it to
    the attention function while training (Qwen3's and OLMo 2's ``attention_dropout``), named module.attribute.
    Read in transformers 5.23. Both count whatever mode the model is in now: the question is what training does.
    """
    found = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            if module.p > 0:
                found.append((name or type(module).__name__, float(module.p)))
            continue
        for attribute, value in vars(module).items():
            if (any(word in attribute.lower() for word in policy.DROPOUT_ATTRIBUTE_WORDS)
                    and isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0):
                found.append((f"{name}.{attribute}" if name else attribute, float(value)))
    return found


def refuse_random_layers(model, *, worker_count: int | None = None) -> None:
    """Refuse (``RandomLayersRefused``, one line) a run on several workers of a model with a random training layer.

    For a pipeline to call, in every worker, once the model is loaded, when several workers are asked for
    (``worker_count``, else ``workers.worker_count()``). The line names how many parts draw random numbers and the
    first of them. On one worker nothing is refused: one card's run is what it always was.
    """
    count = workers.worker_count() if worker_count is None else worker_count
    if count <= 1:
        return
    found = random_training_layers(model)
    if found:
        name, probability = found[0]
        raise RandomLayersRefused(f"a run on {count} workers needs a model with no random training layers: "
                                  f"{len(found)} of its parts have a dropout above zero, the first {name} "
                                  f"({probability:g}); each worker would draw its own, so the steps would differ with "
                                  f"the number of cards: train it on one card, or with its dropout set to 0")


class ChangingBuffersRefused(Refusal, ValueError):
    """A run on several workers of a model holding a part whose buffers training changes."""


def changing_buffer_parts(model) -> list[tuple[str, str]]:
    """Every part of ``model`` whose buffers training changes, as (its name, why), in the model's own order.

    With several workers buffers are not broadcast between them (each pipeline turns transformers'
    ``ddp_broadcast_buffers`` off): each worker keeps its own, which is exact only when the buffers are
    constants, as our models' are (a rotary embedding's inverse frequencies, computed alike in every worker when the
    model is built). Two kinds of part change theirs, read in transformers 5.23 and torch 2.12: a layer that keeps
    **running statistics** (torch's batch and instance norms with ``track_running_stats``), whose mean and variance
    move with every batch a worker sees; and a rotary embedding whose frequencies follow the **length it sees**
    (``changes_with_length``: transformers' ``dynamic_rope_update`` rewrites ``inv_freq`` in the forward pass). Both
    pipelines call this one rule.
    """
    found = []
    for name, module in model.named_modules():
        if getattr(module, "track_running_stats", False) is True:
            found.append((name, f"{type(module).__name__} keeps running statistics"))
            continue
        rope = getattr(module, "rope_type", None)
        kinds = list(rope.values()) if isinstance(rope, dict) else [rope]
        changing = [kind for kind in kinds if isinstance(kind, str) and changes_with_length(kind)]
        if changing:
            found.append((name, f"its rotary embedding ({changing[0]}) recomputes its frequencies from the length it sees"))
    return found


def changes_with_length(rope_type: str) -> bool:
    """Whether transformers rewrites a rotary embedding of ``rope_type`` from the length it sees (``dynamic_rope_update``):
    a type naming ``policy.LENGTH_DEPENDENT_ROPE_MARK`` ("dynamic", as the library tests it) or one of
    ``policy.LENGTH_DEPENDENT_ROPE_TYPES`` ("longrope")."""
    return policy.LENGTH_DEPENDENT_ROPE_MARK in rope_type or rope_type in policy.LENGTH_DEPENDENT_ROPE_TYPES


def refuse_changing_buffers(model, *, worker_count: int | None = None) -> None:
    """Refuse (``ChangingBuffersRefused``, one line) a run on several workers of a model whose buffers training changes.

    For a pipeline to call, in every worker, once the model is loaded, beside ``refuse_random_layers`` (``worker_count``,
    else ``workers.worker_count()``): each worker would change its own copy by what it alone saw, so the run would
    depend on the number of cards. The line is ludus-sft's, word for word. On one worker nothing is refused: one card's
    run is what it always was.
    """
    count = workers.worker_count() if worker_count is None else worker_count
    if count <= 1:
        return
    found = changing_buffer_parts(model)
    if found:
        name, why = found[0]
        raise ChangingBuffersRefused(
            f"a run on {count} workers needs a model whose buffers training does not change: "
            f"{len(found)} of its parts change theirs, the first {name or 'the model'} ({why}); the workers do not "
            f"share buffers, so each would keep its own and the steps would differ with the number of cards: "
            f"train it on one card")


# ---------------------------------------------------------------------------------------
# Frozen inputs: fingerprints a run records at start and a resume recomputes
# ---------------------------------------------------------------------------------------


def fingerprint_value(value) -> str:
    """SHA-256 of a JSON value in canonical form (sorted keys, no spaces): one hash for a record or a list.

    Only JSON data is accepted (a value that is not raises TypeError), so two equal
    fingerprints always mean the same data, never two objects that print alike. The hash
    itself has one home, ``config.canonical_sha256``, which the configuration's own
    fingerprint (``config.config_fingerprint``) uses too.
    """
    return config.canonical_sha256(value)


def fingerprint_files(directory: str | Path) -> dict[str, dict]:
    """Every file under a directory with its size and SHA-256 (the stamp's manifest, without fsync)."""
    return checkpoint_manifest(Path(directory), fsync=False)


def local_model_fingerprint(model) -> dict[str, dict] | None:
    """A local model directory's bytes as a run freezes them: every file with its size and SHA-256; None for a Hub model.

    The one hashing policy, ``fingerprint_files``, over the whole directory, so the full weights (one
    file or every indexed shard), the tokenizer and the configuration are all in it; files named as a
    stamp (``is_stamp_file``), which a checkpoint's manifest leaves out, are added by the same
    ``file_digest``, so a shard that happens to carry such a name is frozen too. A run records it
    at start and compares it again on resume and when workers take the run over, so a directory
    changed since is refused before the run is touched. A pinned Hub model or a random one is fixed by
    its config alone and has none (None), so a run of one records nothing new and resumes as before.
    """
    if not hub.is_local_model(model):
        return None
    directory = hub.local_model_directory(model)
    files = fingerprint_files(directory)
    # fingerprint_files is the stamp's manifest, which leaves out the stamp's own file names (is_stamp_file) so a checkpoint
    # can verify; in a starting model every file is an input (a shard could carry that name), so those are hashed too,
    # by the same helper, and checkpoint stamping is unchanged.
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and is_stamp_file(p)):
        files[path.relative_to(directory).as_posix()] = file_digest(path, fsync=False)
    return dict(sorted(files.items()))


def changed_inputs(recorded, current, at: str = "") -> list[str]:
    """Every key path at which two fingerprint records differ, so a refusal can name what moved.

    Mappings are compared key by key (a key on one side only counts as a change); anything
    else is compared whole. Paths are dotted (``init.files.chat_template.jinja.sha256``).
    """
    if isinstance(recorded, dict) and isinstance(current, dict):
        changed = []
        for key in sorted(set(recorded) | set(current), key=str):
            path = f"{at}.{key}" if at else str(key)
            if key not in recorded or key not in current:
                changed.append(path)
            else:
                changed += changed_inputs(recorded[key], current[key], path)
        return changed
    return [] if recorded == current else [at or "(whole record)"]


# ---------------------------------------------------------------------------------------
# Model origin: ludus_model.json
# ---------------------------------------------------------------------------------------


class ModelOriginError(Refusal, ValueError):
    """A ``ludus_model.json`` exists but cannot be read or is not of our format: a refusal, still a ValueError."""


def model_origin(pipeline: str, run: runs.Run, chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> dict:
    """The origin record of a model a stage of this library writes: pipeline, run, chat format, template hash, code commit.

    The commit is the one the run's provenance recorded when it started (the code that
    trained the model), not whatever is checked out when the file is written. The template
    hash is the current one of ``chat_format``. A record of the default format, ChatML, is
    written exactly as before formats had names, without a ``chat_format`` key (a record
    without it means ChatML); any other format is named.
    """
    if pipeline not in policy.MODEL_PIPELINES:
        raise ValueError(f"pipeline must be one of {policy.MODEL_PIPELINES}, got {pipeline!r}")
    template_sha256 = chat.template_hash(chat_format)  # an unknown format is refused before the run is read
    git = runs.read_json(run.path / "provenance.json").get("git") or {}
    record = {
        "format": policy.MODEL_ORIGIN_FORMAT,
        "pipeline": pipeline,
        "run_id": run.run_id,
        "chat_template_sha256": template_sha256,
        "repo_commit": git.get("commit"),
        "repo_dirty": git.get("dirty"),
    }
    if chat_format != policy.DEFAULT_CHAT_FORMAT:
        record[policy.MODEL_ORIGIN_CHAT_FORMAT_KEY] = chat_format
    return record


def write_model_origin(model_dir: Path, record: dict) -> Path:
    """Write ``ludus_model.json`` into a model directory (atomically); the first worker only (``runs.is_writer``)."""
    path = Path(model_dir) / policy.MODEL_ORIGIN_FILE
    if runs.is_writer():
        runs.write_json(path, record)
    return path


def read_model_origin(model_dir: str | Path) -> dict | None:
    """A model directory's origin record: None when it has none, the record when it is valid.

    Hostile input is refused, never guessed at: unreadable JSON, a non-mapping, another
    format, an unknown pipeline, a run id that is not a string or a template hash that is not
    64 hex characters each raise ModelOriginError.
    """
    path = Path(model_dir) / policy.MODEL_ORIGIN_FILE
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise ModelOriginError(f"{path} is unreadable ({type(err).__name__})") from None
    return _check_model_origin(record, str(path))


def _check_model_origin(record: object, where: str) -> dict:
    """Return an origin record unchanged when it is of our format; refuse it otherwise.

    The one shape check of ``ludus_model.json``, shared by its reader and by
    ``classify_model_origin``, so a record handed to the rule without passing the reader is
    refused exactly as the reader refuses it, never guessed at: a non-mapping, another
    format, an unknown pipeline, a run id that is not a string, a template hash that is not
    64 lower-case hex characters, or a chat format (when the record names one) that is not one
    of ``policy.CHAT_FORMATS`` each raise ModelOriginError naming ``where``.
    """
    if not isinstance(record, dict) or record.get("format") != policy.MODEL_ORIGIN_FORMAT:
        raise ModelOriginError(f"{where} is not a model origin record of format {policy.MODEL_ORIGIN_FORMAT}")
    if record.get("pipeline") not in policy.MODEL_PIPELINES:
        raise ModelOriginError(f"{where}: pipeline {record.get('pipeline')!r} is not one of {policy.MODEL_PIPELINES}")
    if not isinstance(record.get("run_id"), str):
        raise ModelOriginError(f"{where}: run_id must be a string")
    if not _is_sha256_hex(record.get("chat_template_sha256")):
        raise ModelOriginError(f"{where}: chat_template_sha256 must be {policy.SHA256_HEX_LENGTH} hex characters")
    named = record.get(policy.MODEL_ORIGIN_CHAT_FORMAT_KEY, policy.DEFAULT_CHAT_FORMAT)
    if not isinstance(named, str) or named not in policy.CHAT_FORMATS:
        raise ModelOriginError(f"{where}: {policy.MODEL_ORIGIN_CHAT_FORMAT_KEY} {named!r} is not one of {policy.CHAT_FORMATS}")
    return record


def _record_chat_format(record: dict) -> str:
    """The chat format a checked origin record names: its ``chat_format``, or ChatML when it names none."""
    return record.get(policy.MODEL_ORIGIN_CHAT_FORMAT_KEY, policy.DEFAULT_CHAT_FORMAT)


def model_chat_format(model: ModelConfig | str | os.PathLike | dict | None) -> str | None:
    """Which chat format a model uses: the one question every loader and prompter of a model asks.

    ``model`` is a model config (its ``chat_format``), a model directory (the format its
    ``ludus_model.json`` names: ChatML when the record names none, as every directory written
    before formats had names), or a directory's origin record as ``read_model_origin`` returned
    it. A directory without an origin record, or a record of None, is a model from outside this
    project: None, since it speaks no format of ours and is prompted through its own template.
    A hostile record raises ModelOriginError, as the reader
    does. Whatever loads one of this project's models installs the format this returns,
    and compares its template hash with ``chat.template_hash`` of this format
    (``classify_model_origin``'s ``installed_template_sha256``).
    """
    if isinstance(model, ModelConfig):
        return model.chat_format
    if isinstance(model, (str, os.PathLike)):
        record = read_model_origin(model)
    elif model is None or isinstance(model, dict):
        record = model if model is None else _check_model_origin(model, policy.MODEL_ORIGIN_FILE)
    else:
        raise TypeError(f"expected a model config, a model directory or an origin record, got {type(model).__name__}")
    return None if record is None else _record_chat_format(record)


def _is_sha256_hex(value: object) -> bool:
    """True for a SHA-256 digest as ``hexdigest()`` writes it: 64 lower-case hex characters."""
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{policy.SHA256_HEX_LENGTH}}}", value) is not None


@dataclass(frozen=True)
class ModelOriginVerdict:
    """What a model directory is by the origin rule, decided by ``classify_model_origin``.

    ``outcome`` is one of ``policy.MODEL_ORIGIN_OUTCOMES``; how a model of each outcome is
    prompted by default follows from it (``uses_project_encoder``, ``refused``). ``reason``
    says what the model is and why, in one line a person can read (``phases.one_line``, whatever
    the record's text fields hold), fit for a summary, a refusal or provenance (the caller
    prefixes the directory it names). It states identity only and
    never how the model is or will be prompted: that is
    the caller's fact, since a command can prompt a model another way than its outcome's
    default (an evaluation through this project's encoder, or with plain few-shot text).
    ``origin`` is the record it was decided from (None when the directory has none) and the
    two hashes are the ones compared, so a caller can store the verdict whole with
    ``dataclasses.asdict``.
    """

    outcome: str
    reason: str
    origin: dict | None
    own_template_sha256: str | None
    installed_template_sha256: str

    @property
    def refused(self) -> bool:
        """True when the directory contradicts itself: no command may prompt it."""
        return self.outcome == policy.MODEL_ORIGIN_CONTRADICTORY

    @property
    def uses_project_encoder(self) -> bool:
        """True when the model is prompted through this project's encoder (``chat.encode_prompt``).

        False for a foreign or an older model (prompted through the template its directory
        carries) and for a refused one (prompted through nothing).
        """
        return self.outcome == policy.MODEL_ORIGIN_CURRENT


def classify_model_origin(origin: dict | None, *, own_template_sha256: str | None,
                          installed_template_sha256: str) -> ModelOriginVerdict:
    """Decide how a model directory is prompted, from its origin record and two template hashes.

    The origin rule, with one home so that every command that
    prompts a model directory (``ludus-rl train`` and ``ludus-rl eval``) decides alike:

    * ``foreign``: no origin record. A model from outside this project, prompted through its
      own template, whatever that template is.
    * ``current``: the record's template hash equals the installed template's, and the
      directory's tokenizer carries that template. This project's model, prompted through
      this project's encoder.
    * ``older``: the record's hash differs from the installed one but equals the hash of the
      template the directory's tokenizer carries. An older model of this project, prompted
      through the template it was trained with; whoever reports it should say so.
    * ``contradictory``: the record's hash is not the template the directory's tokenizer
      carries. The directory contradicts itself, and the caller refuses.

    So with a record present, the directory is consistent exactly when the record names the
    template its tokenizer carries; then the installed hash decides between ``current`` and
    ``older``. That makes a record equal to the installed hash whose tokenizer carries
    another template (or none) ``contradictory`` too: the files changed after the model was
    written, and nothing proves which template the weights were trained with (a guard
    allows only on positive proof; ``ludus-rl train`` refused this case before the rule
    had a home).

    ``origin`` is what ``read_model_origin`` returned; a record that would not pass the
    reader raises ModelOriginError here as there. ``own_template_sha256`` is the SHA-256
    (hex) of the UTF-8 text of the chat template the directory's tokenizer carries, the way
    ``chat.template_hash`` hashes ours, or None when it carries no single template.
    ``installed_template_sha256`` is the current template hash, in the code that will prompt
    the model, of the chat format the record names:
    ``chat.template_hash(model_chat_format(origin))``, which for a record naming no format is
    ChatML's, ``chat.template_hash()``, as before formats had names. So a ``tulu`` record is
    ``current`` only against ``tulu``'s hash; handed ChatML's, it is not this code's template and
    reads as ``older`` (or ``contradictory``), never ``current``. It is passed in so the rule is
    decided from its inputs alone. A record naming a format names it in the reason (``in the
    tulu chat format``); a ChatML record's reason reads as it always did. A hash of the wrong
    shape is a caller's error (ValueError). This function decides and explains: it does not
    print, exit, raise on a contradiction or load anything; the caller acts on the verdict.
    The verdict's ``reason`` states what the model is, never how it is prompted: how a run
    actually prompted it is the caller's to say.
    """
    if not _is_sha256_hex(installed_template_sha256):
        raise ValueError(f"installed_template_sha256 must be {policy.SHA256_HEX_LENGTH} lower-case hex characters, "
                         f"got {installed_template_sha256!r}")
    if own_template_sha256 is not None and not _is_sha256_hex(own_template_sha256):
        raise ValueError(f"own_template_sha256 must be None or {policy.SHA256_HEX_LENGTH} lower-case hex characters, "
                         f"got {own_template_sha256!r}")
    if origin is not None:
        _check_model_origin(origin, policy.MODEL_ORIGIN_FILE)
    outcome, reason = _origin_outcome(origin, own_template_sha256, installed_template_sha256)
    # One line whatever the record's text fields hold (a run id with a line break, say),
    # by the refusal's own rule; uncut, since a caller that refuses with it cuts its line once.
    return ModelOriginVerdict(outcome, one_line(reason, cut=False), origin, own_template_sha256, installed_template_sha256)


def _origin_outcome(origin: dict | None, own: str | None, installed: str) -> tuple[str, str]:
    """The rule itself, on inputs ``classify_model_origin`` has checked: (outcome, reason).

    The reason says what the model is and why, and nothing of how it is prompted.
    """

    def named(digest: str | None) -> str:
        """A hash as a person reads it: its first characters, and whether it is this code's template."""
        if digest is None:
            return "no chat template"
        return f"chat template {digest[:policy.HASH_DISPLAY_LENGTH]}" + (" (this code's)" if digest == installed else "")

    if origin is None:
        return policy.MODEL_ORIGIN_FOREIGN, (f"no {policy.MODEL_ORIGIN_FILE}: a model from outside this project "
                                             f"(its tokenizer carries {named(own)})")
    recorded = origin["chat_template_sha256"]
    who = f"the {origin['pipeline']} pipeline (run {origin['run_id']})"
    if _record_chat_format(origin) != policy.DEFAULT_CHAT_FORMAT:  # a ChatML record reads as it always did
        who += f" in the {_record_chat_format(origin)} chat format"
    if recorded != own:
        return policy.MODEL_ORIGIN_CONTRADICTORY, (f"{policy.MODEL_ORIGIN_FILE} says {who} wrote this model with "
                                                   f"{named(recorded)}, but its tokenizer carries {named(own)}: the "
                                                   f"directory contradicts itself; refusing")
    if recorded == installed:
        return policy.MODEL_ORIGIN_CURRENT, f"written by {who} with {named(recorded)}: this project's model"
    return policy.MODEL_ORIGIN_OLDER, (f"written by {who} with {named(recorded)}, not this code's "
                                       f"{installed[:policy.HASH_DISPLAY_LENGTH]}: an older model of this project (another "
                                       f"version of its chat template)")


def generation_config(tokenizer, chat_format: str | None = None):
    """Greedy by default, ending at the chat format's end tokens, padding with the tokenizer's pad token.

    The end tokens are ``generate.end_token_ids`` (``chat.end_tokens``, the rule's one home): for
    ChatML ``<|im_end|>``, then ``<|endoftext|>``, exactly as before; for tulu ``<|endoftext|>``
    alone. ``chat_format`` names the format, or, when None, the one the tokenizer carries (what
    ``write_final`` records as the model's). One rule for every stage and the evaluator, so a model
    ends a completion where it will be judged to have ended.
    """
    from transformers import GenerationConfig

    from ludus_core import generate

    return GenerationConfig(
        eos_token_id=generate.end_token_ids(tokenizer, chat_format),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=None,
        do_sample=False,
    )


@dataclass
class StageCallbacks:
    """The callbacks a stage installs, kept together so the stage can read the stop state."""

    stop: StopRequest
    graceful: GracefulStop
    others: list = field(default_factory=list)
    flags: StepFlags | None = None  # the step's agreement; stage_callbacks always provides it

    def all(self) -> list:
        """Every callback, in the order the Trainer should run them."""
        return [self.graceful, *self.others, *([self.flags] if self.flags is not None else [])]


def stage_callbacks(run: runs.Run, *, free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
                    plan=None, keep: int | None = None) -> StageCallbacks:
    """The standard callback set of a training stage, sharing one StopRequest.

    With a ``disk.DiskPlan`` the disk guard stops at the plan's floor, retention keeps the plan's
    checkpoints, and ``DiskRoom`` makes room before a save; without one, every callback is as before. The disk guard
    handed to ``StepFlags`` as a condition is that same guard, the plan's floor included, so with several workers the
    floor is decided by the step's agreement like the stop and the timed checkpoint.

    ``keep`` is how many stamped checkpoints retention keeps: the hardware profile's ``checkpoints_kept``,
    which a stage passes when it gives no plan; a plan carries its own (``disk.plan_for_hardware`` reads the same key),
    and a ``keep`` that disagrees with the plan's is refused (``ValueError``), so the plan and the pruning cannot
    differ. Without either, ``policy.CHECKPOINTS_KEPT``, as before.
    """
    keep = retention_keep(plan, keep)
    keeper = KeepResumed()
    stop = StopRequest()
    graceful, timed = GracefulStop(run, stop), TimedCheckpoint()
    disk_guard = (DiskGuard(run.path, stop, free_bytes=free_bytes) if plan is None
                  else DiskGuard(run.path, stop, free_bytes=free_bytes, floor_gb=plan.floor_gb))
    return StageCallbacks(
        stop=stop,
        flags=StepFlags(stop, conditions=(graceful, disk_guard, timed)),
        graceful=graceful,
        others=[
            disk_guard,
            timed,
            keeper,  # learns at the start which checkpoint the run resumed from
            CheckpointStamp(),
            CheckpointRetention(keep=keep, keeper=keeper),  # after the stamp
            *([] if plan is None else [DiskRoom(run, plan, free_bytes=free_bytes, keeper=keeper)]),
            Throughput(run),
            MetricsLog(run),
        ],
    )


def install_disk_plan(callbacks: StageCallbacks, run: runs.Run, plan, *,
                      free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes) -> None:
    """Give a stage's existing callbacks a disk plan once the plan is known, before its Trainer is built (LoRA).

    A LoRA run knows its exact adapter size only after its policy is wrapped, but its callbacks (the stop handler
    above all) must exist before the weights load, so a stop asked while they load is caught. This puts the plan into
    the same objects ``stage_callbacks(..., plan=)`` would have built: the disk guard (the one the step's agreement
    holds as a condition) takes the plan's floor, retention keeps the plan's checkpoints, and a ``DiskRoom`` joins
    before ``Throughput``, so ``RoomBeforeSave`` finds it when the Trainer is built. A callback set that already holds
    a ``DiskRoom`` has its plan replaced in place. A full-parameter stage never calls it.
    """
    guard = next(cb for cb in callbacks.others if isinstance(cb, DiskGuard))
    guard.floor_gb = guards.check_threshold("disk floor (GB)", plan.floor_gb)
    retention = next(cb for cb in callbacks.others if isinstance(cb, CheckpointRetention))
    retention.keep = plan.keep
    room = next((cb for cb in callbacks.others if isinstance(cb, DiskRoom)), None)
    if room is not None:
        room.plan = plan
        return
    keeper = next((cb for cb in callbacks.others if isinstance(cb, KeepResumed)), None)
    at = next(i for i, cb in enumerate(callbacks.others) if isinstance(cb, Throughput))
    callbacks.others.insert(at, DiskRoom(run, plan, free_bytes=free_bytes, keeper=keeper))


def retention_keep(plan, keep: int | None) -> int:
    """How many stamped checkpoints the run keeps: the plan's when a stage gives one, else ``keep`` (the profile's
    ``checkpoints_kept``), else ``policy.CHECKPOINTS_KEPT``; a ``keep`` beside a plan must be the plan's."""
    if keep is not None and (isinstance(keep, bool) or keep not in policy.CHECKPOINTS_KEPT_CHOICES):
        raise ValueError(f"keep must be one of {policy.CHECKPOINTS_KEPT_CHOICES}, got {keep!r}")
    if plan is None:
        return policy.CHECKPOINTS_KEPT if keep is None else keep
    if keep is not None and keep != plan.keep:
        raise ValueError(f"keep {keep} differs from the disk plan's {plan.keep}: the plan and the pruning read the same "
                         f"profile key (checkpoints_kept)")
    return plan.keep
