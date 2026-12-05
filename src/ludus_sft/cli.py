"""``ludus-sft``: the SFT pipeline's command line. Every subcommand validates, then runs (the refusal contract).

    ludus-sft data   --model M --sft S [--set ...]          build or load the tokenised SFT cache
    ludus-sft probe  --model M --sft S --hardware H         measure memory, speed, update survival
    ludus-sft train  --model M --sft S --hardware H --name N   start an SFT run
    ludus-sft train  --init DIR [--chat-format F] --sft S --hardware H --name N   fine-tune a local model in full
    ludus-sft train  --resume runs/sft-... [--hardware H]   continue a stopped or failed run (on other cards)
    ludus-sft train  --model M --sft LORA_RECIPE --hardware H --name N [--adapter DIR]   train ordinary LoRA
    ludus-sft merge  --adapter DIR --output DIR [--weights-dtype float32|bfloat16]   merge an adapter into its base
    ludus-sft <any of them> ... --check                     validate only: say what would run, create nothing

``probe`` and ``merge`` are not part of this snapshot: their modules are left out of it, so each is refused as soon as
the command line selects it, however it is spelled, before any of its arguments is read
(``phases.ArgumentParser.refuse_with``). ``M`` is a model config file (this snapshot's are under ``configs/model/``); the library would also take
the name of a model config it ships as package data (``ludus_core.models``), but this snapshot ships none.
``S`` a recipe under ``configs/recipes/``; ``H`` a profile under ``configs/hardware/``.

``--init DIR`` (``data``, ``probe`` and a fresh ``train``) starts from a local full-model directory
instead of a model config: a post-trained checkpoint on disk, or another run's ``final/``. It and ``--model`` name the
starting model, so exactly one is given. ``--chat-format F`` (one of ``ludus_core.policy.CHAT_FORMATS``) names the format
the run trains in (required
unless the directory's ``ludus_model.json`` names one), and ``--allow-template-conversion`` is the opt-in for a
directory whose own chat template is not this library's template of that format (``ludus_sft/local_source.py``).
Both go with ``--init`` only, and ``--set model.*`` does not (the
directory is the model). A fresh run starts from a new optimizer and trains every weight, or, when the recipe has an
``sft.lora`` section, a LoRA or QLoRA adapter only (below); ``--resume`` continues a run
of this pipeline exactly, never a provider's optimizer state.

**LoRA**. A recipe with an ``sft.lora`` section trains ordinary LoRA on the full base
``--model``/``--init`` names (always a full base, never an adapter). ``--adapter DIR`` (``train`` and ``probe``, a fresh
start only) starts the adapter from a LoRA run's ``final/`` (it fills ``sft.lora.init_adapter``), with a new optimizer
and schedule; ``--resume`` continues a stopped LoRA run exactly, its adapter and optimizer state from its checkpoint.
``merge`` (not supported here, above) writes an adapter merged into its base as a new full-model directory; nothing merges
during training. ``data`` builds the same cache for a LoRA recipe and never needs PEFT.

``--set section.dotted.key=value`` (repeatable) overrides a config value for this invocation;
the merged result is what the run records. The sections are model, sft and hardware, the only
ones these commands read, so an override is never ignored. ``data`` takes the same ``--set`` for
every key that enters the data cache (``policy.DATA_CACHE_KEYS``: the model's repo, revision,
chat format and local path; the recipe's name, dataset, filters, decontamination, subset, holdout and max_len),
so the cache it builds is the one ``train`` with the same ``--set`` looks for, and refuses any other key in one line.

**Two phases**, through the shared library's
``ludus_core.phases.run_command``. ``validate`` reads the command line, the files it names and,
on a resume, the run directory, and builds the plan: every configuration object, resolved name,
path, range and seed, the temporary-directory check and a resume's frozen inputs (everything
that needs no data and no weights). It creates nothing and downloads nothing, and ANY exception
in it, whatever its type, is a refusal: one line on stderr, ``ludus-sft <command>: refused:
<why>``, exit code 2. ``execute`` takes the plan and does the work; in it only a refusal raised
on purpose (``ludus_core.phases.Refusal``: a guard, data that is not what the recipe says, a
frozen input that moved) is one line and exit code 2, after anything the libraries printed; the
refused step's scratch is removed and a run that exists is closed ``failed`` with the reason in
its ``metrics.jsonl``. Anything else is a crash: its traceback and exit code 1.
While validating, the shared runner captures the process's standard output and standard error at
the file descriptors, so nothing a library writes reaches the terminal before the line.
``LUDUS_TRACEBACK=1`` prints a refusal's traceback as well, and what validation's capture held.

**``--check``**, on every subcommand: the validation phase, then one line on stdout
saying what the command would do, exit code 0; or the refusal, exit code 2. It creates nothing
and starts no run. For ``probe`` and ``train`` it also asks the guards in their reading mode
(``ludus_core.guards.read_admission``): too little free disk, a busy or absent card is refused now,
as the run's admission would refuse it, with nothing in the process changed.

Exit codes: 0 when a run finished or stopped cleanly (a stop is a normal outcome: resume it
later) or a check passed; 2 when the command refused; 1 on a crash.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ludus_core import phases
from ludus_sft import disk_plan, lora_stage, model_check, policy, vocabulary
from ludus_sft.arguments import output_directory, require_run_directory, run_name, whole_number
from ludus_sft.refusals import UsageRefused

PROG = "ludus-sft"
COMMANDS = ("data", "probe", "train", "merge")
SECTIONS = ("model", "sft", "hardware")
# Flags that choose a run's config; a resume reads its config from the run, so they are refused. --hardware is
# not among them: a run may continue on other cards.
RESUME_IGNORED_FLAGS = ("set", "model", "sft", "name", "init", "chat_format", "allow_template_conversion", "adapter")


# ---------------------------------------------------------------------------------------
# The entry point: two phases
# ---------------------------------------------------------------------------------------


# The commands this snapshot does not ship the code of; each refuses at once (README.md, CHANGES.md).
SNAPSHOT_UNSUPPORTED = ("probe", "merge")
SNAPSHOT_SUPPORTS = "this snapshot supports `ludus-sft data`, `ludus-sft train` (fresh or --resume) and `ludus-rl eval`, on one card (README.md)"


def not_in_snapshot(command: str) -> str:
    """The refusal of a subcommand this snapshot does not ship."""
    return f"`{PROG} {command}` is not part of this snapshot: " + SNAPSHOT_SUPPORTS


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``ludus-sft`` console script: validate the command line into a plan, then execute it.

    ``phases.run_command`` holds the contract (the module docstring): any exception while
    validating is a one-line refusal with exit code 2; while executing, only a refusal raised
    on purpose is, and anything else propagates, so a crash keeps its traceback and exit code 1.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return phases.run_command(PROG, command_named(argv), lambda: validate(argv), execute)


def at_the_descriptors(work, *args):
    """``work(*args)`` with Python's own streams pointed at the process's descriptors, so the library's capture holds them.

    The library captures validation's output itself (``phases.run_command``): descriptors 1 and 2 point at a buffer while the plan is built, so nothing a
    dependency writes there, by any route, reaches the terminal; ``LUDUS_TRACEBACK=1`` shows it.

    This function guards the one thing the library's capture does not reach: a host that replaced
    ``sys.stdout`` or ``sys.stderr`` with its own object (a test runner, a program that embeds the
    command) gets whatever Python code writes there, because such an object does not write to
    descriptor 1 or 2. For the plan's building only, Python's streams are pointed back at the
    process's own (``sys.__stdout__``, ``sys.__stderr__``), whose descriptors the library captures,
    so the rule holds in-process as in the console. In the console command ``sys.stdout`` and
    ``sys.stderr`` already are those streams, so this changes nothing there: the contract's
    output does not depend on it. The command line is parsed outside it, so ``--help`` prints to whatever
    the host gave.
    """
    if sys.__stdout__ is None or sys.__stderr__ is None:  # no process streams to point at (a GUI host): nothing to route
        return work(*args)
    with contextlib.redirect_stdout(sys.__stdout__), contextlib.redirect_stderr(sys.__stderr__):
        return work(*args)


def command_named(argv: Sequence[str]) -> str | None:
    """The subcommand a command line names, for the refusal line: its first word when that is a subcommand, else None.

    Known before parsing, so that a usage error inside a subcommand is refused under its name
    (``ludus-sft probe: refused: ...``); the top-level parser takes no option of its own, so a
    subcommand can only be the first word.
    """
    return argv[0] if argv and argv[0] in COMMANDS else None


def validate(argv: Sequence[str]):
    """Phase 1: parse the command line, then build the subcommand's plan (``at_the_descriptors``).

    Reads, never creates; any exception refuses. The shared runner captures everything written to
    the process's standard output and standard error while this runs (``phases.run_command``), Python's warnings and any library's own output included. Parsing prints only
    ``--help`` (its errors are raised as refusals), so it runs outside ``at_the_descriptors``.
    """
    args = parse_arguments(argv)
    return at_the_descriptors(args.planner, args)


def execute(plan) -> int:
    """Phase 2: with ``--check``, the one line saying what would run; otherwise the plan's work and its exit code.

    The ``--check`` line is made one line by the library's rule for a refusal's line,
    ``phases.one_line``, not a copy of it: a path or a value
    with a line break or a control character in it still gives one printable line (line breaks
    joined with ``"; "``, other characters that are not printable escaped, cut at the refusal's
    length limit).
    """
    if plan.check:
        print(phases.one_line(f"{PROG} {plan.command}: check passed: would {plan.describe()}"))
        return 0
    return plan.run()


# ---------------------------------------------------------------------------------------
# The plans: what validation built, and the work each one does
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataPlan:
    """``ludus-sft data``: a model and a recipe, validated; the work builds or loads the cache and prints its manifest."""

    command: ClassVar[str] = "data"
    check: bool
    model: object
    sft: object
    num_proc: int
    cache_root: Path
    metadata: object = None  # what validation read of the model (ludus_sft.model_check.ModelMetadata)
    template: object = None  # with --init: what was decided of its chat format and template (local_source.TemplatePlan)

    def describe(self) -> str:
        """What the command would do, for ``--check``."""
        return (f"build or load the tokenised cache of recipe {self.sft.name} for {model_label(self.model)} under "
                f"{self.cache_root}, with up to {self.num_proc} worker processes{metadata_note(self.metadata)}"
                f"{template_note(self.template)}")

    def run(self) -> int:
        """Build or load the cache; print its manifest as JSON."""
        from ludus_sft import data as sft_data

        report = sft_data.report(self.model, self.sft, cache_root=self.cache_root, num_proc=self.num_proc)
        json.dump(report, sys.stdout, indent=2)
        print()
        return 0


@dataclass(frozen=True)
class ProbePlan:
    """``ludus-sft probe``: the run's sections and the probe's settings, validated; the work is the probe.

    This snapshot leaves the probe module out, so validation refuses the command and this plan is never built.
    """

    command: ClassVar[str] = "probe"
    check: bool
    sections: object
    name: str
    settings: object
    runs_root: Path
    results_root: Path
    cache_root: Path
    admission: object = None  # with --check: what admission would say now (ludus_core.guards.AdmissionReading)
    metadata: object = None  # what validation read of the model (ludus_sft.model_check.ModelMetadata)
    template: object = None  # with --init: what was decided of its chat format and template (local_source.TemplatePlan)

    def describe(self) -> str:
        """What the command would do, for ``--check``."""
        from ludus_core import config as core_config
        from ludus_core import policy as core_policy

        sections = self.sections
        quantization = sections.sft.lora.quantization if sections.sft.lora is not None else None
        dtypes = core_config.probe_weights_dtypes(quantization, core_policy.WEIGHT_DTYPES)  # QLoRA: its one load dtype
        return (f"probe {model_label(sections.model)} with recipe {sections.sft.name} on profile "
                f"{profile_label(sections.hardware)}{one_card_note(sections.hardware)}: {self.settings.steps} optimizer "
                f"steps per weight dtype "
                f"({', '.join(dtypes)}) at micro-batch {sections.hardware.sft_micro_batch}, in a run "
                f"probe-<UTC time>-{self.name} under {self.runs_root}, its report to {self.results_root}"
                f"{metadata_note(self.metadata)}{template_note(self.template)}{admission_note(self.admission)}")

    def run(self) -> int:
        """Admit and run the probe; print its report as JSON."""
        from ludus_sft import probe

        report = probe.run_probe(self.sections, self.name, self.settings, runs_root=self.runs_root,
                                 results_root=self.results_root, cache_root=self.cache_root)
        json.dump(report, sys.stdout, indent=2)
        print()
        return 0


@dataclass(frozen=True)
class TrainPlan:
    """``ludus-sft train`` on a fresh start: the run's sections and where it goes, validated; the work is the run."""

    command: ClassVar[str] = "train"
    check: bool
    sections: object
    name: str
    runs_root: Path
    results_root: Path
    cache_root: Path
    admission: object = None  # with --check: what admission would say now (ludus_core.guards.AdmissionReading)
    metadata: object = None  # what validation read of the model (ludus_sft.model_check.ModelMetadata)
    template: object = None  # with --init: what was decided of its chat format and template (local_source.TemplatePlan)

    def describe(self) -> str:
        """What the command would do, for ``--check``.

        A run from a local directory (``--init``) says so twice over: the model's label names the directory, and the line
        says the run is a fresh full-parameter fine-tune (every weight trained, a new optimizer from step 0) and what was
        decided of its chat template. A Hub model's line reads as it always did.
        """
        sections = self.sections
        train = sections.sft.train
        length = f"{train.max_steps} optimizer steps" if train.max_steps > 0 else f"{train.epochs} epochs"
        return (f"start the SFT run sft-<UTC time>-{self.name} under {self.runs_root}: {model_label(sections.model)}, "
                f"recipe {sections.sft.name}, profile {profile_label(sections.hardware)}, {length} at an effective batch "
                f"of {train.effective_batch}{split_note(sections)}; its evidence to {self.results_root}, its data cache "
                f"under {self.cache_root}{training_note(sections)}"
                f"{metadata_note(self.metadata)}{template_note(self.template)}{admission_note(self.admission)}")

    def run(self) -> int:
        """Admit and train; print how the run ended."""
        from ludus_sft import train as sft_train

        outcome = sft_train.run_sft(self.sections, self.name, runs_root=self.runs_root, results_root=self.results_root,
                                    cache_root=self.cache_root)
        return finished(outcome)


@dataclass(frozen=True)
class ResumePlan:
    """``ludus-sft train --resume``: what the run directory proved (``train.check_resume``); the work continues the run."""

    command: ClassVar[str] = "train"
    check: bool
    resume: object
    results_root: Path
    cache_root: Path
    admission: object = None  # with --check: what admission would say now (ludus_core.guards.AdmissionReading)
    hardware: object = None  # --hardware: the profile this segment runs on; None: the run's own

    def describe(self) -> str:
        """What the command would do, for ``--check``."""
        resume = self.resume
        on = "" if self.hardware is None else f", on profile {profile_label(self.hardware)}"
        return (f"resume the {resume.status} run {resume.run_dir} from its newest stamped checkpoint, with its own "
                f"configuration and inputs (checked again, with its data, under the run's lock){on}; its evidence to "
                f"{self.results_root}{admission_note(self.admission)}")

    def run(self) -> int:
        """Admit, take the run's lock, verify again with the data, and continue; print how the run ended."""
        from ludus_sft import train as sft_train

        outcome = sft_train.resume_sft(self.resume.run_dir, results_root=self.results_root, cache_root=self.cache_root,
                                       hardware=self.hardware)
        return finished(outcome)


@dataclass(frozen=True)
class MergeCommandPlan:
    """The ``merge`` subcommand: what the shared library's merge module proved; the work is the merge.

    This snapshot leaves that module out, so validation refuses the command and this plan is never built.
    """

    command: ClassVar[str] = "merge"
    check: bool
    plan: object

    def describe(self) -> str:
        """What the command would do, for ``--check``."""
        return self.plan.describe()

    def run(self) -> int:
        """Merge; print the merge record as JSON."""
        from ludus_core import merge

        json.dump({"output": str(self.plan.output), **merge.run_merge(self.plan)}, sys.stdout, indent=2)
        print()
        return 0


def finished(outcome) -> int:
    """The command's exit code for how a run ended: one card prints its outcome line here and exits 0; several cards'
    first worker printed it (its standard output is the command's) and the workers' end is the exit code."""
    from ludus_core import workers

    if isinstance(outcome, workers.WorkersEnded):
        return outcome.exit_code
    print_outcome(outcome)
    return 0


def model_label(model) -> str:
    """A model config as the ``--check`` line names it: its name, the repository and revision it comes from, its chat format.

    The format is named when it is not ChatML (``in the tulu chat format``), as the library names
    it in an origin verdict, so every ChatML line reads as it always did.
    """
    from ludus_core import hub
    from ludus_core import policy as core_policy

    fmt = "" if model.chat_format == core_policy.DEFAULT_CHAT_FORMAT else f", in the {model.chat_format} chat format"
    if hub.is_local_model(model):  # a local full-model directory (--init): named by its path
        return f"model {model.name} (full weights from the local directory {model.path}{fmt})"
    kind = "random weights on the tokenizer of" if model.random_init is not None else "from"
    return f"model {model.name} ({kind} {model.repo} at {model.revision[:12]}{fmt})"


def fresh_full_note(model) -> str:
    """The ``--check`` line's word that a run from a local directory is a fresh full-parameter fine-tune; nothing for a Hub model."""
    from ludus_core import hub

    if not hub.is_local_model(model):
        return ""
    return ("; a fresh full-parameter fine-tune of that directory's model: every weight trains, from a new optimizer and "
            "schedule at step 0 (no optimizer state is read from the directory)")


def training_note(sections) -> str:
    """The ``--check`` line's word on what trains: a LoRA recipe's adapter, or a local directory's fresh full fine-tune."""
    lora = sections.sft.lora
    if lora is None:
        return fresh_full_note(sections.model)
    hp = lora.hyperparameters()
    start = (f"continuing the adapter at {lora.init_adapter} with a new optimizer and schedule from step 0"
             if lora.init_adapter else "from a fresh adapter")
    if lora.quantization is not None:  # QLoRA: the same adapter over the base quantized as it loads, on one card
        return (f"; QLoRA (r {hp['r']}, alpha {hp['alpha']}, dropout {hp['dropout']}, targets {hp['target_modules']}) "
                f"over that full base quantized to {lora.quantization.describe()} as it loads onto the one admitted "
                f"card, {start}: only the adapter trains and final/ holds the adapter bound to the original base with "
                f"its 4-bit settings (never merged)")
    return (f"; LoRA (r {hp['r']}, alpha {hp['alpha']}, dropout {hp['dropout']}, targets {hp['target_modules']}) on "
            f"that full base, {start}: only the adapter trains and final/ holds the base-bound adapter, not merged")


def template_note(plan) -> str:
    """The ``--check`` line's word on an ``--init`` directory's chat format and template; nothing without one."""
    return f"; its chat format: {plan.describe()}" if plan is not None else ""


def metadata_note(metadata) -> str:
    """The ``--check`` line's word on the model's files: what the run downloads when the local cache lacks them, else nothing."""
    return metadata.note() if metadata is not None else ""


def admission_note(reading) -> str:
    """The ``--check`` line's word on admission: what the guards read now, or nothing without a reading."""
    return f"; {reading.describe()} (the run asks again when it starts)" if reading is not None else ""


def profile_label(hardware) -> str:
    """A hardware profile as the ``--check`` line names it: its name and device, and its cards when it names several.

    One card (or the cpu) reads as the name and the device: ``sft_gpu32 (cuda)``. Several add how many and which: the UUIDs of a pinned list, or the kind a rented
    machine's cards are chosen by (``cards_label``).
    """
    from ludus_core import config as core_config

    if core_config.worker_count(hardware) == 1:
        return f"{hardware.name} ({hardware.device})"
    return f"{hardware.name} ({hardware.device}, {cards_label(hardware)})"


def cards_label(hardware) -> str:
    """A several-card profile's cards in words: ``2 cards: GPU-..., GPU-...``, or ``8 cards of the kind 'H100' ...``."""
    from ludus_core import config as core_config

    kind = core_config.card_kind(hardware)
    if kind is not None:
        return f"{kind.count} cards of the kind {kind.name!r} with at least {kind.min_memory_mib} MiB each"
    cards = core_config.pinned_cards(hardware)
    return f"{len(cards)} cards: {', '.join(card.uuid for card in cards)}"


def one_card_note(hardware) -> str:
    """The probe's ``--check`` word on a several-card profile: it measures one card of them; nothing for one card."""
    from ludus_core import config as core_config

    count = core_config.worker_count(hardware)
    return "" if count == 1 else f", on one card of its {count} (a probe measures one card of the kind)"


def split_note(sections) -> str:
    """The ``--check`` line's word on how a step is shared between several cards; nothing for one card.

    ``, each step's 128 examples split over 8 cards, 16 each in micro-batches of 2``: the step is the
    recipe's whatever the cards, shared by ``step_split``'s rule.
    """
    from ludus_core import config as core_config

    workers = core_config.worker_count(sections.hardware)
    if workers == 1:
        return ""
    batch = sections.sft.train.effective_batch
    return (f", each step's {batch} examples split over {workers} cards, {batch // workers} each in micro-batches of "
            f"{sections.hardware.sft_micro_batch}")


def print_outcome(outcome) -> None:
    """One JSON line on stdout: which run, how it ended, where its evidence went."""
    print(json.dumps({"run": str(outcome.run.path), "status": outcome.status, "global_step": outcome.global_step,
                      "max_steps": outcome.max_steps, "stop_reason": outcome.stop_reason,
                      "results": str(outcome.results) if outcome.results else None}))


# ---------------------------------------------------------------------------------------
# Validation: each subcommand's planner (phase 1: reads, never creates)
# ---------------------------------------------------------------------------------------


def plan_data(args) -> DataPlan:
    """Validate ``data``: load the model config and the recipe with their ``--set``, and refuse a temporary directory its build could not use.

    ``--set`` takes, as ``train`` takes them, the keys that enter the data cache (``data_overrides``), so the cache built here is the one ``train`` with the same ``--set`` looks for.
    """
    from ludus_core import config
    from ludus_sft import data as sft_data
    from ludus_sft.config import SFT_KIND

    overrides = data_overrides(args.set)
    model, template = starting_model(args, overrides)
    refuse_outputs_inside_source(model, cache_root=args.cache_root)
    sft = config.load(SFT_KIND, args.sft, overrides.get("sft"))
    metadata = model_check.check_model(model)
    vocabulary.check_built(sft, model, metadata, args.cache_root)
    sft_data.refuse_unless_workers_can_start(sft, model, cache_root=args.cache_root, num_proc=args.num_proc)
    return DataPlan(args.check, model, sft, args.num_proc, args.cache_root, metadata, template)


def plan_probe(args) -> ProbePlan:
    """Validate ``probe``: the three sections with their overrides, the temporary directory, the probe's settings."""
    from ludus_sft import data as sft_data
    from ludus_sft import probe
    from ludus_sft import train as sft_train

    overrides = parse_overrides(args.set)
    model, template = starting_model(args, overrides)
    refuse_outputs_inside_source(model, runs=args.runs, results=args.results, cache_root=args.cache_root)
    sections = lora_stage.with_adapter(sft_train.sections_for(model, args.sft, args.hardware, overrides), args.adapter)
    lora_stage.refuse_outputs_inside(sections, runs=args.runs, results=args.results, cache_root=args.cache_root)
    metadata = model_check.check_model(sections.model)
    vocabulary.check_built(sections.sft, sections.model, metadata, args.cache_root)
    sft_data.refuse_unless_workers_can_start(sections.sft, sections.model, cache_root=args.cache_root)
    if sections.sft.lora is not None:
        lora_stage.preflight(sections, metadata.tokenizer)
    steps = args.steps if args.steps is not None else policy.PROBE_DEFAULT_STEPS
    reading = checked_admission(args, probe.one_card(sections.hardware), sft_train.admission_path(args.runs))
    return ProbePlan(args.check, sections, args.name, probe.ProbeSettings(steps=steps), args.runs, args.results,
                     args.cache_root, reading, metadata, template)


def plan_train(args) -> TrainPlan | ResumePlan:
    """Validate ``train``: a fresh start's sections and temporary directory, or a resume's run directory (``check_resume``)."""
    from ludus_core import config

    from ludus_sft import data as sft_data
    from ludus_sft import train as sft_train

    if args.resume:
        # A resumed run continues with the config it started with: say so, do not ignore the flags.
        refuse_ignored_resume_flags(args, RESUME_IGNORED_FLAGS)
        require_run_directory(args.resume)
        hardware = config.load(sft_train.HARDWARE_KIND, args.hardware) if args.hardware else None
        resume = sft_train.check_resume(args.resume, cache_root=args.cache_root, hardware=hardware)
        refuse_outputs_inside_source(resume.sections.model, runs=Path(args.resume).parent, results=args.results,
                                     cache_root=args.cache_root)
        lora_stage.refuse_outputs_inside(resume.sections, runs=Path(args.resume).parent, results=args.results,
                                         cache_root=args.cache_root)
        # a resume checks the disk again (the run is the same, the disk may not be), credited
        # with what its stamped checkpoints already hold, read at the run directory's own file system.
        lora = resume.sections.sft.lora
        count = (model_check.local_parameter_count(resume.sections.model) if lora is None
                 else disk_plan.lora_count(resume.sections.model, lora))
        disk_plan.refuse_unless_room_to_resume(resume.sections.hardware, count, Path(args.resume), lora=lora)
        # refuse, for this segment's profile, a model whose config.json shows that several cards cannot train it.
        model_check.check_buffers_on_cards(resume.sections.model, config.worker_count(resume.sections.hardware))
        reading = checked_admission(args, resume.sections.hardware, Path(args.resume).parent)
        return ResumePlan(args.check, resume, args.results, args.cache_root, reading, hardware)
    missing = [flag for flag in ("sft", "hardware", "name") if getattr(args, flag) is None]
    if args.model is None and args.init is None:
        missing.insert(0, "model (or --init)")
    if missing:
        raise UsageRefused(f"--{', --'.join(missing)} required unless --resume is given")
    overrides = parse_overrides(args.set)
    model, template = starting_model(args, overrides)
    refuse_outputs_inside_source(model, runs=args.runs, results=args.results, cache_root=args.cache_root)
    sections = lora_stage.with_adapter(sft_train.sections_for(model, args.sft, args.hardware, overrides), args.adapter)
    lora_stage.refuse_outputs_inside(sections, runs=args.runs, results=args.results, cache_root=args.cache_root)
    metadata = model_check.check_model(sections.model)
    vocabulary.check_built(sections.sft, sections.model, metadata, args.cache_root)
    sft_data.refuse_unless_workers_can_start(sections.sft, sections.model, cache_root=args.cache_root)
    # the run is refused here, before anything exists, when the disk cannot hold its checkpoints. A LoRA
    # recipe's checkpoints hold its adapter and its optimizer state over the adapter alone (disk_plan.lora_count).
    if sections.sft.lora is None:
        disk_plan.refuse_unless_room(sections.hardware, metadata.parameters, sft_train.admission_path(args.runs))
    else:
        preflight = lora_stage.preflight(sections, metadata.tokenizer)
        disk_plan.refuse_unless_room(sections.hardware, preflight.count, sft_train.admission_path(args.runs),
                                     lora=sections.sft.lora)
    # refuse, before anything exists, a model whose config.json shows that several cards cannot train it.
    model_check.check_buffers_on_cards(sections.model, config.worker_count(sections.hardware))
    reading = checked_admission(args, sections.hardware, sft_train.admission_path(args.runs))
    return TrainPlan(args.check, sections, args.name, args.runs, args.results, args.cache_root, reading, metadata,
                     template)


def plan_merge_command(args) -> MergeCommandPlan:
    """Validate ``merge``: the shared library's check of the adapter, its base, the output and the disk (creates nothing)."""
    from ludus_core import merge

    return MergeCommandPlan(args.check, merge.plan_merge(args.adapter, args.output, args.weights_dtype))


def starting_model(args, overrides: dict[str, list[str]]):
    """The model section a fresh command starts from, and with ``--init`` what was decided of its template; reads, never creates.

    ``--model`` loads a model config with its ``--set model.*`` overrides, exactly as before (a pinned Hub model,
    post-trained or not, is named this way). ``--init`` builds the section from a local full-model directory
    (``local_source.init_model``). Conflicting inputs are refused here, before any file is read or any directory made:
    both or neither of ``--model`` and ``--init``; ``--chat-format`` or ``--allow-template-conversion`` without
    ``--init`` (a model config names its own format); ``--set model.*`` with ``--init`` (the directory is the model).
    """
    from ludus_core import config, hub

    from ludus_sft.config import model_config_file

    if args.model is not None and args.init is not None:
        raise UsageRefused("--model and --init both name the starting model; give one (--init takes a local full-model "
                           "directory, --model a model config)")
    if args.init is None:
        stray = [flag for flag, value in (("chat-format", args.chat_format),
                                          ("allow-template-conversion", args.allow_template_conversion)) if value]
        if stray:
            raise UsageRefused(f"--{', --'.join(stray)} go{'es' if len(stray) == 1 else ''} with --init: a model config "
                               f"names its own chat format (model.chat_format)")
        if args.model is None:
            raise UsageRefused("--model (or --init) required")
        model = config.load("model", model_config_file(args.model), overrides.get("model"))
        if not hub.is_local_model(model):
            return model, None  # a Hub model, as always
        from ludus_sft import local_source  # a model YAML naming a local directory: the same check as --init's

        return model, local_source.check_local_model(model)
    if overrides.get("model"):
        raise UsageRefused(f"--set model.{overrides['model'][0]}: --init names the model by its directory, so it takes "
                           f"no model overrides (its chat format is --chat-format)")
    from ludus_sft import local_source

    return local_source.init_model(args.init, args.chat_format, args.allow_template_conversion)


def refuse_outputs_inside_source(model, **roots) -> None:
    """No output or cache root inside a local starting model's directory (``local_source.refuse_outputs_inside_source``)."""
    from ludus_core import hub

    if hub.is_local_model(model):
        from ludus_sft import local_source

        local_source.refuse_outputs_inside_source(model, **roots)


def checked_admission(args, hardware, path: Path):
    """With ``--check``, admission in its reading mode (``ludus_core.guards.read_admission``: refuses as the run's would now);
    without it, None: the run's own admission asks when it starts.

    The last step of validation, so every refusal about the command line and its files comes
    first. ``path`` is where the run's admission would measure free disk; it exists.
    """
    if not args.check:
        return None
    from ludus_core import guards

    return guards.read_admission(hardware, path)


def data_overrides(items: Sequence[str]) -> dict[str, list[str]]:
    """``data``'s ``--set``: ``train``'s overrides, each refused in one line unless its key enters the data cache.

    Which keys do is ``policy.DATA_CACHE_KEYS`` (the cache key's material and the recipe's name,
    which names the cache's directory). A key that changes no cache (a training setting, a hardware
    key, the model's name) would be ignored by ``data``, so it is refused rather than dropped.
    """
    overrides = parse_overrides(items)
    for section, entries in overrides.items():
        for entry in entries:
            key = entry.partition("=")[0].partition(".")[0]
            if key not in policy.DATA_CACHE_KEYS.get(section, ()):
                item = f"{section}.{entry}"
                raise UsageRefused(f"--set {item!r}: {section}.{key} does not enter the data cache, so data does not "
                                   f"take it (train does); data takes {data_set_keys()}")
    return overrides


def data_set_keys() -> str:
    """The keys ``data --set`` takes, as its help and its refusal name them: ``model.repo``, ..., ``sft.max_len``."""
    return ", ".join(f"{section}.{key}" for section, keys in policy.DATA_CACHE_KEYS.items() for key in keys)


def parse_overrides(items: Sequence[str], sections: Sequence[str] = SECTIONS) -> dict[str, list[str]]:
    """Split ``section.key=value`` strings into per-section override lists, for the given sections only."""
    out: dict[str, list[str]] = {}
    for item in items:
        section, dot, rest = item.partition(".")
        if not dot or section not in sections:
            raise UsageRefused(f"--set {item!r}: expected <{'|'.join(sections)}>.<key>=<value>")
        out.setdefault(section, []).append(rest)
    return out


def refuse_ignored_resume_flags(args, flags: Sequence[str]) -> None:
    """Refuse (a usage refusal: one line, exit 2) when --resume comes with flags a resumed run would ignore."""
    ignored = [flag.replace("_", "-") for flag in flags if getattr(args, flag)]  # as typed: --chat-format
    if ignored:
        raise UsageRefused(f"--resume continues with the run's own config.yaml; --{', --'.join(ignored)} would be "
                           f"ignored, so remove {'them' if len(ignored) > 1 else 'it'}")


# ---------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Parse the command line; refuse an unknown argument under its subcommand's name, and a missing flag."""
    args, extra = build_parser().parse_known_args(argv)
    if args.command in SNAPSHOT_UNSUPPORTED:  # a second line behind the refusing parsers (build_parser)
        raise UsageRefused(not_in_snapshot(args.command))
    if extra:  # the subcommand's own unknown arguments: refused under its name, as its other usage errors
        raise UsageRefused(f"unrecognized arguments: {' '.join(extra)} (see {PROG} {args.command} --help)")
    missing = [flag for flag in args.required if getattr(args, flag, None) is None]
    if missing:
        raise UsageRefused(f"--{', --'.join(missing)} required")
    return args


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for every subcommand.

    ``phases.ArgumentParser`` raises a usage error as a refusal (one line, ``... (see ludus-sft
    <command> --help)``) instead of printing the usage and exiting by itself; its subcommand
    parsers are of the same class. ``--help`` still prints the help and exits 0.
    """
    from ludus_core import policy as core_policy
    from ludus_sft.data import DEFAULT_CACHE_ROOT

    parser = phases.ArgumentParser(prog=PROG, description="Supervised fine-tuning: a base model in, a chat model out.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, *, hardware: bool):
        p.add_argument("--model", help="a model config file (configs/model/*.yaml)")
        p.add_argument("--init", help="instead of --model: a local full-model directory to fine-tune (a "
                                      "post-trained checkpoint, or a run's final/)")
        p.add_argument("--chat-format", choices=core_policy.CHAT_FORMATS,
                       help="with --init: the chat format the run trains in (required unless the directory's "
                            "ludus_model.json names one)")
        p.add_argument("--allow-template-conversion", action="store_true",
                       help="with --init: install this library's template of --chat-format although the directory's own chat "
                            "template differs (the model then trains in a format it was not post-trained in)")
        p.add_argument("--sft", help="configs/recipes/*.yaml")
        if hardware:
            p.add_argument("--hardware", help="configs/hardware/*.yaml")
            p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
            # String defaults, so argparse checks them with the type too.
            p.add_argument("--runs", type=output_directory, default="runs", help="where run directories go")
            p.add_argument("--results", type=output_directory, default="results", help="where evidence is exported")
        p.add_argument("--cache-root", type=output_directory, default=str(DEFAULT_CACHE_ROOT),
                       help="where tokenised data caches go")
        p.add_argument("--check", action="store_true",
                       help="validate the command line and every file it names, print one line saying what would "
                            "run, and stop (exit 0, or the refusal and exit 2); creates nothing")

    p = sub.add_parser("data", help="build or load the tokenised SFT cache")
    common(p, hardware=False)
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="as train's, for a key that enters the data cache: " + data_set_keys())
    p.add_argument("--num-proc", type=whole_number(policy.MIN_TOKENIZE_PROCS, policy.MAX_TOKENIZE_PROCS),
                   default=policy.MAX_TOKENIZE_PROCS,
                   help=f"worker processes for the row filters and the tokeniser, {policy.MIN_TOKENIZE_PROCS} "
                        f"to {policy.MAX_TOKENIZE_PROCS} (a source under {policy.MIN_ROWS_FOR_WORKER_PROCS:,} rows uses none)")
    p.set_defaults(planner=plan_data, required=("sft",))  # --model or --init: starting_model

    p = sub.add_parser("probe", help="not part of this snapshot (refused)")
    common(p, hardware=True)
    p.add_argument("--name", type=run_name, default="probe", help="short name (part of the probe's run id)")
    p.add_argument("--steps", type=whole_number(policy.PROBE_MIN_STEPS), default=None,
                   help=f"optimizer steps per weight dtype, at least {policy.PROBE_MIN_STEPS} "
                        f"({policy.PROBE_DEFAULT_STEPS} by default)")
    p.add_argument("--adapter", help="with a LoRA recipe: start the adapter from a LoRA run's final/ (fills "
                                     "sft.lora.init_adapter)")
    p.set_defaults(planner=plan_probe, required=("sft", "hardware"))  # --model or --init: starting_model

    p = sub.add_parser("train", help="start or resume an SFT run")
    common(p, hardware=True)
    p.add_argument("--name", type=run_name, help="short run name (part of the run id)")
    p.add_argument("--resume", type=Path, help="a run directory to continue")
    p.add_argument("--adapter", help="with a LoRA recipe, on a fresh start: start the adapter from a LoRA run's final/ "
                                     "with a new optimizer and schedule (fills sft.lora.init_adapter)")
    p.set_defaults(planner=plan_train, required=())

    p = sub.add_parser("merge", help="not part of this snapshot (refused)")
    p.add_argument("--adapter", help="a LoRA run's final/ (a base-bound adapter)")
    p.add_argument("--output", help="the new directory the merged full model is written to (must not exist)")
    p.add_argument("--weights-dtype", choices=core_policy.WEIGHT_DTYPES, default="float32",
                   help="the dtype the base is loaded and merged in, and the merged weights are saved in")
    p.add_argument("--check", action="store_true",
                   help="validate the adapter, its base, the output and the disk, print one line, and stop; creates "
                        "nothing")
    p.set_defaults(planner=plan_merge_command, required=("adapter", "output"))
    for name in SNAPSHOT_UNSUPPORTED:  # the subcommands this snapshot does not ship refuse once argparse selects them
        sub.choices[name].refuse_with = not_in_snapshot(name)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
