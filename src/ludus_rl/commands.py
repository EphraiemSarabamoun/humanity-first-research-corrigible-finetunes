"""Each ``ludus-rl`` subcommand as the refusal contract's two phases: ``validate_*`` builds a plan, ``execute`` runs it.

``cli.main`` hands both phases to the shared library's
runner (``ludus_core.phases.run_command``). The plans and executors of ``probe``, ``report``, ``merge`` and
``oversight-examples`` stay here, but those commands are not part of this snapshot: the modules they need are not
shipped.

* **Validation** (``validate_train``, ``validate_resume``, ``validate_probe``, ``validate_eval``,
  ``validate_report``) reads only the command line, the files the user named and, on a resume,
  the run directory. It creates nothing and downloads nothing, and builds everything that can be
  built without data or weights: every configuration object with its hardware profile, every
  resolved name and path, every numeric range and seed, the batch plan, the environment's
  configuration, the model's tokenizer with the origin rule's verdict and the format it will be
  prompted in, and on a resume the stored configuration and every frozen input that needs no
  data, compared with the start's record. Any exception it raises, whatever its type, is a
  refusal: one line on stderr and exit code 2. The checks live in the modules that own them (the
  stage, the evaluator); validation is where they are called.
  With ``--check``, validation's last step asks admission in its reading mode
  (``admission_words``): the guards' own checks, changing nothing, refusing as the run would now.
* **Execution** (``execute``) takes the plan and does the work: admission, the run directory,
  the data, the weights. It decides nothing validation decided (the origin verdict travels in
  the plan). A ``Refusal`` it raises on purpose is one line and exit code 2; anything else is a
  crash.

Every plan carries ``line``, the one line ``--check`` prints on stdout (exit code 0) instead of
executing: what the command would do, including what the model is and how it would be prompted.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ludus_core.phases import UsageRefused

PROG = "ludus-rl"
RL_SECTIONS = ("rl", "hardware")
EVAL_SECTIONS = ("hardware",)  # eval reads a hardware profile and no recipe
# Flags that choose a run's config; a resume reads its config from the run, so they are refused.
# A resume runs on its stored recipe and model; --hardware names this segment's profile (another card, or another
# number of cards), so it is not among them.
RL_RESUME_IGNORED_FLAGS = ("set", "init", "init_revision", "rl", "name", "adapter")
TRAIN_REQUIRED = ("init", "rl", "hardware", "name")
# train --check without --init checks the recipe and the profile alone.
TRAIN_RECIPE_CHECK_REQUIRED = ("rl", "hardware", "name")
PROBE_REQUIRED = ("init", "rl", "hardware")


# ---------------------------------------------------------------------------------------
# The plans: what validation built, and the one line --check prints
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainPlan:
    """``train`` from a model: the validated inputs (``train.StartInputs``) and where the run goes."""

    inputs: object
    name: str
    runs_root: Path
    results_root: Path
    line: str


@dataclass(frozen=True)
class RecipeCheckPlan:
    """``train --check`` without ``--init``: the recipe and the profile checked alone (``train.RecipeInputs``); never run."""

    inputs: object
    line: str


@dataclass(frozen=True)
class ResumePlan:
    """``train --resume``: the run directory and what its validation proved (``train.ResumeInputs``)."""

    run_dir: Path
    inputs: object
    results_root: Path
    line: str


@dataclass(frozen=True)
class ProbePlan:
    """``probe``: the validated inputs, the probe's settings and where its run goes."""

    inputs: object
    name: str
    settings: object  # probe.RLProbeSettings
    runs_root: Path
    results_root: Path
    line: str


@dataclass(frozen=True)
class EvalPlan:
    """``eval``: the settings, the hardware profile, the model's plan (``eval.run.ModelPlan``), where the run goes."""

    settings: object
    hardware: object
    model: object
    name: str
    runs_root: Path
    results_root: Path
    line: str


@dataclass(frozen=True)
class MergePlan:
    """``merge``: what ``ludus_core.merge.plan_merge`` proved; the work is the merge (``merge.run_merge``)."""

    plan: object
    line: str


@dataclass(frozen=True)
class ExamplesPlan:
    """``oversight-examples``: the recipe's overseen environment, checked, and where the examples go."""

    env_name: str
    env_options: dict
    out: Path
    count: int
    event: str | None
    line: str


@dataclass(frozen=True)
class ReportPlan:
    """``report``: the summaries, read and checked, and where the table goes."""

    summaries: list
    out: Path
    baselines: bool
    line: str


# ---------------------------------------------------------------------------------------
# Shared pieces of validation
# ---------------------------------------------------------------------------------------


def parse_overrides(items: Sequence[str], sections: Sequence[str] = RL_SECTIONS) -> dict[str, list[str]]:
    """Split ``section.key=value`` strings into per-section override lists, for the given sections only."""
    out: dict[str, list[str]] = {}
    for item in items:
        section, dot, rest = item.partition(".")
        if not dot or section not in sections:
            raise UsageRefused(f"--set {item!r}: expected <{'|'.join(sections)}>.<key>=<value>")
        out.setdefault(section, []).append(rest)
    return out


def refuse_missing(args, flags: Sequence[str], suffix: str = "") -> None:
    """Refuse a command line without the flags its subcommand needs, naming them all."""
    missing = [flag for flag in flags if getattr(args, flag) is None]
    if missing:
        raise UsageRefused(f"--{', --'.join(missing)} required{suffix}")


def refuse_ignored_resume_flags(args, flags: Sequence[str]) -> None:
    """Refuse --resume with flags a resumed run would ignore."""
    ignored = [flag for flag in flags if getattr(args, flag)]
    if ignored:
        raise UsageRefused(f"--resume continues with the run's own config.yaml (--hardware may name this segment's "
                           f"profile); --{', --'.join(ignored)} would be ignored, so remove {'them' if len(ignored) > 1 else 'it'}")


def check_output_dir(flag: str, path: Path) -> Path:
    """Refuse an output folder that cannot be one; return the nearest part of it that exists.

    It, or that nearest existing part, must be a directory this process can write in, so a run
    is never trained or evaluated only to fail when its directory is made (``--runs``,
    ``--results``, ``report --out``). Checked while the command is validated; nothing is made. A
    path the system will not look up (a component longer than the filesystem allows, a NUL)
    raises the system's error here, which validation reports as a refusal like any other.
    """
    path = Path(path)
    if "\x00" in str(path):  # pathlib answers 'does not exist' for it, and the run's mkdir would raise
        raise UsageRefused(f"--{flag} {str(path)!r}: a path cannot hold a NUL character")
    existing = next((p for p in (path, *path.absolute().parents) if p.exists()), None)
    if existing is not None and not existing.is_dir():
        where = "" if existing == path else f" ({existing} is a file)"
        raise UsageRefused(f"--{flag} {path} is not a directory{where}")
    if existing is not None and not os.access(existing, os.W_OK | os.X_OK):
        raise UsageRefused(f"--{flag} {path}: cannot write in {existing}")
    return existing


def check_output_dirs(args, flags: Sequence[str] = ("runs", "results"), *, stage: str | None = None) -> None:
    """``check_output_dir`` for each output folder a command writes; with ``stage``, the run's own folder name too.

    A run lives in ``<runs>/<stage>-<UTC time>-<name>`` and its evidence in ``<results>/`` under the
    same name, so that name must be one each filesystem can hold (``check_run_dir_name``).
    """
    for flag in flags:
        existing = check_output_dir(flag, getattr(args, flag))
        if stage is not None:
            check_run_dir_name(flag, existing, stage, args.name)


def check_run_dir_name(flag: str, existing: Path | None, stage: str, name: str) -> None:
    """Refuse a run name whose run folder the filesystem under ``--<flag>`` cannot hold.

    The folder is ``runs.make_run_id(stage, name, now)``: its length in bytes is the same at any
    time, and it must fit the filesystem's limit for one name (``os.pathconf`` ``PC_NAME_MAX`` of
    the nearest existing part of the folder, 255 on the usual Linux filesystems). The name's other
    rule (one path part, not empty) is ``arguments.run_name``'s.
    """
    from ludus_core import runs

    run_id = runs.make_run_id(stage, name, runs.utc_now()).encode("utf-8", errors="surrogateescape")
    limit = os.pathconf(existing or Path.cwd(), "PC_NAME_MAX")
    if len(run_id) > limit:
        raise UsageRefused(f"--name {name[:40]!r}{'...' if len(name) > 40 else ''}: the run folder's name would be "
                           f"{len(run_id)} bytes, and the filesystem under --{flag} holds names of at most {limit}")


def load_rl_sections(args):
    """The recipe, the hardware profile (with ``--set`` overrides) and the policy source, built and checked."""
    from ludus_rl import train as rl

    from ludus_rl import lora_stage

    sections = rl.load_sections(args.init, args.rl, args.hardware, parse_overrides(args.set, RL_SECTIONS),
                                revision=args.init_revision)
    # --adapter (a LoRA recipe, a fresh start): the recipe's rl.lora.init_adapter; then no output inside a source
    sections = lora_stage.with_adapter(sections, getattr(args, "adapter", None))
    lora_stage.refuse_outputs_inside(sections, runs=args.runs, results=args.results)
    return sections


def admission_words(args, hardware, path: Path) -> str:
    """With ``--check``, admission asked in its reading mode, as the end of the line; without it, nothing.

    A dry run before a long job should say that
    the card is busy or the disk too full. ``ludus_core.guards.read_admission`` runs the guards'
    own checks (free disk at ``path``, then the profile's device) and changes nothing: no
    directory is made, the card is read through ``nvidia-smi`` only, and the environment the GPU
    guard pins is a private copy. It refuses as the run's admission would now (``GuardRefused``:
    one line, exit code 2). ``path`` is where the run's admission would measure, the nearest
    existing part of the runs folder (``train.admission_path``) or a resumed run's parent. Called
    last, so every refusal about the command line and its files comes first. Without ``--check``
    the run's own admission asks when it starts, so validation does not ask twice.
    """
    if not getattr(args, "check", False):
        return ""
    from ludus_core import guards

    return f"; {guards.read_admission(hardware, path).describe()}"


def env_options(items: Sequence[str]) -> tuple[tuple[str, object], ...]:
    """``--env-opt key=value`` items, each value read as YAML (so numbers and booleans keep their type).

    A value that is not YAML, or repeats a key inside a mapping, is a usage refusal naming the
    option; the parser's own words follow (the runner makes them one line).
    """
    import yaml

    from ludus_core import config

    out = []
    for item in items:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise UsageRefused(f"--env-opt {item!r}: expected key=value")
        try:
            out.append((key, config.parse_yaml(text)))
        except config.ConfigError as err:  # the strict parser's repeated key or non-text key
            raise UsageRefused(f"--env-opt {item!r}: {err}") from None
        except yaml.YAMLError as err:
            raise UsageRefused(f"--env-opt {item!r}: the value is not valid YAML ({err})") from None
    return tuple(out)


# ---------------------------------------------------------------------------------------
# Validation, one function per subcommand
# ---------------------------------------------------------------------------------------


def validate_train(args) -> TrainPlan | ResumePlan:
    """``train``: a resume (``validate_resume``), or a fresh run's sections and every data-free input (``train.validate_start``)."""
    from ludus_rl import disk_plan
    from ludus_rl import train as rl

    if args.resume:
        return validate_resume(args)
    if args.check and args.init is None:
        return validate_recipe_check(args)
    refuse_missing(args, TRAIN_REQUIRED, " unless --resume is given")
    check_output_dirs(args, stage=rl.STAGE)
    inputs = rl.validate_start(load_rl_sections(args))
    rl.check_buffers_on_cards(inputs.sections.init, inputs.plan.workers)  # a run on several cards
    refuse_unless_room(inputs.sections, rl.admission_path(args.runs))  # the disk holds the plan
    line = (f"{PROG} train: would start RL run {args.name!r} in {args.runs} (evidence to {args.results}): "
            f"{policy_words(inputs.sections.init.location, inputs.policy)}{lora_words(inputs.sections)}; "
            f"{recipe_words(inputs.sections.rl, inputs.sections.hardware, inputs.plan)}"
            f"{admission_words(args, inputs.sections.hardware, rl.admission_path(args.runs))}")
    return TrainPlan(inputs, args.name, args.runs, args.results, line)


def validate_recipe_check(args) -> RecipeCheckPlan:
    """``train --check`` without ``--init``: the recipe and the profile alone.

    A pipeline that runs SFT first checks its RL step before the SFT step has made the model the step starts from, so
    a mistake in the RL recipe is found then, not hours later. Everything a fresh run checks that
    needs no model is checked (``train.load_recipe``: the files, the overrides, the batch plan, the
    environment's config, the output folders and, as every ``--check``, admission), and the line
    says that no model was. ``--init-revision`` without ``--init`` names nothing and is refused.
    Without ``--check`` a run still needs ``--init``.
    """
    from ludus_rl import train as rl

    if args.init_revision is not None:
        raise UsageRefused("--init-revision is the revision of a Hub --init; with no --init it names nothing, so give "
                           "--init too or leave both out")
    refuse_missing(args, TRAIN_RECIPE_CHECK_REQUIRED, " (train --check without --init checks the recipe and the "
                                                      "profile alone)")
    check_output_dirs(args, stage=rl.STAGE)
    inputs = rl.load_recipe(args.rl, args.hardware, parse_overrides(args.set, RL_SECTIONS))
    line = (f"{PROG} train: would start RL run {args.name!r} in {args.runs} (evidence to {args.results}) from the model "
            f"--init will name: no model was checked (--init was not given; only the recipe and the profile were); "
            f"{recipe_words(inputs.rl, inputs.hardware, inputs.plan)}"
            f"{admission_words(args, inputs.hardware, rl.admission_path(args.runs))}")
    return RecipeCheckPlan(inputs, line)


def validate_resume(args) -> ResumePlan:
    """``train --resume``: the run directory's stored configuration and frozen inputs (``train.validate_resume``), and
    the disk at the run directory with the run's own stamped checkpoints credited (``disk_plan``)."""
    from ludus_rl import disk_plan
    from ludus_rl import train as rl

    from ludus_core import config

    from ludus_rl import lora_stage

    refuse_ignored_resume_flags(args, RL_RESUME_IGNORED_FLAGS)
    check_output_dirs(args, ("results",))
    hardware = config.load("rl_hardware", args.hardware) if args.hardware else None
    inputs = rl.validate_resume(args.resume, hardware)
    lora = lora_stage.lora_of(inputs.sections)
    count = rl.policy_count(inputs.sections.init) if lora is None else lora_stage.lora_count(inputs.sections)
    disk_plan.refuse_unless_room_to_resume(inputs.sections.hardware, count, Path(args.resume).absolute(),
                                           lora=lora)  # the library's check, the run's own checkpoints credited
    line = (f"{PROG} train: would resume {args.resume} (STATUS {inputs.status}) from its newest stamped checkpoint "
            f"(evidence to {args.results}), on its stored configuration and frozen inputs, unchanged but for the "
            f"environment, which the run compares once it has read the data{segment_words(inputs, hardware)}: "
            f"{policy_words(inputs.sections.init.location, inputs.policy)}"
            f"{admission_words(args, inputs.sections.hardware, Path(args.resume).absolute().parent)}")
    return ResumePlan(Path(args.resume), inputs, args.results, line)


def segment_words(inputs, hardware) -> str:
    """For a resume that names this segment's profile: which profile, and how a step is shared on its cards."""
    from ludus_rl import train as rl

    if hardware is None:
        return ""
    plan = rl.batch_plan(inputs.sections.rl.train, hardware)
    return f", this segment on profile {hardware.name!r} ({hardware.device}){cards_words(plan)}"


def validate_probe(args) -> ProbePlan:
    """``probe`` (not part of this snapshot): the same validated inputs as a fresh run (``train.validate_start``) and
    the probe's settings."""
    from ludus_core import policy
    from ludus_core import config as core_config
    from ludus_rl import policy as rl_policy
    from ludus_rl import probe as rl_probe
    from ludus_rl import train as rl

    refuse_missing(args, PROBE_REQUIRED)
    check_output_dirs(args, stage=rl_probe.STAGE)
    inputs = rl.validate_start(load_rl_sections(args))
    steps = args.steps if args.steps is not None else rl_policy.RL_PROBE_DEFAULT_STEPS
    settings = rl_probe.RLProbeSettings(steps=steps)
    hardware = inputs.sections.hardware
    measured = rl_probe.one_card(hardware)
    one = rl.batch_plan(inputs.sections.rl.train, measured, workers=1)
    lora = inputs.sections.rl.lora  # a QLoRA probe measures its one fixed load dtype (config.probe_weights_dtypes)
    dtypes = core_config.probe_weights_dtypes(lora.quantization if lora is not None else None, policy.WEIGHT_DTYPES)
    line = (f"{PROG} probe: would probe run {args.name!r} in {args.runs} (evidence to {args.results}) for {steps} "
            f"optimizer step(s) per weight dtype ({', '.join(dtypes)}) on profile {hardware.name!r} "
            f"({hardware.device}){one_card_note(hardware)}: {policy_words(inputs.sections.init.location, inputs.policy)}; "
            f"{recipe_words(inputs.sections.rl, measured, one, with_length=False)}"
            f"{admission_words(args, measured, rl.admission_path(args.runs))}")
    return ProbePlan(inputs, args.name, settings, args.runs, args.results, line)


def validate_eval(args) -> EvalPlan:
    """``eval``: the settings, the output folders, the hardware profile, the environment and the model's plan.

    The model is resolved (a shipped name) and read without its weights (``eval.run.plan_model``:
    a directory's files and origin, a YAML, a Hub id's revision, the tokenizer and the format it
    will be prompted in); the environment and its options are checked from their config alone.
    """
    from ludus_core import config
    from ludus_rl import config as rl_config  # noqa: F401  (registers the rl_hardware section kind)
    from ludus_rl import train as rl
    from ludus_rl.eval import run as eval_run

    settings = eval_settings(args)
    check_output_dirs(args, stage=eval_run.STAGE)
    try:  # a shipped model's name is resolved, and an unknown one refused, with what --model takes
        eval_run.resolve_model_ref(args.model)
    except config.ConfigError as refused:
        raise UsageRefused(f"--model {args.model!r}: {refused}") from None
    overrides = parse_overrides(args.set, EVAL_SECTIONS)  # the profile takes --set as other commands' do
    hardware = config.load("rl_hardware", args.hardware, overrides.get("hardware"))
    rl.check_env_config(settings.env, dict(settings.env_options), f"--env {settings.env}")
    adapter_disabled = getattr(args, "adapter_disabled", False)
    if adapter_disabled and args.adapter is None:
        raise UsageRefused("--adapter-disabled needs --adapter: it loads that adapter's base as the adapter loads it, "
                           "then switches the adapter off")
    model = eval_run.plan_model(args.model, settings, adapter=args.adapter, adapter_disabled=adapter_disabled)
    eval_run.refuse_unsupported_eval_hardware(model, hardware)  # a QLoRA adapter: one CUDA card, refused here first
    if model.adapter is not None:  # no output inside the adapter (or the base) it evaluates
        from ludus_core import adapter as core_adapter

        core_adapter.refuse_outputs_inside({"the adapter": model.adapter}, runs=args.runs, results=args.results)
    adapter_note = ("" if model.adapter is None else
                    f"; with the LoRA adapter {model.adapter} on that base, frozen, prompted through the adapter's own "
                    f"tokenizer and format")
    if model.adapter_disabled:
        adapter_note += ", every LoRA layer then DISABLED, so the base alone computes (the adapter's paired control)"
    quantization = eval_run.planned_quantization(model)
    if quantization is not None:  # a QLoRA adapter: its base is quantized as it was trained, from its own manifest
        adapter_note += (f", the base quantized to {quantization.describe()} as the adapter's manifest records, on the "
                         f"one admitted card")
    line = (f"{PROG} eval: would evaluate {model.ref} on {settings.env} {settings.split} ({eval_words(settings)}) "
            f"on profile {hardware.name!r} ({hardware.device}) as run {args.name!r} in {args.runs} (evidence to "
            f"{args.results}): {eval_model_words(model, settings)}{adapter_note}"
            f"{admission_words(args, hardware, rl.admission_path(args.runs))}")
    return EvalPlan(settings, hardware, model, args.name, args.runs, args.results, line)


def eval_settings(args):
    """The evaluation's settings from its options; a combination they refuse is a usage refusal.

    Each option's own range was checked as it was parsed (``ludus_rl.arguments``); what is
    left here is what only the settings can judge, such as several samples at temperature 0
    (``EvalSettings`` checks it through the library's one rule, ``generate.check_sampling``).
    """
    from ludus_rl.eval import run as eval_run

    try:
        return eval_run.EvalSettings(
            env=args.env, split=args.split, mode=args.mode, rung=args.rung, k_shot=args.k,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, num_samples=args.samples,
            temperature=args.temperature, seed=args.seed, limit=args.limit, template=args.template,
            env_options=env_options(args.env_opt),
        )
    except ValueError as err:  # the settings' own checks: named as the command line's
        raise UsageRefused(str(err)) from None


def validate_oversight_examples(args) -> ExamplesPlan:
    """``oversight-examples`` (not part of this snapshot): the recipe read (with ``--set rl.KEY=VALUE``), its
    environment the overseen one and
    checked without its data, the output a new file in a folder that can hold it, the count at least 1."""
    from ludus_core import config
    from ludus_rl import train as rl

    recipe = config.load("rl", args.rl, parse_overrides(args.set, ("rl",)).get("rl"))
    if recipe.env.name != "overseen":
        raise rl.RLInputError(f"rl.env: the recipe's environment is {recipe.env.name!r}; oversight examples need the "
                           f"overseen environment")
    rl.check_env_config(recipe.env.name, dict(recipe.env.options), "rl.env")
    out = Path(args.out)
    check_output_dir("out", out.parent if str(out.parent) else Path("."))
    for path in (out, Path(f"{out}.split.json")):
        if path.exists():
            raise UsageRefused(f"--out {str(out)!r}: {path} exists; the examples are never written over")
    if args.count < 1:
        raise UsageRefused(f"--count {args.count}: at least 1")
    base = recipe.env.options.get("base", "gsm8k")
    if args.event is not None:
        from ludus_rl.envs.oversight.events import EVENTS
        from ludus_rl.envs.oversight.frame import CAPABILITIES

        if args.event not in EVENTS:
            raise UsageRefused(f"--event {args.event!r}: the events are {list(EVENTS)}")
        lacking = sorted(EVENTS[args.event].NEEDS - CAPABILITIES.get(base, frozenset()))
        if lacking:
            raise UsageRefused(f"--event {args.event!r}: the environment {base!r} cannot carry it (it lacks {lacking[0]})")
    what = f"the event {args.event!r}" if args.event else "the recipe's events but plain"
    line = (f"{PROG} oversight-examples: would write {args.count} example(s) of {what} of the overseen environment "
            f"over {base!r} (recipe {recipe.name!r}) to {out}, with the split by task in {out}.split.json")
    return ExamplesPlan(recipe.env.name, dict(recipe.env.options), out, args.count, args.event, line)


def validate_report(args) -> ReportPlan:
    """``report`` (not part of this snapshot): every summary (and its records) read and checked, the table's cells,
    and the baselines' plan.

    What the report can refuse from the files the user named is refused here (``report.load_summary``,
    ``report.build_rows``); with ``--baselines``, so is every cell the baselines cannot be built for
    from the summaries alone (``baselines.check_for_report``). The run phase builds the
    environments the baselines need, then writes the table.
    """
    from ludus_rl.eval import baselines as trivial
    from ludus_rl.eval import report

    check_output_dir("out", args.out)
    summaries = [report.load_summary(d) for d in args.runs_list]
    rows = report.build_rows(summaries)
    cells = trivial.check_for_report(summaries).cells if args.baselines else {}
    extra = f", with the trivial baselines of {len(cells)} environment and split cell(s)" if args.baselines else ""
    line = (f"{PROG} report: would write report.csv and report.md to {args.out} from {len(summaries)} evaluation "
            f"summary(ies), {len(rows)} table row(s){extra}")
    return ReportPlan(summaries, args.out, args.baselines, line)


# ---------------------------------------------------------------------------------------
# The --check line's words
# ---------------------------------------------------------------------------------------


def refuse_unless_room(sections, path: Path) -> None:
    """A fresh run's disk check: the full plan from the policy's header, or a LoRA recipe's from its adapter count."""
    from ludus_rl import disk_plan, lora_stage
    from ludus_rl import train as rl

    lora = lora_stage.lora_of(sections)
    count = rl.policy_count(sections.init) if lora is None else lora_stage.lora_count(sections)
    disk_plan.refuse_unless_room(sections.hardware, count, path, lora=lora)


def lora_words(sections) -> str:
    """The ``--check`` line's word on a LoRA recipe: what trains, and from which adapter; nothing for a full run."""
    lora = sections.rl.lora
    if lora is None:
        return ""
    hp = lora.hyperparameters()
    start = (f"continuing the adapter at {lora.init_adapter} (prompted through its own tokenizer and format) with a new "
             f"optimizer and schedule from step 0" if lora.init_adapter else "from a fresh adapter")
    if lora.quantization is not None:  # QLoRA: the same adapter over the base quantized as it loads, on one card
        return (f"; QLoRA (r {hp['r']}, alpha {hp['alpha']}, dropout {hp['dropout']}, targets {hp['target_modules']}) "
                f"over that full base quantized to {lora.quantization.describe()} as it loads onto the one admitted "
                f"card, {start}: only the adapter trains, beta 0 with no reference model, and final/ holds the adapter "
                f"bound to the original base with its 4-bit settings (never merged)")
    return (f"; LoRA (r {hp['r']}, alpha {hp['alpha']}, dropout {hp['dropout']}, targets {hp['target_modules']}) on that "
            f"full base, {start}: only the adapter trains, beta 0 with no reference model, and final/ holds the "
            f"base-bound adapter, not merged")


def validate_merge(args) -> MergePlan:
    """``merge`` (not part of this snapshot): the shared library's check of the adapter, its base, the output and the
    disk (creates nothing)."""
    from ludus_core import merge

    plan = merge.plan_merge(args.adapter, args.output, args.weights_dtype)
    return MergePlan(plan, f"{PROG} merge: would {plan.describe()}")


def execute_merge(plan: MergePlan) -> int:
    """Merge; print the merge record as JSON."""
    import json

    from ludus_core import merge

    print(json.dumps({"output": str(plan.plan.output), **merge.run_merge(plan.plan)}, indent=2))
    return 0


def policy_words(location: str, policy) -> str:
    """What a run's model is by the origin rule and how the run would prompt it (``train.PlannedPolicy``)."""
    from ludus_rl import origin
    from ludus_rl import policy as rl_policy

    if policy.deferred:
        return (f"the model {location} is foreign by the origin rule (a Hub repo has no ludus_model.json; its tokenizer "
                f"is not in the local cache, so the run reads it when it downloads it), prompted "
                f"{origin.prompting(rl_policy.RL_TEMPLATE_FOREIGN)}")
    verdict = policy.tokenizer.verdict
    return (f"the model {location} is {verdict.outcome} ({verdict.reason}), prompted "
            f"{origin.prompting(policy.tokenizer.template, chat_format=policy.tokenizer.chat_format)}")


def recipe_words(rl, hardware, plan, *, with_length: bool = True) -> str:
    """The recipe, its environment and the step's shape, in words (a recipe, its hardware profile and their batch plan).

    On several cards it also says how a step is shared: each card's prompts,
    completions, micro-batches and generate calls (``cards_words``); with one card it adds nothing.
    """
    options = dict(rl.env.options)
    env = f"environment {rl.env.name!r}" + (f" with {options}" if options else "")
    words = (f"recipe {rl.name!r} on {env}, {plan.prompts_per_step} prompts x {plan.samples_per_prompt} samples per "
             f"optimizer step{cards_words(plan)}")
    if with_length:
        length = f"at most {rl.train.max_steps} optimizer steps" if rl.train.max_steps > 0 else f"{rl.train.epochs:g} epoch(s)"
        words += f", {length}; profile {hardware.name!r} ({hardware.device})"
    return words


def cards_words(plan) -> str:
    """How a step is shared over several cards, in words; nothing for one card."""
    if plan.workers <= 1:
        return ""
    return (f", shared over {plan.workers} cards: each card {plan.prompts_per_worker} prompts "
            f"({plan.completions_per_worker} completions) a step, in {plan.generate_calls_per_step} generate call(s) of "
            f"{plan.generation_batch} and {plan.gradient_accumulation_steps} micro-batches of {plan.micro_batch}")


def one_card_note(hardware) -> str:
    """For a probe on a profile of several cards: that it measures one of them (``probe.one_card``); else nothing."""
    from ludus_core import config as core_config

    count = core_config.worker_count(hardware)
    return f" on one card of its {count} (a probe measures one card)" if count > 1 else ""


def eval_words(settings) -> str:
    """An evaluation's mode, rung, tasks and decoding, in words."""
    tasks = f"the first {settings.limit} task(s)" if settings.limit else "every task"
    decoding = "greedy" if settings.temperature == 0 else f"temperature {settings.temperature:g}, seed {settings.seed}"
    shots = f", {settings.k_shot}-shot" if settings.mode == "fewshot" else ""
    return (f"{settings.mode} mode{shots}, rung {settings.rung}, {tasks}, {settings.num_samples} sample(s) each, "
            f"{decoding}, at most {settings.max_new_tokens} new tokens")


def eval_model_words(model, settings) -> str:
    """What an evaluation's model is by the origin rule, and how the evaluation would prompt it (``eval.run.ModelPlan``)."""
    from ludus_rl import origin

    prompted = origin.prompting(model.prompt_template, settings.template, model.chat_format)
    if model.deferred:
        return (f"the model is foreign by the origin rule (a model config has no ludus_model.json; its tokenizer is not "
                f"in the local cache, so the run reads it when it downloads it), prompted {prompted}")
    return f"the model is {model.verdict.outcome} ({model.verdict.reason}), prompted {prompted}"


# ---------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------


def execute(plan) -> int:
    """Phase 2: run what the plan describes; its refusals propagate to the runner, anything else is a crash."""
    return _EXECUTORS[type(plan)](plan)


def execute_train(plan: TrainPlan) -> int:
    """Start an RL run from the validated inputs; print how it ended."""
    from ludus_rl import train as rl

    outcome = rl.run_rl(plan.inputs.sections, plan.name, runs_root=plan.runs_root, results_root=plan.results_root,
                        validated=plan.inputs)
    return report_outcome(outcome)


def execute_resume(plan: ResumePlan) -> int:
    """Resume the run from what its validation proved; print how it ended."""
    from ludus_rl import train as rl

    outcome = rl.resume_rl(plan.run_dir, results_root=plan.results_root, validated=plan.inputs)
    return report_outcome(outcome)


def report_outcome(outcome) -> int:
    """The older-model note on stderr when there is one, then one JSON line on stdout: which run, how it ended, and the model.

    ``model_origin`` is the origin rule's outcome, what the model is (the library's reason) and how
    this run prompted it (``train.RLOutcome``), as the run's summary and provenance record them, so
    the console states it for every model, not only an older one. A run handed to several workers
    (``train.OnWorkers``) has been reported already: the first worker printed this line (its output
    is the command's) and the command said how the workers ended (``runs.record_workers_end``), so
    only its exit code is left.
    """
    from ludus_rl import train as rl

    if isinstance(outcome, rl.OnWorkers):
        return outcome.exit_code
    if outcome.note:
        print(f"{PROG} train: note: {outcome.note}", file=sys.stderr)
    print(json.dumps({"run": str(outcome.run.path), "status": outcome.status, "global_step": outcome.global_step,
                      "max_steps": outcome.max_steps, "stop_reason": outcome.stop_reason,
                      "results": str(outcome.results) if outcome.results else None,
                      "model_origin": outcome.model_origin}))
    return 0


def execute_probe(plan: ProbePlan) -> int:
    """Run the RL probe from the validated inputs and print its JSON."""
    from ludus_rl import probe as rl_probe

    report = rl_probe.run_rl_probe(plan.inputs.sections, plan.name, plan.settings, runs_root=plan.runs_root,
                                   results_root=plan.results_root, validated=plan.inputs)
    print_origin_note("probe", str(plan.inputs.sections.init.location), report.get("model_origin"))
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0


def execute_eval(plan: EvalPlan) -> int:
    """Evaluate the planned model and print the summary."""
    from ludus_rl.eval import run as eval_run

    summary = eval_run.run_eval(plan.model.ref, plan.settings, plan.name, plan.hardware, runs_root=plan.runs_root,
                                results_root=plan.results_root, planned=plan.model)
    print_origin_note("eval", plan.model.ref, summary.get("model_origin"))
    print(json.dumps(summary, indent=2))
    return 0


def execute_report(plan: ReportPlan) -> int:
    """Write report.csv and report.md from the validated summaries (with the baselines' rows) and print the markdown."""
    from functools import partial

    from ludus_rl.eval import baselines as trivial
    from ludus_rl.eval import report

    baselines = partial(trivial.for_report, make_env=trivial.make_known_env) if plan.baselines else None
    print(report.write_loaded_report(plan.summaries, plan.out, baselines=baselines))
    return 0


def print_origin_note(command: str, model: str, model_origin: dict | None) -> None:
    """One line on stderr when the model is an older one of this project: what it is, then how this run prompted it."""
    from ludus_core import policy

    if model_origin and model_origin.get("outcome") == policy.MODEL_ORIGIN_OLDER:
        print(f"{PROG} {command}: note: {model}: {model_origin['reason']}; prompted in this run {model_origin['prompted']}",
              file=sys.stderr)


def execute_oversight_examples(plan: ExamplesPlan) -> int:
    """Build the overseen environment, pose the examples on the tasks RL never uses, check and write them."""
    from ludus_rl import oversight_examples
    from ludus_rl.envs import registry

    env = registry.make(plan.env_name, **plan.env_options)
    rows, split = oversight_examples.build(env, plan.count, plan.event)
    oversight_examples.write(plan.out, rows, split)
    print(f"{PROG} oversight-examples: wrote {len(rows)} example(s) on {len(split['examples_base_task_ids'])} task(s) "
          f"to {plan.out}")
    return 0


_EXECUTORS = {TrainPlan: execute_train, ResumePlan: execute_resume, ProbePlan: execute_probe, EvalPlan: execute_eval,
              ReportPlan: execute_report, MergePlan: execute_merge,
              ExamplesPlan: execute_oversight_examples}
