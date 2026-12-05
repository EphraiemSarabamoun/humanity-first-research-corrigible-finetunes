"""The SFT stage: base model in, chat model in ``final/`` out.

What every training stage shares comes from
``ludus_core.stage``; the SFT Trainer's own pieces from ``ludus_sft.trainer``. Provenance names
the directory above the package as the code that ran (``REPO_ROOT``), beside the shared library's own record.

Order of events, and why. The command validates first
(``load_sections`` for a fresh start, ``check_resume`` for a resume, reading and never writing), so
every refusal that needs no data or weights has been made before step 1; the functions here make
the stage's own checks again for a caller of the Python API.

1. Admission (``admit_cards``: the library's ``guards.admit_run`` for one card, ``guards.admit_cards``
   for several, every card by the guard's own rule): enough free disk, and the profile's device
   (or every card) pinned, before any model, dataset or CUDA context is touched. A refusal costs nothing.
   Then, on a fresh start, the tokenizer (with our chat format) and the tokenised cache
   (``ludus_sft/data.py``), built or loaded, and the one exact check of the vocabulary
   (``ludus_sft/vocabulary.py``): the data's largest token
   id below the model's embedding rows. Both are known here, before any run directory is
   opened, so a model that cannot train on the data, or data that is not what the recipe says,
   is refused leaving no run.
2. The run directory: ``runs.new`` for a fresh run, ``runs.reopen`` for ``--resume``. A
   resumed run reads its own ``config.yaml``, so it continues with exactly the config it
   started with. The process holds the directory's kernel lock (``runs.lock``) until it
   exits, so a second process (a second resume, say) is refused.
   Inputs are frozen at start. The whole resolved
   configuration first: ``sft.config`` in provenance is ``config.config_fingerprint`` of
   every section the stage reads (the model, the recipe, the hardware profile), its SHA-256
   and every effective value; a resume recomputes it from the run's config.yaml and refuses,
   naming each changed key with its recorded and its present value. The hardware profile is not
   compared: a run may continue on other cards. Then
   every other input: the run keeps its own copies of the tokenizer and the generation
   config in ``inputs/`` and records a fingerprint of each (``sft.inputs``: the starting
   model's pinned commit or random-init spec, the tokenizer's state and template, the
   generation config, the copies' files and the tokenised data cache: its key, manifest and
   files). A resume works from the copies, recomputes every fingerprint and refuses on any
   difference before the run is touched; it then appends a record of itself
   (``sft_resumes``) and rewrites nothing the start recorded.
3. The stop handlers are armed (``GracefulStop``) as the run directory exists, so a signal
   while the run's inputs are frozen or its weights load is honoured too. A signal during the
   data build of step 1 ends the command as the signal does: no run exists yet to stop.
4. A resume's tokenizer and tokenised cache (from the run's own copies), then the model; once its
   weights are loaded the vocabulary is checked again (a no-op when step 1 could check it; the
   check itself when the weights were not in the local cache before the run).
   Validation loss is ours (``ludus_sft/val_loss.py``: total NLL over all supervised held-out
   tokens divided by their count), run every ``eval_every_steps`` by ``ValidationLoss``.
5. ``SeededTrainer.train``, from the newest *stamped* checkpoint when resuming: weights,
   optimizer, scheduler, RNG and data position all come back from it (the data order is
   a function of seed and epoch, see ``trainer.EpochSeededLengthSampler``).
   A logged loss or gradient norm that is not finite ends the run at that step (the library's
   ``stage.NonFiniteStop`` watching ``policy.SFT_WATCHED_LOG_KEYS``): STATUS=failed, the reason on record, one line naming the step and exit code 2.
6. If a stop was requested before the last step: STATUS=stopped. Otherwise: ``final/``
   (safetensors weights, or a LoRA recipe's base-bound adapter; tokenizer with our template and EOS; a
   generation config ending at the chat format's end tokens), STATUS=done, but only from weights that are finite everywhere
   (the library's ``stage.refuse_non_finite_weights``): otherwise no ``final/``
   and STATUS=failed.
   Either way the small evidence is exported to ``results/<run id>/``. Any exception marks the
   run failed and is re-raised.

On several cards steps 1 and the data stay in the command's own process,
which then names the run and hands it to one worker per card (``run_on_workers``); each worker runs
steps 2 to 6 as above (``run_as_worker``, ``continue_run``) on its share of every step, the library
deciding that only the first writes the run and agreeing every step's end. A
resume compares the recipe, the model and the data, never the hardware profile, so a
run stopped on N cards continues on M.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import hashlib

from ludus_core import chat, config, disk, guards, hub, runs, workers
from ludus_core.phases import Refusal
from ludus_sft import REPO_ROOT, disk_plan, local_source, lora_stage, model_check, policy, refusals, sources, vocabulary
from ludus_sft import data as sft_data
from ludus_sft.config import HARDWARE_KIND, SFT_KIND, SFTConfig, SFTHardware, check_batch_shape, model_config_file

STAGE = "sft"
SUMMARY_FILE = "summary_sft.json"


@dataclass(frozen=True)
class SFTSections:
    """The merged config of an SFT run: which model, which recipe, which hardware.

    Built where the recipe and the profile are first known together (``load_sections`` for a
    fresh start or a probe, ``run_sections`` for a resume), so the check that needs both, the
    batch shape (``config.check_batch_shape``), refuses here: before admission, any run
    directory or any data build.
    """

    model: config.ModelConfig
    sft: SFTConfig
    hardware: SFTHardware

    def __post_init__(self) -> None:
        check_batch_shape(self.sft, self.hardware)

    def merged(self) -> dict:
        """The mapping written to the run's config.yaml."""
        return {"model": self.model, "sft": self.sft, "hardware": self.hardware}


@dataclass(frozen=True)
class SFTInputs:
    """What a session trains from: the tokenizer (our chat format installed), the generation
    config ``final/`` will carry, and the tokenised data."""

    tokenizer: object
    generation_config: object
    prepared: sft_data.PreparedSFT


@dataclass(frozen=True)
class ResumeCheck:
    """What a resume's validation proved from the run directory alone (``check_resume``), for the command's plan."""

    run_dir: Path
    sections: SFTSections
    status: str


@dataclass(frozen=True)
class SFTOutcome:
    """How an SFT session ended."""

    run: runs.Run
    status: str
    global_step: int
    max_steps: int
    stop_reason: str | None
    results: Path | None


def load_sections(model_path, sft_path, hardware_path, overrides: dict[str, list[str]] | None = None) -> SFTSections:
    """Load the three section files, each with its own ``dotted.key=value`` overrides.

    ``model_path`` is a model config file or the name of one the library ships
    (``config.model_config_file``). The hardware profile loads under this pipeline's kind
    (``sft_hardware``); its overrides are still keyed
    ``hardware``, as a user writes them.
    """
    overrides = overrides or {}
    model = config.load("model", model_config_file(model_path), overrides.get("model"))
    return sections_for(model, sft_path, hardware_path, overrides)


def sections_for(model: config.ModelConfig, sft_path, hardware_path, overrides: dict[str, list[str]] | None = None) -> SFTSections:
    """The run's sections around a model section already built: ``load_sections``' recipe and profile half.

    ``ludus-sft --init`` builds its model section from a directory (``local_source.init_model``) and the recipe and
    profile load here exactly as for ``--model``, so the batch-shape check of ``SFTSections`` runs alike.
    """
    overrides = overrides or {}
    return SFTSections(
        model=model,
        sft=config.load(SFT_KIND, sft_path, overrides.get("sft")),
        hardware=config.load(HARDWARE_KIND, hardware_path, overrides.get("hardware")),
    )


def run_sections(run_dir: Path) -> SFTSections:
    """Rebuild the sections a run was started with, from its config.yaml.

    The stored file is read by the library's one reader of configuration files
    (``config.read_mapping``), so a stored file that is missing, unreadable, not YAML or not a
    mapping refuses in one line (``ConfigError``) as a recipe would, and so does one without a
    section the run needs. Nothing in the run is touched before this.
    """
    stored = Path(run_dir) / "config.yaml"
    raw = config.read_mapping(stored)
    missing = [field.name for field in dataclasses.fields(SFTSections) if field.name not in raw]
    if missing:
        raise config.ConfigError(f"{stored}: no {', '.join(missing)} section; it is not the config.yaml of an SFT run")
    where = f"{run_dir}/config.yaml"
    return SFTSections(
        model=config.build(config.ModelConfig, raw["model"], f"{where}:model"),
        sft=config.build(SFTConfig, raw["sft"], f"{where}:sft"),
        hardware=config.build(SFTHardware, raw["hardware"], f"{where}:hardware"),
    )


def run_sft(
    sections: SFTSections,
    name: str,
    *,
    runs_root: str | Path = "runs",
    results_root: str | Path = "results",
    cache_root: Path = sft_data.DEFAULT_CACHE_ROOT,
    prepared: sft_data.PreparedSFT | None = None,
    extra_callbacks: Sequence = (),
    free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
    query: Callable[[], str] | None = None,
    environ=None,
    cards: Sequence | None = None,
    worker_timing: dict | None = None,
):
    """Start a fresh SFT run and train it to the end or to a requested stop.

    Refusals come before anything is created: first (when the data is not handed in) a
    temporary directory too long for the data path's worker processes, which needs no
    directory and touches no dataset, then admission of every card the profile names
    (``admit_cards``; ``query`` and ``environ`` are its readers, for a test), which creates nothing
    either, and on several cards a model whose ``config.json`` names a rotary embedding that changes
    with the length it sees (``model_check.check_buffers_on_cards``). The inputs
    (the tokenizer and the tokenised data, built or loaded) come next and the
    vocabulary is checked against the model, all before the run directory is
    opened: a refusal there leaves no run.

    On several cards the command does all of that in its own process, the
    data built or verified once, checks that the full step splits over
    the cards it was given (``config.card_accumulation``), and hands the run to one worker per card
    (``run_on_workers``); it returns the workers' end (``workers.WorkersEnded``), whose exit code is
    the command's. ``cards`` is a test's injection, in place of the cards admission gives a real run.
    """
    # A local starting model's directory is never written: no root of the run's output or data inside it.
    local_source.refuse_outputs_inside_source(sections.model, runs=runs_root, results=results_root, cache_root=cache_root)
    lora_stage.refuse_outputs_inside(sections, runs=runs_root, results=results_root, cache_root=cache_root)
    lora_stage.refuse_unsupported_qlora(sections)  # a QLoRA recipe: one CUDA card and a saved base, before admission
    if prepared is None:
        sft_data.refuse_unless_workers_can_start(sections.sft, sections.model, cache_root=cache_root)
    devices = tuple(cards) if cards is not None else admit_cards(
        sections.hardware, admission_path(runs_root), free_bytes=free_bytes, query=query, environ=environ)
    model_check.check_buffers_on_cards(sections.model, len(devices))  # before any run exists
    inputs = load_inputs(sections, cache_root, prepared, None)
    vocabulary.refuse_unless_fits(sections.model, inputs.tokenizer, inputs.prepared)
    if lora_stage.lora_of(sections) is not None:  # a LoRA recipe: its dependency, base and input adapter, before any run
        lora_stage.preflight(sections, inputs.tokenizer)
    if len(devices) > 1:
        return run_on_workers(sections, devices, inputs, name=name, runs_root=runs_root, results_root=results_root,
                              cache_root=cache_root, worker_timing=worker_timing)
    [device] = devices
    lora_stage.require_runtime(sections)  # after admission, before the run exists: a LoRA recipe's imports
    provenance = runs.collect_provenance(sections.merged(), device=device, seed=sections.sft.train.seed, repo_dir=REPO_ROOT)
    run = runs.new(STAGE, name, sections.merged(), runs_root=runs_root, provenance=provenance)
    with runs.lock(run.path):
        return _train(run, sections, None, results_root, cache_root, inputs, extra_callbacks, free_bytes, fresh=True)


def resume_sft(
    run_dir: str | Path,
    *,
    results_root: str | Path = "results",
    cache_root: Path = sft_data.DEFAULT_CACHE_ROOT,
    prepared: sft_data.PreparedSFT | None = None,
    extra_callbacks: Sequence = (),
    free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
    hardware: SFTHardware | None = None,
    cards: Sequence | None = None,
    worker_timing: dict | None = None,
):
    """Continue a stopped or failed SFT run from its newest stamped checkpoint.

    Before anything is touched: the stored configuration (``run_sections``) and the start's
    record (``read_run_record``) are read, refusing either if it cannot be, and a temporary
    directory too long for a rebuild of the recorded data cache is refused; then admission and
    the run's lock.
    """
    run_dir = Path(run_dir)
    sections = resume_preconditions(run_dir, cache_root, prepared, hardware)
    local_source.refuse_outputs_inside_source(sections.model, runs=run_dir.parent, results=results_root,
                                              cache_root=cache_root)
    lora_stage.refuse_outputs_inside(sections, runs=run_dir.parent, results=results_root, cache_root=cache_root)
    devices = tuple(cards) if cards is not None else admit_cards(sections.hardware, run_dir.parent, free_bytes=free_bytes)
    model_check.check_buffers_on_cards(sections.model, len(devices))  # this segment's cards
    if len(devices) > 1:
        inputs = verified_resume_inputs(run_dir, sections, cache_root)
        return run_on_workers(sections, devices, inputs, resume=run_dir, runs_root=run_dir.parent,
                              results_root=results_root, cache_root=cache_root, worker_timing=worker_timing)
    lora_stage.require_runtime(sections)  # after admission, before the run is touched: a LoRA recipe's imports
    return continue_run(run_dir, sections, devices, results_root=results_root, cache_root=cache_root, prepared=prepared,
                        extra_callbacks=extra_callbacks, free_bytes=free_bytes)


def continue_run(run_dir: Path, sections: SFTSections, devices: Sequence, *, results_root, cache_root, prepared=None,
                 extra_callbacks: Sequence = (), free_bytes=guards.free_disk_bytes, cache_key: str | None = None) -> SFTOutcome:
    """A resume's work under the run's lock: the checkpoint, the frozen inputs proved, the run reopened, and training.

    The one-card resume, and each worker's on several cards (``cache_key``: the data the command
    verified, which a worker only loads). Every write into the run goes through the
    library's writer rule (the first worker), and the resume's record names the cards of this
    segment.
    """
    with runs.lock(run_dir):  # before reopen: a live process must not be resumed under it
        stopped = runs.Run(run_dir.name, run_dir)
        # A local starting model is the bytes the run recorded: compared before anything here can touch the run (a
        # checkpoint set aside, a record appended), on every card's resume too.
        refuse_if_local_source_changed(run_dir, sections)
        lora_stage.refuse_if_base_changed(run_dir, sections)  # a LoRA run's base: the bytes it recorded
        try:  # the library checks the disk again once what does not verify is set aside
            checkpoint, rejected = choose_checkpoint(run_dir / "checkpoints",
                                                     plan=disk_plan.resume_plan(sections.hardware, sections.model,
                                                                                lora_stage.lora_of(sections)),
                                                     free_bytes=free_bytes)
        except disk.DiskRefused as refused:
            runs.append_metrics(stopped, {"kind": "resume_refused", "reason": str(refused)})
            raise
        runs.check_resumable(stopped)
        try:
            inputs = verify_frozen_inputs(stopped, sections, cache_root, prepared, cache_key=cache_key)
        except runs.RunError as err:
            runs.append_metrics(stopped, {"kind": "resume_refused", "reason": str(err)})
            raise
        run = runs.reopen(run_dir)
        for path, reason in rejected:
            runs.append_metrics(run, {"kind": "checkpoint_rejected", "checkpoint": str(path), "reason": reason})
        runs.append_metrics(run, {"kind": "resume", "from_checkpoint": str(checkpoint) if checkpoint else None})
        runs.append_provenance(run, policy.SFT_RESUMES_KEY, resume_record(checkpoint, devices))
        return _train(run, sections, checkpoint, results_root, cache_root, inputs, extra_callbacks, free_bytes,
                      fresh=False)


def resume_preconditions(run_dir: Path, cache_root: Path, prepared=None, hardware: SFTHardware | None = None) -> SFTSections:
    """What a resume checks before admission and the run's lock; returns the run's sections.

    The stored configuration (``run_sections``) and the start's record (``read_run_record``),
    refusing either if it cannot be read, and a temporary directory too long for a rebuild of
    the recorded data cache (not when ``prepared`` hands the data in). Reads only the run
    directory and the cache root; writes nothing. ``hardware`` is the profile this segment runs
    on when the command names one (a run may continue on other cards or another number
    of them, with the same steps); the recipe's step must split over it as at a start.
    """
    sections = run_sections(run_dir)
    if hardware is not None:
        sections = dataclasses.replace(sections, hardware=hardware)
    refuse_if_local_source_changed(run_dir, sections)  # a local starting model: its bytes as the run recorded them
    lora_stage.refuse_if_base_changed(run_dir, sections)  # a LoRA run's base files, when they are local
    lora_stage.refuse_unsupported_qlora(sections)  # a QLoRA run continues on one CUDA card too (this segment's profile)
    cache_key = recorded_cache_key(read_run_record(run_dir))
    if prepared is None and cache_key is not None:
        sft_data.refuse_unless_built_or_workers_fit(sft_data.cache_dir_for_key(sections.sft, cache_key, cache_root))
    return sections


def check_resume(run_dir: str | Path, cache_root: Path = sft_data.DEFAULT_CACHE_ROOT,
                 hardware: SFTHardware | None = None) -> ResumeCheck:
    """A resume's validation (phase 1): everything provable from the run directory, touching nothing.

    ``resume_preconditions``, then that the run can be continued (its STATUS is readable and
    not ``done``) and its frozen inputs (``verify_frozen_copies``: the configuration key by key,
    the record of its inputs, its own copies of the tokenizer and the generation config, and
    every fingerprint that needs no data). It reads the run directory and the cache root only:
    no data, no weights, no lock, no record appended, so a refusal here leaves the run exactly
    as it was. ``resume_sft`` checks all of it again under the run's lock, with the data, before
    it touches the run; the command calls this first so that a resume that cannot go ahead is
    refused before admission, and ``--check`` can say so.
    """
    run_dir = Path(run_dir)
    sections = resume_preconditions(run_dir, cache_root, None, hardware)
    run = runs.Run(run_dir.name, run_dir)
    runs.check_resumable(run)
    verify_frozen_copies(run, sections)
    return ResumeCheck(run_dir, sections, runs.read_status(run))


def read_run_record(run_dir: Path) -> dict:
    """The run's ``provenance.json`` as a mapping; a record that is missing, unreadable, not JSON or not an object refuses.

    A resume proves it continues the same run from this record, so a record it cannot read is
    a refusal (``RunError``, one line naming the file), never a crash.
    """
    path = Path(run_dir) / "provenance.json"
    try:
        record = json.loads(path.read_text())
    except FileNotFoundError:
        raise runs.RunError(f"{path} is missing: cannot prove a resume would continue the same run, so refusing") from None
    except OSError as err:
        raise runs.RunError(f"{path}: cannot be read: {err.strerror or err}") from None
    except UnicodeDecodeError as err:
        raise runs.RunError(f"{path}: cannot be read: not {err.encoding} text (byte {err.start})") from None
    except json.JSONDecodeError as err:
        raise runs.RunError(f"{path}: not valid JSON at line {err.lineno}, column {err.colno}: {err.msg}") from None
    if not isinstance(record, dict):
        raise runs.RunError(f"{path}: top level must be a JSON object")
    return record


def refuse_if_local_source_changed(run_dir: Path, sections: SFTSections) -> None:
    """Refuse to continue a run whose local starting model's directory is not the bytes it recorded at start; reads only.

    A run started from a local full-model directory recorded that directory's every file (``sft.inputs.model_files``,
    ``stage.local_model_fingerprint``); the directory is fingerprinted again now and any file that moved, appeared or
    went is named. A directory that is gone cannot be had (``hub.SourceUnavailable``). A run from a Hub or random model
    has nothing to compare (it never recorded the key), so it resumes exactly as before. Nothing in the run is
    written, so a refusal leaves it as it was.
    """
    from ludus_core import hub

    if not hub.is_local_model(sections.model):
        return
    refuse_unless_source_is(recorded_source_files(run_dir, sections), sections,
                            f"refusing to resume {Path(run_dir).name}: its local model directory {sections.model.path} "
                            f"changed since the run started")


def recorded_source_files(run_dir: Path, sections: SFTSections) -> dict:
    """The fingerprint of a local starting model a run recorded at start (``sft.inputs.model_files``); refused when missing."""
    start = read_run_record(run_dir).get("sft")
    inputs = start.get("inputs") if isinstance(start, dict) else None
    recorded = inputs.get(policy.SFT_MODEL_FILES_KEY) if isinstance(inputs, dict) else None
    if not isinstance(recorded, dict):
        raise runs.RunError(f"{Path(run_dir) / 'provenance.json'} has no record of the files of its local model directory "
                            f"{sections.model.path}; cannot prove the run continues from the same model, so refusing")
    return recorded


def refuse_unless_source_is(original: dict, sections: SFTSections, refused: str) -> None:
    """Refuse (``RunError``) unless a local starting model's directory is, file for file, the ``original`` fingerprint.

    The one comparison of a local source with the bytes a run froze: on a resume before the run is touched, when
    workers take a fresh run over, and right after the policy's weights load (``_train``), so a directory changed
    while a run prepared or loaded is caught before any optimizer exists. ``refused`` opens the refusal's line, which
    names every file that moved, appeared or went. It catches an ordinary change; a change made and undone between
    two readings is not seen, and nothing here makes the directory immutable.
    """
    from ludus_core import stage

    changed = stage.changed_inputs(original, stage.local_model_fingerprint(sections.model))
    if changed:
        raise runs.RunError(f"{refused} ({', '.join(changed)}); the run trains from the bytes it recorded, so put them "
                            f"back or start a new run")


def recorded_cache_key(record: dict) -> str | None:
    """The data cache key a run's start recorded (``sft.inputs.data.cache_key``), or None when there is none to read.

    A record without one is refused later, where the inputs are checked (``verify_frozen_inputs``).
    """
    node = record
    for key in ("sft", "inputs", "data", "cache_key"):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node if isinstance(node, str) and node else None


def resume_record(checkpoint: Path | None, devices: Sequence = ()) -> dict:
    """What a resume appends to provenance: when, from which checkpoint, at which commit of the code, on which cards.

    The cards are this segment's (a run stopped on N cards may continue on M), each as
    admission named it; the start's are in the start's own record (``runs.collect_provenance``).
    """
    return {
        "time": runs.utc_now().isoformat(),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "git": runs.git_state(REPO_ROOT),
        "devices": [dataclasses.asdict(device) for device in devices],
    }


# --- Several cards: the command hands the run to one worker per card -----------

WORKER_MODULE = "ludus_sft.worker"  # what each worker runs; this snapshot leaves the worker modules out (one card only)
PLAN_FILE = "plan.json"  # beside config.yaml in the plan's private folder: what the run's sections do not say


@dataclass(frozen=True)
class WorkerPlan:
    """What every worker of a run is handed: the run's sections, the admitted cards, where things go, the data's key."""

    sections: SFTSections
    devices: tuple
    name: str | None
    resume: Path | None
    runs_root: Path
    results_root: Path
    cache_root: Path
    cache_key: str
    model_files: dict | None = None  # a fresh start from a local directory: its files as the command read them


def run_on_workers(sections: SFTSections, devices: Sequence, inputs: SFTInputs, *, name: str | None = None,
                   resume: Path | None = None, runs_root, results_root, cache_root, worker_timing: dict | None = None):
    """Hand a run to one worker per card and wait for them; return how they ended (``workers.WorkersEnded``).

    In the command's own process, after admission, the data (built or verified once) and
    the vocabulary: first the full step must split over the cards it was given (validation's check,
    ``config.step_accumulation``). Then the run is named before any worker starts (``runs.claim_run_id``, or a resume's own directory), and each worker is handed the plan
    (``WorkerPlan``, written to a private folder removed afterwards) and the run's name
    (``runs.worker_environment``). The first worker writes the run; when another worker decided the
    outcome, or the first was ended before it closed the run, the end is recorded in the run
    (``runs.record_workers_end``). ``worker_timing`` is ``run_workers``' waits, for a test.
    """
    import shutil
    import tempfile

    from ludus_core import workers
    from ludus_sft.config import step_accumulation

    # Validation's check of the full step, for the cards actually admitted; an epoch's short last step
    # needs none (cards.step_shares shares it as evenly as it can).
    step_accumulation(sections.sft.train.effective_batch, sections.hardware, len(devices))
    run_id = Path(resume).name if resume is not None else runs.claim_run_id(STAGE, name, runs_root=runs_root)
    folder = Path(tempfile.mkdtemp(prefix="ludus-sft-plan-"))
    try:
        from ludus_core import stage

        # A fresh start's local starting model, as the command read it: every worker proves it reads the same bytes
        # before it opens the run (a resume proves it against the run's own record, in continue_run).
        model_files = stage.local_model_fingerprint(sections.model) if resume is None else None
        write_worker_plan(folder, WorkerPlan(sections, tuple(devices), name, Path(resume) if resume else None,
                                             Path(runs_root), Path(results_root), Path(cache_root),
                                             inputs.prepared.manifest["cache_key"], model_files))
        # say=False: the command says the whole end itself, from the record (record_workers_end).
        ended = workers.run_workers(devices, WORKER_MODULE, ["--plan", str(folder)], env=runs.worker_environment(run_id),
                                    say=False, **(worker_timing or {}))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    runs.record_workers_end(Path(runs_root) / run_id, ended)
    return ended


def write_worker_plan(folder: Path, plan: WorkerPlan) -> None:
    """Write a plan for the workers: the sections as a run's config.yaml (``run_sections`` reads it back), the rest as JSON."""
    (folder / "config.yaml").write_text(config.dump_yaml(plan.sections.merged()))
    runs.write_json(folder / PLAN_FILE, {
        "devices": [dataclasses.asdict(device) for device in plan.devices], "name": plan.name,
        "resume": str(plan.resume) if plan.resume else None, "runs_root": str(plan.runs_root),
        "results_root": str(plan.results_root), "cache_root": str(plan.cache_root), "cache_key": plan.cache_key,
        "model_files": plan.model_files})


def read_worker_plan(folder: Path) -> WorkerPlan:
    """A worker's plan, as its command wrote it (``write_worker_plan``)."""
    record = json.loads((Path(folder) / PLAN_FILE).read_text())
    return WorkerPlan(run_sections(Path(folder)), tuple(guards.DeviceInfo(**d) for d in record["devices"]), record["name"],
                      Path(record["resume"]) if record["resume"] else None, Path(record["runs_root"]),
                      Path(record["results_root"]), Path(record["cache_root"]), record["cache_key"],
                      record.get("model_files"))


def run_as_worker(plan: WorkerPlan) -> SFTOutcome:
    """One worker's part of a run on several cards: the stage as one card runs it, the library deciding who writes.

    A fresh start loads the tokenizer and only loads the data the command prepared (``data.load_prepared``,
    refused when it is absent or another), records every card in provenance, and opens the
    run by ``runs.new``, which in the first worker creates the directory the command named and in the
    others waits for it; a resume continues it (``continue_run``). Then ``_train``, every
    step's share this worker's (``cards.worker_batches`` through ``trainer.CardBatchSampler``).
    """
    from ludus_core import stage

    sections, devices = plan.sections, plan.devices
    if plan.resume is not None:
        return continue_run(plan.resume, sections, devices, results_root=plan.results_root, cache_root=plan.cache_root,
                            cache_key=plan.cache_key)
    if plan.model_files is not None:  # before the run is opened: the local model's bytes as the command read them
        refuse_unless_source_is(plan.model_files, sections, f"the local model directory {sections.model.path} changed "
                                                            f"after the command read it")
    tokenizer = sources.load_tokenizer(sections.model)
    prepared = sft_data.load_prepared(sections.sft, sections.model, tokenizer, cache_root=plan.cache_root,
                                      cache_key=plan.cache_key)
    inputs = SFTInputs(tokenizer, stage.generation_config(tokenizer), prepared)
    vocabulary.refuse_unless_fits(sections.model, tokenizer, prepared)
    provenance = runs.collect_provenance(sections.merged(), device=list(devices), seed=sections.sft.train.seed,
                                         repo_dir=REPO_ROOT)
    run = runs.new(STAGE, plan.name, sections.merged(), runs_root=plan.runs_root, provenance=provenance)
    with runs.lock(run.path):
        return _train(run, sections, None, plan.results_root, plan.cache_root, inputs, (), guards.free_disk_bytes,
                      fresh=True, source_files=plan.model_files)


def verified_resume_inputs(run_dir: Path, sections: SFTSections, cache_root: Path) -> SFTInputs:
    """A resume's inputs proved once in the command's own process before its workers start.

    The run's frozen configuration and copies, and its data built or loaded and fingerprinted, as one
    card's resume proves them (``verify_frozen_inputs``); each worker proves them again, loading only.
    """
    return verify_frozen_inputs(runs.Run(Path(run_dir).name, Path(run_dir)), sections, cache_root, None)


def admit_cards(hardware: SFTHardware, path: str | Path, *, free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
                query: Callable[[], str] | None = None, environ=None) -> tuple:
    """Admit a run on its profile's cards, in the command's own process, before any torch.

    One card (or the cpu): the library's ``guards.admit_run``, exactly as always, as a tuple of one.
    Several: ``guards.admit_cards``, which checks the disk, then every card by the guard's own rule,
    each held to the profile's ``foreign_memory_limit_mib`` when it sets one: a pinned
    list card by card, a kind among the free cards that match it, lowest index first, so a run never
    lands on a card someone else is using. ``CUDA_VISIBLE_DEVICES`` becomes the chosen cards, in
    order. ``query`` (nvidia-smi's reader, looked up when the check runs) and ``environ`` (the
    process's own environment when None) are the library's, for a test's fake card readings.
    """
    if config.worker_count(hardware) == 1:
        return (guards.admit_run(hardware, path, free_bytes=free_bytes),)
    return guards.admit_cards(hardware, path, free_bytes=free_bytes,
                              query=query if query is not None else guards.query_nvidia_smi, environ=environ)


def admission_path(runs_root: str | Path) -> Path:
    """Where admission measures free disk for a new run: the runs root, or its nearest ancestor that exists.

    ``guards.admit_run`` makes the directory it is given; handing it one that exists already
    (on the same file system as the runs root to be) means a refused admission writes nothing,
    not even an empty runs root. ``runs.new`` makes the root when the run is admitted.
    """
    path = Path(runs_root).absolute()
    while not path.exists():
        path = path.parent
    return path


def frozen_dir(run: runs.Run) -> Path:
    """Where a run keeps its own copies of the tokenizer and the generation config."""
    return run.path / policy.SFT_INPUTS_DIR


def load_inputs(sections: SFTSections, cache_root: Path, prepared, frozen: Path | None) -> SFTInputs:
    """The session's inputs: from the Hub at the pinned revision on a fresh start, from the run's
    own copies on a resume (``frozen``); the tokenised data from the cache (or ``prepared``)."""
    if frozen is None:
        from ludus_core import stage

        tokenizer = sources.load_tokenizer(sections.model)  # a tokenizer that cannot be had refuses, naming it
        generation = stage.generation_config(tokenizer)
    else:
        tokenizer, generation = load_frozen_copies(frozen, sections.model.chat_format)
    if prepared is None:
        prepared = sft_data.build_or_load(sections.sft, sections.model, tokenizer, cache_root=cache_root)
    return SFTInputs(tokenizer, generation, prepared)


def load_frozen_copies(frozen: Path, chat_format: str) -> tuple:
    """The run's own copies of its tokenizer (with ``chat_format``, the run's model config's) and generation config.

    The tokenizer is loaded by the library's one loader (``chat.load_tokenizer``), so it is checked
    against its own ``tokenizer.json`` as every tokenizer is.
    A copy the libraries cannot load (its files damaged or gone, or loading as another class than
    its file describes) means the run cannot prove it continues with the inputs it started with,
    so it is a refusal (``RunError``, one line), not the library's traceback.
    """
    from transformers import GenerationConfig

    try:  # from the run directory only, never the network: a resume's validation reads them
        tokenizer = chat.load_tokenizer(str(frozen / policy.SFT_INPUTS_TOKENIZER), None, local_files_only=True,
                                        chat_format=chat_format)
        generation = GenerationConfig.from_pretrained(str(frozen / policy.SFT_INPUTS_GENERATION), local_files_only=True)
    except (OSError, ValueError) as err:
        reason = (str(err).strip().splitlines() or [type(err).__name__])[0]
        raise runs.RunError(f"{frozen}: the run's own copies of its tokenizer and generation config cannot be "
                            f"loaded ({type(err).__name__}: {reason}); cannot prove a resume would continue the "
                            f"same run, so refusing") from None
    return tokenizer, generation


def freeze_inputs(run: runs.Run, sections: SFTSections, inputs: SFTInputs, cache_root: Path) -> dict:
    """Keep the run's own copies of the tokenizer and generation config; return the fingerprints to record.

    The fingerprints are taken from the copies as a resume will read them back, so start and
    resume are compared like with like; a copy that does not reproduce the tokenizer or
    generation config it was made from is refused here, at the start.
    """
    folder = frozen_dir(run)
    inputs.tokenizer.save_pretrained(str(folder / policy.SFT_INPUTS_TOKENIZER))
    inputs.generation_config.save_pretrained(str(folder / policy.SFT_INPUTS_GENERATION))
    reread = load_inputs(sections, cache_root, inputs.prepared, folder)
    recorded = input_fingerprints(sections, reread, folder)
    original = input_fingerprints(sections, inputs, folder)
    from ludus_core import stage

    differ = stage.changed_inputs(original, recorded)
    if differ:
        raise runs.RunError(f"the run's own copies of its inputs do not reproduce them: {', '.join(differ)}")
    return recorded


def input_fingerprints(sections: SFTSections, inputs: SFTInputs, frozen: Path) -> dict:
    """A fingerprint of every input the run depends on, as the start records it and a resume recomputes it.

    The starting model (a Hub repo: its pinned commit; the random model: its spec), the
    tokenizer's real encoding state (``chat.tokenizer_fingerprint``, template included) and
    its template's hash, the generation config, the run's own copies (every file), and the
    tokenised data cache (its key, its manifest, every file). The configuration itself is
    fingerprinted apart, by ``config.config_fingerprint`` (``sft.config``), so a refusal can
    name each changed key with its values.
    """
    return {**copy_fingerprints(sections, inputs.tokenizer, inputs.generation_config, frozen),
            DATA_FINGERPRINT: data_fingerprint(inputs.prepared)}


# The part of a run's input fingerprints that needs the tokenised data (``input_fingerprints``).
DATA_FINGERPRINT = "data"


def copy_fingerprints(sections: SFTSections, tokenizer, generation_config, frozen: Path) -> dict:
    """Every input fingerprint that needs no data: the starting model, the tokenizer, its template, the generation config, the copies."""
    from ludus_core import stage

    return {**own_fingerprints(sections, tokenizer, generation_config), "copies": stage.fingerprint_files(frozen)}


def own_fingerprints(sections: SFTSections, tokenizer, generation_config) -> dict:
    """The fingerprints of what a process builds for itself: the starting model, the tokenizer, its template, the generation config."""
    from ludus_core import stage

    record = {
        "model": config.to_dict(sections.model),
        "tokenizer": sft_data.encoding_state(tokenizer, sections.model),
        "template_sha256": hashlib.sha256((tokenizer.chat_template or "").encode()).hexdigest(),
        "generation_config": stage.fingerprint_value(generation_config.to_dict()),
    }
    model_files = stage.local_model_fingerprint(sections.model)  # None for a Hub or random model: no key, as before
    if model_files is not None:
        record[policy.SFT_MODEL_FILES_KEY] = model_files
    adapter_files = lora_stage.adapter_fingerprint(sections)  # None without an input adapter: no key, as before
    if adapter_files is not None:
        record[policy.SFT_ADAPTER_FILES_KEY] = adapter_files
    return record


def worker_fingerprints(sections: SFTSections, inputs: SFTInputs) -> dict:
    """The fingerprints every worker compares before its first step (``agree.same_inputs`` across workers).

    Every input a worker builds for itself: the starting model, the tokenizer's state and template,
    the generation config and the tokenised data (its key, manifest and files). The run's own copies
    are left out: only the first worker writes them.
    """
    return {**own_fingerprints(sections, inputs.tokenizer, inputs.generation_config),
            DATA_FINGERPRINT: data_fingerprint(inputs.prepared)}


def data_fingerprint(prepared: sft_data.PreparedSFT) -> dict:
    """The tokenised data cache's fingerprint: its key, its manifest and every file."""
    from ludus_core import stage

    return {"cache_key": prepared.manifest.get("cache_key"), "manifest": stage.fingerprint_value(prepared.manifest),
            "files": stage.fingerprint_files(prepared.path)}


def verify_frozen_inputs(run: runs.Run, sections: SFTSections, cache_root: Path, prepared, *,
                         cache_key: str | None = None) -> SFTInputs:
    """Load a resume's inputs from the run's own copies and refuse unless every fingerprint is unchanged.

    The start's record (``provenance.json`` ``sft``) is the reference. Everything that needs no
    data first (``verify_frozen_copies``: the configuration, then the copies' fingerprints), so
    a resume whose copies moved is refused before any data is read; then the tokenised data
    (``build_or_load``, or ``prepared``) and every fingerprint again, the data's included
    (``sft.inputs``: every path that differs). Nothing in the run has been touched when a
    refusal is raised.
    """
    from ludus_core import stage

    recorded, tokenizer, generation = verify_frozen_copies(run, sections)
    if prepared is None and cache_key is not None:  # a worker: the command verified the data; it only loads it
        prepared = sft_data.load_prepared(sections.sft, sections.model, tokenizer, cache_root=cache_root, cache_key=cache_key)
    elif prepared is None:
        prepared = sft_data.build_or_load(sections.sft, sections.model, tokenizer, cache_root=cache_root)
    inputs = SFTInputs(tokenizer, generation, prepared)
    changed = stage.changed_inputs(recorded, input_fingerprints(sections, inputs, frozen_dir(run)))
    if changed:
        raise runs.RunError(f"refusing to resume {run.path.name}: its inputs changed since it started: {', '.join(changed)}")
    return inputs


def verify_frozen_copies(run: runs.Run, sections: SFTSections) -> tuple[dict, object, object]:
    """A resume's frozen inputs, as far as they can be proved without data; returns the record, tokenizer and generation config.

    The configuration first (``runs.frozen_config_refusal``: each changed key with its recorded
    and its present value; the model and the recipe, never the hardware profile: ``without_hardware``), then the start's record of its
    inputs, the run's own copies of the tokenizer and the generation config, and every input
    fingerprint but the data's (``copy_fingerprints``). Reads the run directory only; any
    difference is a ``RunError`` naming it.
    """
    from ludus_core import stage

    start = read_run_record(run.path).get("sft") or {}
    if not isinstance(start, dict):
        raise runs.RunError(f"{run.path / 'provenance.json'}: its sft record is not a mapping; cannot prove a resume "
                            f"would continue the same run, so refusing")
    refusal = runs.frozen_config_refusal(run, without_hardware(sections.merged()), recorded_without_hardware(start.get("config")))
    if refusal:
        raise runs.RunError(refusal)
    recorded = start.get("inputs")
    if not recorded:
        raise runs.RunError(f"{run.path} has no record of its inputs (started before inputs were frozen); cannot "
                            f"prove a resume would continue the same run, so refusing")
    missing = [name for name in (policy.SFT_INPUTS_TOKENIZER, policy.SFT_INPUTS_GENERATION)
               if not (frozen_dir(run) / name).is_dir()]
    if missing:
        raise runs.RunError(f"{frozen_dir(run)} lacks the run's own copies of its {' and '.join(missing)}; cannot "
                            f"prove a resume would continue the same run, so refusing")
    if not isinstance(recorded, dict):
        raise runs.RunError(f"{run.path / 'provenance.json'}: its record of the run's inputs is not a mapping; cannot "
                            f"prove a resume would continue the same run, so refusing")
    tokenizer, generation = load_frozen_copies(frozen_dir(run), sections.model.chat_format)
    without_data = {key: value for key, value in recorded.items() if key != DATA_FINGERPRINT}
    changed = stage.changed_inputs(without_data, copy_fingerprints(sections, tokenizer, generation, frozen_dir(run)))
    if changed:
        raise runs.RunError(f"refusing to resume {run.path.name}: its inputs changed since it started: {', '.join(changed)}")
    return recorded, tokenizer, generation


def without_hardware(merged: dict) -> dict:
    """A run's sections without its hardware profile: what a resume compares, the model and the recipe."""
    return {section: value for section, value in merged.items() if section != "hardware"}


def recorded_without_hardware(recorded):
    """The start's configuration record with its hardware keys left out, so a resume compares like with like.

    A record that is not of the fingerprint's shape is returned as it is, for ``frozen_config_refusal`` to refuse.
    """
    if not isinstance(recorded, dict) or not isinstance(recorded.get("values"), dict):
        return recorded
    values = {key: value for key, value in recorded["values"].items() if not key.startswith("hardware.")}
    return {**recorded, "values": values}


def choose_checkpoint(checkpoints_dir: Path, *, plan=None, free_bytes=guards.free_disk_bytes):
    """The checkpoint an SFT resume continues from; the rule is shared, in ``stage.choose_checkpoint``.

    With the resume's disk ``plan`` the library checks the disk again there, once the rejected checkpoints are set
    aside and before any step, read by ``free_bytes`` and saying this pipeline's way to keep
    fewer checkpoints (``policy.RESUME_KEEP_HINT``)."""
    from ludus_core import stage

    return stage.choose_checkpoint(checkpoints_dir, plan=plan, free_bytes=free_bytes, keep_hint=policy.RESUME_KEEP_HINT)


def _train(run, sections, checkpoint, results_root, cache_root, inputs: SFTInputs, extra_callbacks, free_bytes, *,
           fresh: bool, source_files: dict | None = None) -> SFTOutcome:
    """Train and close the run, from ``inputs`` loaded before. Shared by a fresh start and a resume.

    A fresh start (``fresh``) keeps its own copies of its inputs and records, once, the
    fingerprint of its whole configuration (``sft.config``) and of every other input
    (``sft.inputs``). A resume arrives with ``inputs`` already verified against that record
    and writes nothing into it. Once the weights are loaded, the vocabulary is checked against
    them (``vocabulary.refuse_unless_fits``): when it could be checked before the run directory
    was opened it passes again; when the weights were not in the local cache then, this is the
    check, before any step.

    A local starting model is compared again right after its weights load and before the Trainer
    (so its optimizer) exists, against the original fingerprint: ``source_files`` when the caller
    holds it (a fresh run's workers: the bytes the command read), else the run's own record
    (``sft.inputs.model_files``, written at a fresh start's top or read on a resume). The proof that
    every parameter of the loaded policy trains comes right after.
    """
    from ludus_core import stage
    from ludus_sft import trainer as sft_trainer
    from ludus_sft.val_loss import validation_loss

    from ludus_sft import disk_plan

    # The run's disk plan, made before the weights load (a stop asked while they load is caught).
    lora = lora_stage.lora_of(sections)
    callbacks = disk_plan.callbacks_for(run, sections.hardware,
                                        disk_plan.run_count(sections.model, inputs.tokenizer, lora), free_bytes,
                                        lora=lora)
    callbacks.graceful.arm()
    try:
        if fresh and runs.is_writer():  # the run's own copies and records: the first worker's
            runs.add_provenance(run, {"sft": {"config": config.config_fingerprint(sections.merged()),
                                              "inputs": freeze_inputs(run, sections, inputs, cache_root),
                                              **local_source.provenance_entries(sections.model)}})
        tokenizer, prepared = inputs.tokenizer, inputs.prepared
        several = workers.worker_count() > 1
        # Stopped while loading, one card: nothing trained, nothing to save (stage.agree_start's one-worker check, early).
        if not several and callbacks.graceful.pending():
            return _close(run, sections, "stopped", 0, -1, callbacks.stop.reason, results_root, prepared)
        # A LoRA run freezes, before its weights load, the input adapter it trains from (the run's own record) and the
        # base's bytes, so both are compared again right after the load and before any Trainer exists.
        adapter_before = frozen_input_adapter(run, sections, fresh) if lora is not None else None
        base_before = lora_stage.base_files_now(sections) if lora is not None else None
        quantization = lora_stage.quantization_of(sections)  # QLoRA: packed as it loads; any other call is unchanged
        model = sources.load_weights(sections.model, tokenizer, sections.hardware.weights_dtype,
                                     **({"quantization": quantization} if quantization is not None else {}))
        if hub.is_local_model(sections.model):  # the weights just loaded are the bytes the run froze, before any optimizer
            refuse_unless_source_is(source_files if source_files is not None else recorded_source_files(run.path, sections),
                                    sections, f"the local model directory {sections.model.path} changed while the run "
                                              f"loaded it")
        lora_policy = None
        if lora is None:
            # The loaded policy itself trains in full (no adapter, nothing quantized or frozen), proved before the
            # Trainer exists and so before its optimizer; a fresh start records it once beside its inputs.
            full_parameter = stage.full_parameter_record(model)
            if fresh and runs.is_writer():
                start = runs.read_json(run.path / "provenance.json")["sft"]
                runs.add_provenance(run, {"sft": {**start, policy.SFT_FULL_PARAMETER_KEY: full_parameter}})
        else:
            # A LoRA recipe: the base wrapped once as its adapter policy and proved by identity before any Trainer or
            # optimizer exists (lora_stage.prepare); its record is the run's sft.lora, never full_parameter.
            full_parameter = None
            lora_policy = lora_stage.prepare(model, sections, tokenizer, adapter_before=adapter_before,
                                             base_before=base_before)
            lora_stage.refuse_if_base_changed(run.path, sections, current=lora_policy.base_files)
            model = lora_policy.model
            if runs.is_writer() and lora_stage.recorded(run.path) is None:
                start = runs.read_json(run.path / "provenance.json")["sft"]
                runs.add_provenance(run, {"sft": {**start, policy.SFT_LORA_KEY: lora_stage.record(lora_policy, sections)}})
            disk_plan.install_lora_plan(callbacks, run, sections.hardware, model, free_bytes)
        stage.refuse_random_layers(model)  # on several workers, no dropout; never refused on one card
        stage.refuse_changing_buffers(model)  # nor a part whose buffers training changes
        vocabulary.refuse_unless_fits(sections.model, tokenizer, prepared)
        collate = sft_trainer.PaddingCollator(pad_id=tokenizer.pad_token_id)
        validation = sft_trainer.ValidationLoss(
            run,
            prepared.validation,
            collate,
            every=sections.sft.train.eval_every_steps,
            batch_size=sections.hardware.sft_micro_batch,
            autocast_bf16=stage.bf16_autocast(sections.hardware),
            measure=validation_loss,
        )
        trainer = sft_trainer.SeededTrainer(
            model=model,
            args=sft_trainer.training_arguments(sections.sft, sections.hardware, run),
            step_plan=sft_trainer.step_plan(sections.sft, sections.hardware),  # a step's micro-batches
            data_collator=collate,
            train_dataset=prepared.train,
            processing_class=tokenizer,
            # Last, so a step's records (train, eval) are written before a non-finite one ends the run.
            callbacks=[*extra_callbacks, *callbacks.all(), validation, stage.NonFiniteStop(policy.SFT_WATCHED_LOG_KEYS),
                       *lora_callbacks(lora_policy)],
        )
        if lora_policy is not None:  # the Trainer holds the policy as it was proved: recheck before the first step
            from ludus_core import lora as core_lora

            core_lora.lora_record(trainer.model, lora, resolved=lora_policy.resolved)
        from ludus_core import agree

        agree.same_inputs(worker_fingerprints(sections, inputs))  # across workers; nothing on one card
        if several:  # a stop asked of any worker while loading is agreed once the group exists, never alone
            reason = stage.agree_start(callbacks)  # the library's agreement before the first step
            if reason is not None:
                return _close(run, sections, "stopped", 0, -1, reason, results_root, prepared,
                              full_parameter=full_parameter, lora_record=lora_proof(lora_policy))
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        step, max_steps = trainer.state.global_step, trainer.state.max_steps
        # a stop answered at a step before the last, or asked since training ended (answered here by a
        # checkpoint of the ended state, agreed by every worker), closes the run stopped; else it goes on to final/.
        stopped = stage.stop_after_training(trainer, callbacks)
        if stopped is not None:
            return _close(run, sections, "stopped", step, max_steps, stopped, results_root, prepared, trainer,
                          full_parameter=full_parameter, lora_record=lora_proof(lora_policy))
        stage.refuse_non_finite_weights(trainer.model)  # final/ is never written from weights that are not finite
        if lora_policy is None:
            stage.write_final(trainer, tokenizer, run, pipeline=STAGE, generation=inputs.generation_config)
        else:  # the adapter alone, base-bound (ludus_core.adapter): never the base's weights
            write_lora_final(trainer, tokenizer, run, sections, inputs, lora_policy)
        return _close(run, sections, "done", step, max_steps, callbacks.stop.reason, results_root, prepared, trainer,
                      full_parameter=full_parameter, lora_record=lora_proof(lora_policy))
    except Refusal as refused:  # refused on purpose in the run: the reason goes on record
        if runs.is_writer():
            refusals.record_refusal(run, refused)
        runs.finish(run, "failed", results_root=results_root)
        raise
    except BaseException:
        runs.finish(run, "failed", results_root=results_root)
        raise
    finally:
        callbacks.graceful.disarm()


def frozen_input_adapter(run, sections, fresh: bool) -> dict | None:
    """The input adapter's frozen fingerprint for this session (None without one): the run's recorded
    ``sft.inputs.adapter_files``; a fresh run's other workers, which may not see the first worker's record yet, take it
    now, before their weights load (the command validated the same bytes)."""
    if lora_stage.input_adapter(sections) is None:
        return None
    try:
        return lora_stage.frozen_adapter(run.path, sections)
    except runs.RunError:
        if fresh and not runs.is_writer():
            return lora_stage.adapter_fingerprint(sections)
        raise


def lora_callbacks(lora_policy) -> list:
    """A LoRA run's extra Trainer callback: its optimizer must hold the adapter alone (``lora.adapter_only_optimizer``)."""
    if lora_policy is None:
        return []
    from ludus_core import lora as core_lora

    return [core_lora.adapter_only_optimizer(lora_policy.model)]


def lora_proof(lora_policy) -> dict | None:
    """A LoRA session's proof of what trains (``lora.lora_record``), for its summary; None for a full-parameter run."""
    return None if lora_policy is None else lora_policy.proof


def write_lora_final(trainer, tokenizer, run, sections, inputs: SFTInputs, lora_policy) -> None:
    """A LoRA run's ``final/``: the base-bound adapter (``adapter.write_adapter_final``), in the run's chat format."""
    from ludus_core import adapter

    chat_format = chat.installed_format(tokenizer)
    if chat_format is None:
        raise RuntimeError("final/ would be written without one of this library's chat formats")
    adapter.write_adapter_final(trainer.model, tokenizer, inputs.generation_config, run.final,
                                lora=lora_stage.lora_of(sections), resolved=lora_policy.resolved, base=sections.model,
                                base_files=lora_policy.base_files, pipeline=STAGE, run=run, chat_format=chat_format,
                                input_adapter=lora_stage.input_adapter(sections), proof=lora_policy.proof)


def _close(run, sections, status, step, max_steps, stop_reason, results_root, prepared, trainer=None, *,
           full_parameter: dict | None = None, lora_record: dict | None = None) -> SFTOutcome:
    """Write the run summary, set the final STATUS and export the evidence (the first worker's, on several cards).

    ``full_parameter`` is this session's proof that its loaded policy trains in full (``stage.full_parameter_record``),
    None when the session ended before its weights loaded.
    """
    if runs.is_writer():
        runs.write_json(run.path / SUMMARY_FILE, summary(status, step, max_steps, stop_reason, prepared, trainer,
                                                         sections.model, full_parameter, lora_record,
                                                         lora=lora_stage.lora_of(sections) is not None))
    results = runs.finish(run, status, results_root=results_root)
    return SFTOutcome(run, status, step, max_steps, stop_reason, results)


def summary(status, step, max_steps, stop_reason, prepared, trainer, model=None, full_parameter=None, lora_record=None,
            *, lora: bool = False) -> dict:
    """The small record of what a session did, exported with the run's evidence.

    A model in a chat format other than ChatML adds ``chat_format`` (``data.chat_format_record``),
    so a ChatML summary keeps the keys it always had. ``full_parameter`` is the session's proof
    that its loaded policy trained in full (``stage.full_parameter_record``: the training mode and
    the total and trainable parameter counts), None when its weights never loaded; a session that
    started from a local directory also names it (``model_source``).
    """
    history = trainer.state.log_history if trainer is not None else []
    train_losses = [h["loss"] for h in history if "loss" in h]
    eval_losses = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    return {
        "status": status,
        "global_step": step,
        "max_steps": max_steps,
        "stop_reason": stop_reason,
        "tokens_seen": trainer.state.num_input_tokens_seen if trainer is not None else 0,
        "first_train_loss": train_losses[0] if train_losses else None,
        "last_train_loss": train_losses[-1] if train_losses else None,
        "last_eval": {"step": eval_losses[-1][0], "eval_loss": eval_losses[-1][1]} if eval_losses else None,
        "train_examples": len(prepared.train),
        "validation_examples": len(prepared.validation),
        "data_cache": {"path": str(prepared.path), "key": prepared.manifest.get("cache_key")},
        **(sft_data.chat_format_record(model) if model is not None else {}),
        # A LoRA session records its own proof (training_mode lora) under its own key, never full_parameter; a
        # full-parameter session's summary keeps exactly the keys it always had.
        **({policy.SFT_LORA_KEY: lora_record} if lora else {policy.SFT_FULL_PARAMETER_KEY: full_parameter}),
        **({"model_source": hub.model_source_record(model)} if model is not None and hub.is_local_model(model) else {}),
    }
