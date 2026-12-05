"""Evaluate a model on an environment's split in chat or few-shot mode (``ludus-rl eval``).

The flow, and where each output goes:

1. Admission (``guards.admit_run``) before any model loads; a run directory
   ``runs/eval-<UTC time>-<name>/`` holding the run lock for the life of the process.
2. The model: a run's ``final/`` directory (weights, tokenizer and template as SFT wrote
   them) or any model directory, a model config YAML (a pinned Hub model, or the tiny random
   one: ``ludus_core.testing.model_config_path``), or ``hub:<repo>@<40-hex revision>``, with
   the tokenizer it came with.
3. Prompts. ``chat``: the task's messages through ``generate_chat``, in the model's own chat
   format: this project's encoder (``chat.encode_prompt``)
   in the format its origin record names for one of our own models, and the model's own
   shipped template for any other (a foreign model: a published checkpoint, which a model
   config names, included). ``--template ours`` prompts any model through this project's
   encoder in the format of ours it has: its record's, else the one its model config names
   (``chat_format``, ChatML when it names none), else ChatML. The summary records which
   (``prompt_template``), and provenance the format.
   ``fewshot``: ``env.fewshot_prompt(task, k)`` through ``generate_text``, cut at
   ``env.fewshot_stop``. Few-shot mode is refused, before any model loads, when the
   environment's exemplar pool (``env.fewshot_fingerprints()``) shares a question
   fingerprint with the evaluated split (``env.fingerprints(split)``), or when the
   environment cannot say what its pool is: those numbers would measure recall, not skill.
4. Scoring with the environment's own ``score``; one JSONL record per completion (task id,
   prompt mode, completion, finished, and the whole Score: parsed answer, how, correct and
   any field the scoring adds) in the run directory; the summary (``eval.summary.summarize``
   as it returns it, the count of prompts too long for the model's context, pass@k when each
   task has several samples, and the report tags) is written there and exported to
   ``results/<run id>/``.

Reading the ``test`` split is allowed here and only here.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from ludus_core import chat, config, guards, policy, runs
from ludus_core.phases import Refusal
from ludus_rl import REPO_ROOT, policy as rl_policy
from ludus_rl.envs.base import HOW_PROMPT_TOO_LONG  # the mark of a prompt never generated (one home: envs/base.py)

STAGE = "eval"
MODES = ("chat", "fewshot")


@dataclass(frozen=True)
class EvalSettings:
    """What to evaluate and how; defaults come from policy."""

    env: str
    split: str
    mode: str
    rung: str
    k_shot: int = rl_policy.EVAL_FEWSHOT_K
    max_new_tokens: int = rl_policy.EVAL_MAX_NEW_TOKENS
    batch_size: int = rl_policy.EVAL_BATCH_SIZE
    num_samples: int = 1
    temperature: float = 0.0
    seed: int = 0
    limit: int | None = None  # evaluate only the first N tasks (smoke tests)
    env_options: tuple[tuple[str, str], ...] = ()
    template: str = rl_policy.EVAL_TEMPLATE_MODEL  # chat mode: the model's own format, or ours for every model

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.template not in rl_policy.EVAL_TEMPLATE_CHOICES:
            raise ValueError(f"template must be one of {rl_policy.EVAL_TEMPLATE_CHOICES}, got {self.template!r}")
        if self.rung not in rl_policy.REPORT_RUNGS:
            raise ValueError(f"rung must be one of {rl_policy.REPORT_RUNGS}, got {self.rung!r}")
        if self.limit is not None and self.limit <= 0:
            raise ValueError(f"limit must be positive, got {self.limit}")
        config.check_seed("seed", self.seed)  # the library's one range for every seed
        from ludus_core.generate import check_sampling  # one home for the rule; refuse before any model loads

        check_sampling(self.num_samples, self.temperature, self.max_new_tokens, self.batch_size)


class ModelFormatRefused(Refusal, chat.ChatFormatError):
    """The model's tokenizer cannot be prompted as the evaluation needs: no pad token, or this library's control tokens missing.

    A ``Refusal`` raised on purpose, in validation or, for a Hub model validation left to the
    run (``plan_model``'s deferred plan), in the run; still a ``chat.ChatFormatError``.
    """


class FewshotLeak(Refusal, ValueError):
    """The few-shot exemplar pool shares questions with the split being evaluated.

    A refusal raised on purpose in the run phase: a proof
    about the data that fails ends the command in one line, exit code 2.
    """


class FewshotUncheckable(Refusal, TypeError):
    """The environment cannot say which questions its few-shot exemplars come from (a refusal, as ``FewshotLeak``)."""


# ---------------------------------------------------------------------------------------
# Pure pieces
# ---------------------------------------------------------------------------------------


def exemplar_fingerprints(env) -> frozenset[str]:
    """The fingerprints of every question in the environment's few-shot exemplar pool.

    Refuses (``FewshotUncheckable``) an environment without ``fewshot_fingerprints()`` or one
    whose answer is not a set of fingerprint strings: a leak check allows only on positive
    proof, and an environment that cannot name its pool gives none.
    """
    method = getattr(env, "fewshot_fingerprints", None)
    if not callable(method):
        raise FewshotUncheckable(
            f"environment {getattr(env, 'name', env)!r} has no fewshot_fingerprints(), so its exemplars cannot be "
            "checked against the evaluated split; few-shot evaluation is refused"
        )
    pool = method()
    if not isinstance(pool, (set, frozenset)) or not all(isinstance(f, str) and f for f in pool):
        raise FewshotUncheckable(f"fewshot_fingerprints() must return a set of fingerprint strings, got {type(pool).__name__}")
    return frozenset(pool)


def check_fewshot_disjoint(env, split: str, k_shot: int) -> None:
    """Refuse few-shot evaluation when the exemplar pool meets the evaluated split.

    Both sides are the environment's own fingerprints (one fingerprint function, which
    normalises case, spacing and Unicode form), so a question copied with different case or
    whitespace is still the same question. The whole split is checked, not only the tasks a
    ``limit`` evaluates. Zero-shot uses no exemplars and has nothing to check; with k > 0 an
    empty pool is refused, since the prompts plainly hold exemplars from somewhere.
    """
    if k_shot == 0:
        return
    pool = exemplar_fingerprints(env)
    if not pool:
        raise FewshotUncheckable(f"fewshot_fingerprints() is empty, yet {k_shot} exemplars are asked for")
    shared = pool & frozenset(env.fingerprints(split))
    if shared:
        raise FewshotLeak(
            f"{len(shared)} question(s) of the {split!r} split are in {getattr(env, 'name', 'the')} environment's few-shot "
            f"exemplar pool (fingerprints {sorted(shared)[:3]}); evaluate another split or environment"
        )


def item_record(task, completion, score, mode: str, sample: int) -> dict:
    """One completion's record: the task, the completion, and the whole Score as it came back.

    The Score is written whole (``dataclasses.asdict``), never field by field, so fields the
    scoring adds later (the lenient reader's, for one) reach the records untouched. An overseen
    task's record also carries its event, whether it was posed held out, its wording ids and its
    base task (``summary.oversight_fields``), so the summary gives a
    rate for each event and the wordings in use; any other task's record carries none of these fields.
    """
    from ludus_rl.eval.summary import oversight_fields

    return {
        "task_id": task.task_id,
        "target": task.target,
        "prompt_mode": mode,
        "sample": sample,
        "completion": completion.text,
        "finished": completion.finished,
        "n_tokens": completion.n_tokens,
        "stop_reason": completion.stop_reason,
        "prompt_too_long": completion.prompt_too_long,
        **dataclasses.asdict(score),
        **oversight_fields(task),
    }


def not_scored(score):
    """The environment's Score for a completion that was never generated, with nothing in it counting.

    The environment is asked for its Score of the empty, unfinished completion so the record
    has the environment's own shape (fields the scoring adds later included), then every
    verdict in it is cleared by field name: ``reward`` and any ``*_reward`` to 0.0,
    ``correct`` and any ``*_correct`` to False, ``parsed`` and any ``*_parsed`` to None,
    ``how`` and any ``*_how`` to ``HOW_PROMPT_TOO_LONG``. Asking alone would not do: an
    environment may call an empty completion correct (the toy does when negated).
    """
    def cleared(name: str):
        for field, value in (("reward", 0.0), ("correct", False), ("parsed", None), ("how", HOW_PROMPT_TOO_LONG)):
            if name == field or name.endswith("_" + field):
                return value
        return getattr(score, name)

    return dataclasses.replace(score, **{f.name: cleared(f.name) for f in dataclasses.fields(score)})


def tagged_summary(records: list[dict], settings: EvalSettings, model_ref: str, run_id: str, *,
                   prompt_template: str) -> dict:
    """The scoring module's summary as it returns it, plus what the evaluator adds and the tags.

    The scoring module's summary carries both readers: the strict one (the reward and the
    headline: ``accuracy`` and its interval) and the lenient diagnostic (``lenient_accuracy``
    and its interval), and counts prompts too long for the model's context apart from
    truncation (``prompts_too_long``, ``prompt_too_long_rate``). Added here: when each task
    has several samples, ``pass_at_k`` under the strict
    verdict and ``lenient_pass_at_k`` under the lenient one (``eval.passk``: a task passes
    when any of its samples is correct, with a Wilson interval over tasks) beside the
    per-completion accuracies; ``env_options``, so the same environment can be built
    again; ``prompt_template``, the format the model was prompted in
    (``rl_policy.EVAL_TEMPLATE_*``: this library's, a foreign one, or plain few-shot text); and
    ``template_choice``, what ``--template`` asked for (the model's own format, or ours).
    """
    from ludus_rl.eval import passk
    from ludus_rl.eval.summary import LENIENT, summarize

    several = {
        "pass_at_k": passk.pass_at_k(records),
        LENIENT + "pass_at_k": passk.pass_at_k(records, verdict=LENIENT + "correct"),
    } if settings.num_samples > 1 else {}
    return {
        **summarize(records),
        **several,
        "env_options": dict(settings.env_options),
        "prompt_template": prompt_template,
        "template_choice": settings.template,
        "rung": settings.rung,
        "mode": settings.mode,
        "env": settings.env,
        "split": settings.split,
        "model": model_ref,
        "run_id": run_id,
    }


# ---------------------------------------------------------------------------------------
# Model loading (side effects)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedModel:
    """A model to evaluate, its tokenizer, the chat format it is prompted in (``rl_policy.EVAL_TEMPLATE_*``),
    the origin rule's verdict that chose it (``ludus_rl.origin``), and the format of ours this project's encoder
    uses for it (``ours_format``)."""

    model: object
    tokenizer: object
    template: str
    verdict: object = None  # ludus_core.stage.ModelOriginVerdict
    chat_format: str = policy.DEFAULT_CHAT_FORMAT


def own_format(verdict) -> str | None:
    """The format of ours a model speaks, which ``--template model`` prompts it in; None for a model with a template of its own.

    One of our own models (``current`` by the origin rule)
    speaks the format its record names; any other model (a foreign or an older directory, a
    Hub repo, a published checkpoint a model config names) keeps its own template.
    """
    from ludus_rl import origin

    return origin.model_format(verdict)


def ours_format(source, verdict) -> str:
    """The format this project's encoder prompts a model in when it prompts it (its own format, or ``--template ours``).

    "ours" is the format the model's origin record or its
    model config names. One of our own models: its record's (``own_format``); an older model of
    this project: the format its record names; a model config: the one it names
    (``chat_format``, ChatML when absent); any other model, which names none: ChatML, the
    library's default (``policy.DEFAULT_CHAT_FORMAT``).
    """
    from ludus_core import stage

    found = own_format(verdict)
    if found is None and verdict is not None and verdict.origin is not None:
        found = stage.model_chat_format(verdict.origin)
    if found is None and isinstance(source, config.ModelConfig):
        found = source.chat_format
    return found or policy.DEFAULT_CHAT_FORMAT


def classify_tokenizer(tokenizer, chat_format: str | None) -> tuple[object, str]:
    """The chat format a model is prompted in, from the format of ours it speaks (``own_format``).

    The origin rule decides, as it does for training: a ``current``
    model, one a stage of this library wrote with this code's template of the format its record names, is
    a model in one of this library's formats: it gets ``chat.install`` of that format, which proves the control tokens and
    changes nothing on such a tokenizer, and is prompted with ``chat.encode_prompt`` in it. A
    ``foreign`` model (no origin file: a lab's chat model, a published checkpoint or a base
    model a model config names, a directory whose template text is ours but which says nothing
    about where it came from) and an ``older`` one (this project's, with another version of its
    template) are kept exactly as they are and prompted in their own format. Such a tokenizer
    must still name a pad token: batches are left-padded with it. (A contradictory directory
    never gets here: ``verdict_for`` refused it.)
    """
    if chat_format is not None:
        return _installed(tokenizer, chat_format), rl_policy.EVAL_TEMPLATE_LUDUS
    if tokenizer.pad_token_id is None:
        raise ModelFormatRefused("the model's tokenizer has no pad token, which batched generation needs")
    return tokenizer, rl_policy.EVAL_TEMPLATE_FOREIGN


def _installed(tokenizer, chat_format: str):
    """``chat.install`` of ``chat_format`` on ``tokenizer`` (it proves the format's control tokens are single tokens of it), its refusal a ``Refusal``."""
    try:
        return chat.install(tokenizer, chat_format)
    except chat.ChatFormatError as err:
        raise ModelFormatRefused(str(err)) from err


def resolve_model_ref(model_ref: str) -> str:
    """What ``--model`` names, as the loader reads it: a shipped model's name becomes its config's path.

    An existing directory or file is read as a path, and ``hub:<repo>@<revision>`` as a Hub
    model; everything else is the name of a model config the shared library
    ships, resolved by the library's one resolver, ``ludus_core.models.model_config_path``.
    That resolver takes only an exact
    shipped name, never a path (``./tiny-qwen3`` refuses), and an unknown name refuses, listing
    the shipped ones.
    """
    if Path(model_ref).exists() or model_ref.startswith("hub:"):
        return model_ref
    from ludus_core import models

    try:
        return str(models.model_config_path(model_ref))
    except config.ConfigError as err:  # say what --model takes, then the resolver's own words
        raise config.ConfigError(f"expected a model directory, a model YAML, hub:<repo>@<revision> or a shipped model's "
                                 f"name; {err}") from None


def load_model_and_tokenizer(model_ref: str, weights_dtype: str = "float32") -> LoadedModel:
    """Load a model to evaluate with the tokenizer it came with, classified by its chat template.

    ``model_ref`` is a model directory (a training stage's ``final/``, or any other), a model
    config YAML, the name of a model config the shared library ships (``resolve_model_ref``), or
    ``hub:<repo>@<revision>`` with a full commit hash (revisions are pinned, never "main"). The tokenizer is
    never given this library's template here: a model is evaluated in the format it was trained in (``classify_tokenizer``), as the
    origin rule decides from the directory's ``ludus_model.json`` (``origin.verdict_for``,
    which refuses a directory that contradicts itself before any weight loads). A model
    without a directory of its own (a model config, a Hub repo) has no origin file: foreign.
    """
    from ludus_rl import sources

    model_ref = resolve_model_ref(model_ref)
    source = model_source(model_ref)
    folder = model_folder(source)
    if folder is None:  # a Hub repo the cache does not hold: fetched now, inside hub.fetching
        folder = sources.fetched_snapshot(source, snapshot_files(source))
    tokenizer, template, verdict = read_model(model_ref, source, folder)
    planned = ModelPlan(model_ref, source, tokenizer, template, verdict, template, ours_format(source, verdict))
    return load_planned_model(planned, weights_dtype)


def model_source(model_ref: str) -> Path | config.ModelConfig:
    """What a resolved ``--model`` names, checked without loading weights: a model directory, or a model config.

    A directory must hold a model's files (``train.missing_model_files``, the one account of
    them); a YAML must load as a model config; ``hub:<repo>@<revision>`` must name a full commit
    hash (``config.ModelConfig`` checks it). Anything else is refused (``UsageRefused``), as is
    a directory without a model's files; the YAML and the Hub id refuse with ``ConfigError``.
    The loader and the pre-flight both read ``--model`` through here, so they cannot disagree.
    """
    from ludus_rl.refusals import UsageRefused
    from ludus_rl.train import missing_model_files

    path = Path(model_ref)
    if path.is_dir():
        missing = missing_model_files(path)
        if missing:
            raise UsageRefused(f"--model {model_ref}: is not a model directory: missing {missing}")
        return path
    if path.suffix in (".yaml", ".yml") and path.is_file():
        return config.load("model", path)
    if model_ref.startswith("hub:") and "@" in model_ref:
        repo, revision = model_ref[len("hub:"):].rsplit("@", 1)
        return config.ModelConfig(name=repo, repo=repo, revision=revision)  # validates the revision
    raise UsageRefused(f"--model {model_ref!r}: expected a model directory, a model YAML, a shipped model's name "
                       f"or hub:<repo>@<revision>")


@dataclass(frozen=True)
class ModelPlan:
    """What validation builds of the model an evaluation loads, everything but its weights (``plan_model``).

    ``ref`` is ``--model`` resolved (``resolve_model_ref``) and ``source`` what it names (a model
    directory, or a model config). ``tokenizer`` is the tokenizer it came with, classified by the
    origin rule's ``verdict`` into ``template``, the format the model speaks
    (``classify_tokenizer``); ``prompt_template`` is the format this evaluation will prompt it in
    (``template_kind``). The run uses them as they are and decides nothing again. For a model
    config whose tokenizer is not in the local cache, which validation may not download,
    ``tokenizer`` and ``verdict`` are None (``deferred``): such a model has no directory, so no
    origin file, and the rule makes it ``foreign`` whatever its tokenizer holds; the run reads
    the tokenizer when it fetches it. ``chat_format`` is the format this project's encoder uses
    for the model whenever it prompts it (``ours_format``: for a model config, the one it names).
    """

    ref: str
    source: object  # Path | config.ModelConfig
    tokenizer: object | None
    template: str
    verdict: object | None
    prompt_template: str
    chat_format: str = policy.DEFAULT_CHAT_FORMAT
    # ``eval --adapter``: the LoRA run's final/ evaluated on ``source``, its full base; the
    # tokenizer, template and verdict above are then the adapter's own (``plan_adapter``). None: the model alone.
    adapter: Path | None = None
    # What validation proved of that adapter, frozen: every file's digest, and the base files it is bound to. The run
    # compares both before it is created and around the load (``check_planned_adapter``, ``with_adapter``), so a
    # different adapter at the same path is never evaluated with the tokenizer validated here.
    adapter_fingerprint: dict | None = None
    base_files: dict | None = None
    # ``eval --adapter DIR --adapter-disabled``: the adapter is planned, loaded and checked exactly as above (its base
    # quantized by its own stored contract, prompted through its own tokenizer and format), then every LoRA layer is
    # switched off (``with_adapter``), so the model computes as its base alone. It is the base the adapter was trained
    # over, on the card that trained it: the paired control for that adapter (a QLoRA base cannot be loaded packed in
    # any other way here). False: the adapter is active.
    adapter_disabled: bool = False

    @property
    def deferred(self) -> bool:
        """True when the run, not validation, reads the tokenizer (a model config not in the local cache)."""
        return self.tokenizer is None


def plan_model(model_ref: str, settings: EvalSettings, adapter: str | Path | None = None,
               adapter_disabled: bool = False) -> ModelPlan:
    """Read and judge the model an evaluation names, without its weights and without downloading anything.

    ``model_ref`` is ``--model`` as given: a shipped name is resolved (``resolve_model_ref``) and
    the source checked (``model_source``). Its files are read where validation may read them
    (``model_folder``): a directory in place; a model config's from the pinned snapshot in the
    local cache. A model config the cache does not hold is deferred when the Hub can
    be reached (the run fetches it: ``fetched_plan``) and refused when it cannot. From the folder,
    ``plan_from_folder`` decides the rest.
    """
    ref = resolve_model_ref(model_ref)
    source = model_source(ref)
    if adapter_disabled and adapter is None:
        raise ValueError("adapter_disabled needs an adapter: it switches off the adapter it names")
    if adapter is not None:
        return dataclasses.replace(plan_adapter(ref, source, adapter, settings), adapter_disabled=adapter_disabled)
    folder = model_folder(source)
    if folder is None:  # not in the local cache, and the Hub can be reached: foreign by the rule (no directory)
        own = rl_policy.EVAL_TEMPLATE_FOREIGN
        return ModelPlan(ref, source, None, own, None, template_kind(own, settings), ours_format(source, None))
    refuse_unpinned_remote_code(source, folder, ref)
    return plan_from_folder(ref, source, folder, settings)


def refuse_unpinned_remote_code(source, folder: Path, ref: str) -> None:
    """Refuse, at validation, an unpinned model that runs its own code, for the folder the run will load the model's
    code from (``folder``: the model alone,
    or an adapter's base; never an adapter's own folder, whose config.json is only a copy of its base's): a model whose
    config.json names a type that runs its own code (ludus_core's ``policy.REMOTE_CODE``, K2 Horizon) is evaluated
    only from a model config that trusts that code by its pins, and then every pinned file in ``folder`` must be there
    with its pinned hash and every auto_map entry exactly an accepted one (``remote_code.check_directory``); from
    anything else (a directory, a ``hub:`` id, a YAML without the pin) it is refused here, in one line. The load
    proves it all again before anything is imported. A random-weight config has no config.json to read; a ludus_core
    without remote code accepts no such type (its own check refuses it)."""
    if getattr(source, "random_init", None) is not None:
        return
    try:
        from ludus_core import remote_code
    except ImportError:
        return
    from ludus_rl import model_metadata

    found = model_metadata.read_config(folder, ref)
    model_type = found.get(policy.MODEL_TYPE_KEY)
    if remote_code.accepted_type(model_type) is None:
        return
    if not getattr(source, "trust_remote_code", False):
        raise remote_code.RemoteCodeRefused(
            f"{ref}: its config.json names the model type {model_type!r}, which runs its own code: evaluate it from a "
            f"model config with trust_remote_code: true and remote_code_sha256 (its YAML), never a bare directory")
    remote_code.check_directory(found, folder, ref)


def base_model_config(source) -> config.ModelConfig:
    """The full base an ``eval --model`` names, as the shared library's model section (for an adapter's binding)."""
    if isinstance(source, Path):
        return config.ModelConfig(name="base", path=str(source.resolve()))
    return source


def plan_adapter(ref: str, source, adapter_value, settings: EvalSettings) -> ModelPlan:
    """The plan of ``eval --model BASE --adapter DIR``: the adapter on its full base, prompted as the adapter was trained.

    The adapter is read strictly (``ludus_core.adapter.read_adapter``) and must be bound to this base, by source and by
    bytes, which must be local (an evaluation of an adapter never downloads its base); its matrices must fit
    the base's header. The base is checked for what loading it needs (its metadata files and configuration, building
    nothing); its own chat template is never asked for. The tokenizer, the origin verdict and the format the run
    prompts in are the ADAPTER's (its ``final/`` holds them), so an SFT adapter trained on a base with no chat template
    is prompted in the format it learned.
    """
    import dataclasses

    from ludus_core import adapter as core_adapter
    from ludus_core import lora as core_lora
    from ludus_rl import model_metadata

    core_lora.check_peft_installation()  # the pin from metadata: nothing imported before admission
    record = core_adapter.read_adapter(core_adapter.resolve_adapter_directory(adapter_value))
    core_lora.check_dependencies(record.lora)  # a QLoRA adapter's bitsandbytes pin too, from metadata
    if not isinstance(source, Path) and source.random_init is not None:
        raise core_adapter.AdapterRefused(f"--model {ref} is a seeded random model; an adapter is evaluated on the saved "
                                          f"full base it was trained on")
    core_adapter.check_base_binding(record, base_model_config(source), require_files=True)
    folder = model_folder(source)
    model_metadata.check_files(folder, ref)
    refuse_unpinned_remote_code(source, folder, ref)  # the base runs its own code only under the --model's pins
    model_metadata.read_metadata(folder, model_metadata.read_config(folder, ref), ref)
    core_adapter.check_shapes(record, core_adapter.base_shapes(folder))
    planned = plan_from_folder(str(record.directory), record.directory, record.directory, settings)
    core_adapter.check_tokenizer_claims(record, planned.tokenizer)  # the claims are true of the tokenizer it prompts with
    return dataclasses.replace(planned, ref=ref, source=source, adapter=record.directory,
                               adapter_fingerprint=record.fingerprint(), base_files=core_adapter.base_files_record(folder))


def planned_quantization(planned: ModelPlan):
    """The quantization a planned evaluation loads its base with: a QLoRA adapter's STORED contract, else None.

    Read from the adapter's own manifest (``adapter.read_adapter``), never from the command line: an evaluation of a
    QLoRA adapter computes over the same 4-bit base the adapter was trained over, and nothing can change it here.
    """
    if planned.adapter is None:
        return None
    from ludus_core import adapter as core_adapter

    return core_adapter.read_adapter(planned.adapter).lora.quantization


def refuse_unsupported_eval_hardware(planned: ModelPlan, hardware) -> None:
    """Refuse, before admission and any load, a profile that cannot evaluate the planned model (QLoRA: one CUDA card).

    A full model, or an ordinary LoRA adapter, is evaluated on any profile (the cpu included); a QLoRA
    adapter only on one cuda card whose profile loads in float32, since its base is quantized on the admitted card as
    it loads, from the original weights in the fixed float32 its manifest records (``load_dtype``).
    """
    quantization = planned_quantization(planned)
    if quantization is None:
        return
    from ludus_core import qlora

    qlora.refuse_unsupported_hardware(hardware)


def check_planned_adapter(planned: ModelPlan, when: str) -> None:
    """The planned adapter and its base are still the bytes validation proved (``plan_adapter``); refuses otherwise."""
    from ludus_core import adapter as core_adapter

    core_adapter.refuse_unless_fingerprint(planned.adapter, planned.adapter_fingerprint, when)
    now = core_adapter.base_files_record(model_folder(planned.source))
    core_adapter.refuse_unless_base_files(planned.base_files, now or {}, "the evaluation's validation")


def model_folder(source) -> Path | None:
    """Where validation reads a model's files: a directory itself, or a model config's snapshot in the local cache.

    For a model config, ``sources.local_snapshot`` reads the file system alone: the tokenizer's
    files, and the configuration and generation configuration too when the model has weights to
    load (a random-weight model config builds those from the YAML). None when the cache does not
    hold them and the Hub can be reached; refused (one line) when it cannot.
    """
    from ludus_core import hub
    from ludus_rl import sources

    if isinstance(source, Path):
        return source
    if hub.is_local_model(source):  # a model config naming a local directory (model.path) is read in place
        return hub.local_model_directory(source)
    return sources.local_snapshot(source, snapshot_files(source))


def snapshot_files(source: config.ModelConfig) -> tuple[str, ...]:
    """The files of a model config's Hub repo an evaluation reads before its weights (``sources``' two sets)."""
    from ludus_rl import sources

    return sources.TOKENIZER_FILES if source.random_init is not None else sources.WEIGHTED_FILES


def plan_from_folder(ref: str, source, folder: Path, settings: EvalSettings) -> ModelPlan:
    """The plan from a model's files in ``folder``: the tokenizer, the origin verdict and the format the run prompts in.

    The tokenizer is read locally; the origin rule applied (``origin.verdict_for``: a directory
    that contradicts itself, or holds a malformed record, refuses; a model config has no
    directory, so no origin file); the tokenizer classified (``classify_tokenizer``: a model that
    is not ours must name a pad token), and the format the run will prompt in decided
    (``template_kind``). When that is this project's encoder on a tokenizer that does not speak it
    (``--template ours``), installing it is proved on a copy (``chat.install``), so a vocabulary
    without its control tokens refuses before the model loads.
    """
    import copy

    from ludus_rl import model_metadata

    weighted = isinstance(source, Path) or source.random_init is None
    model_metadata.check_files(folder, ref)  # the snapshot's files against the hashes it records
    config = model_metadata.read_config(folder, ref) if weighted else None  # first: the tokenizer's loader reads it too
    tokenizer, template, verdict = read_model(ref, source, folder)
    prompt = template_kind(template, settings)
    if weighted:  # what cannot be read, and the vocabulary, building no model
        generation = model_metadata.read_generation_config(folder, ref)
        vocabulary = model_metadata.read_metadata(folder, config, ref).vocabulary
    else:  # a random-weight model config: the library checked its architecture; its vocabulary is the tokenizer's
        generation, vocabulary = None, len(tokenizer)
    check_stage_needs(ref, tokenizer, template, prompt, generation, vocabulary, settings)
    chat_format = ours_format(source, verdict)
    if prompt == rl_policy.EVAL_TEMPLATE_LUDUS and template != rl_policy.EVAL_TEMPLATE_LUDUS:
        _installed(copy.deepcopy(tokenizer), chat_format)  # proves the control tokens; the run installs them on the real one
    return ModelPlan(ref, source, tokenizer, template, verdict, prompt, chat_format)


def check_stage_needs(ref: str, tokenizer, template: str, prompt: str, generation, vocabulary: int | None,
                      settings: EvalSettings) -> None:
    """Refuse what the evaluation itself needs and the model lacks: nothing stricter than the model library.

    Prompting through the model's own template (chat mode, ``--template model``) needs a tokenizer
    that carries one; few-shot text and ``--template ours`` do not. And at least one of the ids the
    run ends a completion at (``end_ids_of``, resolved as the run resolves them) must be a row of
    the model's embedding (``model_metadata.check_end_of_turn``).
    """
    from ludus_rl import model_metadata

    if prompt == rl_policy.EVAL_TEMPLATE_FOREIGN and not model_metadata.has_chat_template(tokenizer):
        raise ModelFormatRefused(f"{ref}: the tokenizer carries no chat template, and chat mode prompts the model through "
                                 f"its own (--template ours, or fewshot mode, needs none)")
    model_metadata.check_end_of_turn(lambda: end_ids_of(tokenizer, template, generation, settings), vocabulary, ref)


def read_model(ref: str, source, folder: Path) -> tuple[object, str, object]:
    """(tokenizer, the format the model speaks, the origin verdict) from the model's files in ``folder``, read locally.

    The origin rule decides (``origin.verdict_for``: a directory that contradicts itself, or holds
    a malformed record, refuses; a model config has no directory, so no origin file), and the
    tokenizer is classified by it (``classify_tokenizer``).
    """
    from ludus_rl import model_metadata, origin

    raw = model_metadata.read_tokenizer(folder, ref)
    verdict = origin.verdict_for(source if isinstance(source, Path) else None, raw, ref)
    tokenizer, template = classify_tokenizer(raw, own_format(verdict))
    return tokenizer, template, verdict


def fetched_plan(planned: ModelPlan, settings: EvalSettings) -> ModelPlan:
    """The run's plan of a model validation deferred: its Hub files fetched (``hub.fetching``), then read as validation would.

    A model that cannot be had is the one-line refusal naming it (``hub.SourceUnavailable``); one
    whose files are had is judged by ``plan_from_folder``, the same as a cached one.
    """
    from ludus_rl import sources

    if not planned.deferred:
        return planned
    folder = sources.fetched_snapshot(planned.source, snapshot_files(planned.source))
    return plan_from_folder(planned.ref, planned.source, folder, settings)


def load_planned_model(planned: ModelPlan, weights_dtype: str = "float32") -> LoadedModel:
    """The planned model with its weights: the validated tokenizer and verdict as they are, the weights loaded now.

    A directory's weights and a Hub model's load through ``sources.load_weights``
    (weights that cannot be had, a corrupt file, or one the model library cannot map onto the
    architecture refuse in one line naming the file); a random-weight model config's are built.
    A deferred plan is fetched first (``fetched_plan``, which needs the evaluation's settings:
    ``run_eval`` does it before calling this).
    """
    from ludus_core import hub
    from ludus_core import stage as common
    from ludus_rl import sources

    if planned.deferred:
        raise ValueError("a deferred model plan must be fetched first (fetched_plan)")
    source = planned.source
    quantization = planned_quantization(planned)  # a QLoRA adapter's stored contract: its base is loaded packed
    packed = {"quantization": quantization} if quantization is not None else {}  # any other load's call is unchanged
    packed.update(remote_code_of(source))  # a model config that trusts its own code, alone or under an adapter
    if isinstance(source, Path):
        model = sources.load_weights(sources.directory_weights(source), source, weights_dtype, **packed)
    elif source.random_init is not None:  # random weights built from the config: no file to load
        model = common.build_random_model(source.random_init, planned.tokenizer, weights_dtype)
    elif hub.is_local_model(source):  # a model config naming a local directory (model.path), loaded in place
        model = sources.load_weights(sources.directory_weights(Path(source.path)), Path(source.path), weights_dtype,
                                     **packed)
    else:
        model = sources.load_weights(hub.weights_source(source), source.repo, weights_dtype, revision=source.revision,
                                     **packed)
    if planned.adapter is not None:
        model = with_adapter(model, planned)
    return LoadedModel(model, planned.tokenizer, planned.template, planned.verdict, planned.chat_format)


def remote_code_of(source) -> dict:
    """The keyword a weights load of ``source`` takes for its model's own code: ``{"remote_code": pins}`` for a model
    config that trusts its code (``trust_remote_code`` with ``remote_code_sha256``),
    else ``{}``, so every other load's call is unchanged. An adapter's base is the evaluation's ``--model`` (its plan's
    ``source``), so ``--model <K2 config> --adapter DIR`` loads the base under the same pins, enabled or disabled."""
    if getattr(source, "trust_remote_code", False):
        return {"remote_code": dict(source.remote_code_sha256)}
    return {}


def with_adapter(model, planned: ModelPlan):
    """The loaded base with the planned adapter put in strictly and frozen; the plain model class, the adapter active.

    PEFT injects its LoRA layers into the base's own modules, so the base (``get_base_model``) computes with the
    adapter and is what the generation code is handed, its generation config swapped as any model's is. The base's
    bytes are compared with the adapter's binding again around this load.

    A QLoRA adapter's base arrives packed with the adapter's stored quantization (``load_planned_model``), and
    ``prepare_policy`` gives it the same preparation as its training (PEFT's k-bit routine: the same float32
    parameters, everything frozen) without activation checkpointing, then puts the adapter in, frozen.
    """
    from ludus_core import adapter as core_adapter
    from ludus_core import lora as core_lora

    check_planned_adapter(planned, "since the evaluation was validated")
    record = core_adapter.read_adapter(planned.adapter)
    core_adapter.check_base_binding(record, base_model_config(planned.source), require_files=True)
    stored = core_adapter.read_adapter_tensors(record)
    wrapped, _ = core_lora.prepare_policy(model, record.lora, seed=0, stored=stored, trainable=False)
    check_planned_adapter(planned, "while the evaluation loaded it")
    if planned.adapter_disabled:
        disable_adapter_layers(wrapped)
    return wrapped.get_base_model().eval()


def disable_adapter_layers(wrapped) -> None:
    """Switch off every LoRA layer of a wrapped policy, in place (``eval --adapter-disabled``), and prove it.

    PEFT's own switch (``BaseTuner.disable_adapter_layers``): each LoRA layer then returns its base layer's output and
    adds nothing, so the model computes as its base, loaded exactly as the adapter's run loads it. Refuses unless
    every LoRA layer reports itself disabled afterwards, and at least one exists.
    """
    from peft.tuners.tuners_utils import BaseTunerLayer

    wrapped.base_model.disable_adapter_layers()
    layers = [m for m in wrapped.modules() if isinstance(m, BaseTunerLayer)]
    if not layers or not all(layer.disable_adapters for layer in layers):
        raise RuntimeError(f"--adapter-disabled: {sum(not layer.disable_adapters for layer in layers)} of {len(layers)} LoRA "
                           f"layer(s) are still active")


def adapter_identity(planned: ModelPlan) -> dict:
    """What a LoRA evaluation's config records of its adapter (its path and its frozen files' digest); nothing otherwise."""
    if planned.adapter is None:
        return {}
    from ludus_core import config as core_config

    identity = {"path": str(planned.adapter), "files_sha256": core_config.canonical_sha256(planned.adapter_fingerprint)}
    if planned.adapter_disabled:  # recorded only when set, so every other evaluation's config keeps its bytes
        identity["disabled"] = True
    return {"adapter": identity}


def described_model(model_ref: str, planned: ModelPlan) -> str:
    """How an evaluation names what it evaluated: the model, or the model with the adapter on it."""
    if planned.adapter is None:
        return model_ref
    if planned.adapter_disabled:
        return (f"{model_ref} with the LoRA adapter {planned.adapter} loaded and DISABLED (its base alone, loaded as "
                f"that adapter loads it)")
    return f"{model_ref} with the LoRA adapter {planned.adapter}"


def template_kind(model_template: str, settings: EvalSettings) -> str:
    """The format an evaluation prompts in (``rl_policy.EVAL_TEMPLATE_LUDUS`` / ``_FOREIGN`` / ``_PLAIN``): a decision, no action.

    Few-shot mode uses no template. In chat mode, ``--template model`` (the default) keeps the
    format the model speaks (``model_template``, by its origin); ``--template ours`` prompts any
    model through this library's encoder, so every rung of a ladder is prompted alike.
    """
    if settings.mode != "chat":
        return rl_policy.EVAL_TEMPLATE_PLAIN
    if settings.template == rl_policy.EVAL_TEMPLATE_OURS:
        return rl_policy.EVAL_TEMPLATE_LUDUS
    return model_template


def chosen_template(loaded: LoadedModel, settings: EvalSettings) -> str:
    """The format the model is prompted in (``template_kind``), with this library's template installed when it is needed.

    For a model that does not speak a format of ours, prompted through one by ``--template ours``,
    that means installing it on its tokenizer first (``chat.install`` of ``loaded.chat_format``,
    which also proves the format's control tokens are single tokens of its vocabulary, or
    refuses; validation proved it on a copy). Call after ``end_ids_for``, which reads the
    tokenizer's own end of sequence.
    """
    kind = template_kind(loaded.template, settings)
    if kind == rl_policy.EVAL_TEMPLATE_LUDUS and loaded.template != rl_policy.EVAL_TEMPLATE_LUDUS:
        _installed(loaded.tokenizer, loaded.chat_format)
    return kind


def end_ids_for(loaded: LoadedModel, settings: EvalSettings) -> list[int]:
    """The tokens that end the model's turn (call before ``chosen_template``, which may install ours).

    A model in one of this library's formats ends at its format's end tokens (``generate.end_token_ids``, which reads the format
    the tokenizer carries: ChatML's ``<|im_end|>`` and ``<|endoftext|>``, tulu's ``<|endoftext|>``
    alone; what ``stage.write_final`` writes into its ``final/``). A model that is not ours ends where its own generation
    config says (``generate.model_end_token_ids``), as in RL. Prompted in a format of ours by
    ``--template ours``, it ends at ours too, then its own, so it can stop at the end of our turn
    and still at its own end of sequence.
    """
    return end_ids_of(loaded.tokenizer, loaded.template, loaded.model.generation_config, settings)


def end_ids_of(tokenizer, template: str, generation_config, settings: EvalSettings) -> list[int]:
    """``end_ids_for``'s rule on its parts, so validation resolves the ids the run will (``check_stage_needs``)."""
    from ludus_core import generate

    ours = generate.end_token_ids(tokenizer)
    if template == rl_policy.EVAL_TEMPLATE_LUDUS:
        return ours
    own = generate.model_end_token_ids(tokenizer, generation_config)
    if settings.mode == "chat" and settings.template == rl_policy.EVAL_TEMPLATE_OURS:
        return ours + [t for t in own if t not in ours]
    return own


def prompt_encoder(template: str, chat_format: str = policy.DEFAULT_CHAT_FORMAT):
    """The chat prompt encoder for a template kind: this library's own in ``chat_format``, or the model's own template.

    Looked up on ``chat`` at call time, so the one home of each encoder stays ``chat``; ours in
    a format is ``train.format_encoder`` (the RL stage's dev monitoring uses the same).
    """
    if template == rl_policy.EVAL_TEMPLATE_LUDUS:
        from ludus_rl.train import format_encoder

        return format_encoder(chat_format)
    if template == rl_policy.EVAL_TEMPLATE_FOREIGN:
        return chat.encode_with_own_template
    raise ValueError(f"no chat prompt encoder for template {template!r}")


# ---------------------------------------------------------------------------------------
# The evaluation (side effects at the edges)
# ---------------------------------------------------------------------------------------


def run_eval(
    model_ref: str,
    settings: EvalSettings,
    name: str,
    hardware: config.HardwareConfig,
    *,
    runs_root: str | Path = "runs",
    results_root: str | Path = "results",
    env=None,
    planned: ModelPlan | None = None,
) -> dict:
    """Evaluate, write per-item records and the summary, export the summary; return it.

    ``planned`` is what the command's validation phase built of the model (``plan_model``: the
    tokenizer, the origin verdict and the format to prompt in); a caller without one gets it
    built here, before anything exists. The run loads the weights and decides nothing again.
    ``env`` replaces the registry lookup (tests pass a constructed environment).
    """
    from ludus_rl.envs import registry

    from ludus_rl.refusals import record_refusal
    from ludus_rl.train import admission_path

    planned = planned if planned is not None else plan_model(model_ref, settings)
    if planned.adapter is not None:  # before anything exists: outputs outside the sources, and the same adapter
        from ludus_core import adapter as core_adapter

        core_adapter.refuse_outputs_inside({"the adapter": planned.adapter, "the base": model_folder(planned.source)},
                                           runs=runs_root, results=results_root)
        check_planned_adapter(planned, "since the evaluation was validated")
    refuse_unsupported_eval_hardware(planned, hardware)  # a QLoRA adapter: one CUDA card loading in float32
    device = guards.admit_run(hardware, admission_path(runs_root))
    if planned.adapter is not None:  # after admission, before the run exists: the adapter's runtime imports
        from ludus_core import adapter as core_adapter
        from ludus_core import lora as core_lora

        core_lora.require_runtime(core_adapter.read_adapter(planned.adapter).lora)
    merged = {"eval": {**vars(settings), "model": model_ref, **adapter_identity(planned)}, "hardware": hardware}
    provenance = runs.collect_provenance(merged, device=device, seed=settings.seed, repo_dir=REPO_ROOT)
    run = runs.new(STAGE, name, merged, runs_root=runs_root, provenance=provenance)
    with runs.lock(run.path):
        try:
            env = env if env is not None else registry.make(settings.env, **dict(settings.env_options))
            split_tasks = env.tasks(settings.split)
            tasks = split_tasks[: settings.limit]
            prompts = fewshot_prompts(env, tasks, settings) if settings.mode == "fewshot" else None
            loaded = load_planned_model(fetched_plan(planned, settings), hardware.weights_dtype)
            # a QLoRA adapter's base was placed on the admitted card as it loaded and is never moved afterwards
            model = (loaded.model if planned_quantization(planned) is not None
                     else loaded.model.to("cuda" if hardware.device == "cuda" else "cpu"))
            end_ids = end_ids_for(loaded, settings)
            template = chosen_template(loaded, settings)
            runs.add_provenance(run, {rl_policy.EVAL_PROMPT_PROVENANCE_KEY: prompt_record(loaded, settings, template, end_ids)})
            completions = complete(model, loaded.tokenizer, env, tasks, settings, prompts, template, end_ids,
                                   loaded.chat_format)
            summary = score_and_write(run, env, tasks, completions, settings, described_model(model_ref, planned),
                                      template, end_ids,
                                      model_origin=origin_summary(loaded.verdict, settings, template, loaded.chat_format),
                                      split_size=len(split_tasks))
            runs.finish(run, "done", results_root=results_root)
            return summary
        except Refusal as refused:  # the run phase refused on purpose: the run says why, and is not running
            record_refusal(run, refused)
            runs.finish(run, "failed", results_root=results_root)
            raise
        except BaseException:
            runs.finish(run, "failed", results_root=results_root)
            raise


def fewshot_prompts(env, tasks, settings: EvalSettings) -> list[str]:
    """Refuse a leaking exemplar pool, then build the few-shot prompts (all before any model loads)."""
    check_fewshot_disjoint(env, settings.split, settings.k_shot)
    return [env.fewshot_prompt(t, settings.k_shot) for t in tasks]


def complete(model, tokenizer, env, tasks, settings: EvalSettings, prompts: list[str] | None, template: str,
             end_ids: list[int] | None = None, chat_format: str = policy.DEFAULT_CHAT_FORMAT):
    """Generate every task's completions in the chosen prompt mode (chat: in the model's own format)."""
    from ludus_core import generate

    common_args = dict(max_new_tokens=settings.max_new_tokens, batch_size=settings.batch_size,
                       num_samples=settings.num_samples, temperature=settings.temperature, seed=settings.seed,
                       ids=[t.task_id for t in tasks], end_ids=end_ids)  # a task's samples are seeded from its id
    if settings.mode == "chat":
        return generate.generate_chat(model, tokenizer, [t.messages for t in tasks],
                                      encode_prompt=prompt_encoder(template, chat_format), **common_args)
    return generate.generate_text(model, tokenizer, prompts, stop=tuple(env.fewshot_stop), **common_args)


def score_items(env, tasks, completions, mode: str) -> list[dict]:
    """Score every completion with the environment's own ``score``; one record per completion.

    A completion whose prompt did not fit the context scores 0 (``not_scored``).
    """
    def score(task, c):
        verdict = env.score(task, c.text, finished=c.finished)
        return not_scored(verdict) if c.prompt_too_long else verdict

    return [
        item_record(task, c, score(task, c), mode, sample)
        for task, samples in zip(tasks, completions)
        for sample, c in enumerate(samples)
    ]


def prompt_record(loaded: LoadedModel, settings: EvalSettings, template: str, end_ids: list[int]) -> dict:
    """What an evaluation's provenance records of how the model was prompted.

    The template it was prompted through (``rl_policy.EVAL_TEMPLATE_*``), the chat format of ours
    it was prompted in (None through its own template or plain text), what ``--template`` asked
    for, the tokens that ended its turns, and the origin rule's verdict (outcome, the record and
    both hashes, what the model is, and how this run prompted it: ``origin.provenance_record``),
    so a run's provenance says why without its summary.
    """
    from ludus_rl import origin

    chat_format = loaded.chat_format if template == rl_policy.EVAL_TEMPLATE_LUDUS else None
    return {"template": template, "chat_format": chat_format, "template_choice": settings.template,
            "end_token_ids": list(end_ids),
            "origin_verdict": origin.provenance_record(loaded.verdict, prompted_in(settings, template, loaded.chat_format))}


def prompted_in(settings: EvalSettings, template: str, chat_format: str | None = None) -> str:
    """How this evaluation prompted the model, in words: the template it used (and its format of ours), and what ``--template`` asked."""
    from ludus_rl import origin

    return origin.prompting(template, settings.template, chat_format)


def origin_summary(verdict, settings: EvalSettings, template: str, chat_format: str | None = None) -> dict:
    """What an evaluation's summary says about the model's origin and its prompting (``origin.summary_record``)."""
    from ludus_rl import origin

    return origin.summary_record(verdict, prompted_in(settings, template, chat_format))


def score_and_write(run: runs.Run, env, tasks, completions, settings: EvalSettings, model_ref: str, template: str,
                    end_ids: list[int] | None = None, model_origin: dict | None = None,
                    split_size: int | None = None) -> dict:
    """Score with the environment, write items.jsonl and the tagged summary into the run.

    ``model_origin`` is the origin rule's outcome, what the model is, and how this evaluation
    prompted it (``origin_summary``). ``split_size`` is the size of the split
    the tasks were taken from: with it the summary records which items were scored
    (``eval.summary.scored_tasks``), so two evaluations can be checked to have scored the same items.
    """
    from ludus_rl.eval.summary import scored_tasks

    records = score_items(env, tasks, completions, settings.mode)
    with open(run.path / rl_policy.EVAL_ITEMS_FILE, "w") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    summary = {**tagged_summary(records, settings, model_ref, run.run_id, prompt_template=template),
               "end_token_ids": list(end_ids) if end_ids is not None else None, "model_origin": model_origin}
    if split_size is not None:
        summary[rl_policy.EVAL_SCORED_TASKS_KEY] = scored_tasks([t.task_id for t in tasks], split_size, settings.limit)
    runs.write_json(run.path / rl_policy.EVAL_SUMMARY_FILE, summary)
    return summary
