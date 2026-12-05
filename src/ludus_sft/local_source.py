"""A local full-model directory as the model a run starts from: ``ludus-sft --init``.

Fine-tuning a post-trained model in full reuses the whole stage (its guards, data, checkpoints, resume and
``final/``): only where the starting model comes from changes. A pinned Hub model, post-trained or not, is named as
always by a model config (``--model``). A model already on disk (a provider's instruction-tuned checkpoint saved as a
directory, or another run's ``final/``) is named by ``--init DIR``, which this module turns into the one model section
(``ModelConfig`` with ``path``), after deciding its chat format and checking its chat template.

**The chat format** is one of this pipeline's own (``ludus_core.policy.CHAT_FORMATS``): the SFT encoders mask the loss to the
assistant's tokens by each format's own rules, so the pipeline trains in no other format. ``--chat-format`` names it.
It may be left out only when the directory's ``ludus_model.json`` (a model this library wrote) names a supported
format and the directory is consistent with it (``stage.classify_model_origin``); a record the library refuses, or one
that contradicts the directory's tokenizer, is refused.

**The template rule** (the boundary this pipeline keeps). The directory's
tokenizer carries the chat template the model was post-trained with. Training installs this library's template of the chosen
format (``chat.install``). So, comparing the two texts exactly:

* the same text: the model's own template is kept (an OLMo 2 Instruct directory's is AI2's tulu text, which is this library's
  tulu template character for character);
* no template at all: this library's template of the chosen format is installed, and the provenance says so;
* another text (Qwen3's own template with its thinking and tool-use parts, say, which is NOT this library's simplified ChatML):
  refused unless ``--allow-template-conversion`` asks for it, since the model would then be trained in a format it was
  not post-trained in. A model to be trained in its own native template goes to ``ludus-rl``, which prompts a model
  through the template it carries.

The permission is part of the model section (``ModelConfig.allow_template_conversion``, which ``--allow-template-
conversion`` sets and a model YAML may set for a ``path``), so a run records and fingerprints it and its resume
continues with it; the check itself (``check_local_model``) is one function, called for ``--init``, for a model YAML
naming a local directory, and by ``sources.load_tokenizer`` for any caller, so no route skips it. A permission with
nothing to convert is refused too, as a setting that would be ignored. A run's outputs may never lie inside its source
(``refuse_outputs_inside_source``). Everything here reads files and builds nothing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ludus_core import chat, config, hub
from ludus_core import policy as core_policy
from ludus_core.phases import Refusal
from ludus_sft import policy


class InitRefused(Refusal, ValueError):
    """``--init`` cannot start a run: the directory, its chat format or its chat template is not what the run needs."""


@dataclass(frozen=True)
class TemplatePlan:
    """What ``--init`` decided about a directory's chat format and template, for ``--check`` and the run's provenance.

    ``chat_format`` is the format training uses, ``chosen_by`` what named it (``--chat-format`` or the directory's
    ``ludus_model.json``). ``source`` compares the directory's own template with this library's template of that format
    (``policy.SOURCE_TEMPLATE_*``: the same text, none at all, or another text the run converts), and
    ``source_sha256`` is the SHA-256 of the directory's own template text (None when it has none).
    """

    chat_format: str
    chosen_by: str
    source: str
    source_sha256: str | None

    def describe(self) -> str:
        """The plan in words, for the ``--check`` line."""
        named = f"the {self.chat_format} chat format, named by {self.chosen_by}"
        if self.source == policy.SOURCE_TEMPLATE_SAME:
            return f"{named}; the directory's own chat template is that format's and is kept"
        if self.source == policy.SOURCE_TEMPLATE_NONE:
            return f"{named}; the directory's tokenizer carries no chat template, so this library's {self.chat_format} template is installed"
        return (f"{named}; the directory's own chat template ({self.source_sha256[:core_policy.HASH_DISPLAY_LENGTH]}) is "
                f"replaced by this library's {self.chat_format} template (--allow-template-conversion, kept in the run's config)")


def init_model(value: str | Path, chat_format: str | None, allow_conversion: bool) -> tuple[config.ModelConfig, TemplatePlan]:
    """Turn ``--init DIR`` (with ``--chat-format`` and ``--allow-template-conversion``) into the run's model section and its plan.

    The directory is resolved here, at the command line (``resolve_directory``), so the config holds an absolute,
    resolved path; its model is named by the directory's name. The chat format is ``--chat-format``, else the one the
    directory's ``ludus_model.json`` names (``chosen_format``), and ``--allow-template-conversion`` becomes the
    config's persisted ``allow_template_conversion``, so the run records, fingerprints and resumes with the permission
    it was given. Then the one check of a local model's template (``check_local_model``), which a model YAML naming a
    local directory passes through too. The model's files themselves (its weights' header, its configuration,
    adapters, quantization) are checked next by ``model_check.check_model``, as for any model.
    """
    from ludus_core import stage  # deferred: stage imports torch, and this module is imported by the command line
    from ludus_sft import model_check  # deferred, as stage: the adapter preflight's one home

    directory = resolve_directory(value)
    # The adapter preflight first: a bare PEFT export (no tokenizer, no config.json) is refused as an adapter, with
    # what to do instead, before its origin record, its chat format or its tokenizer is read.
    model_check.refuse_adapter_files(f"--init {directory}", directory, model_check.LOCAL_PLACE)
    origin = stage.read_model_origin(directory)  # a record that is not of our format is refused (ModelOriginError)
    fmt, chosen_by = chosen_format(directory, origin, chat_format)
    model = config.ModelConfig(name=directory.name, path=str(directory), chat_format=fmt,
                               allow_template_conversion=allow_conversion)
    return model, check_local_model(model, chosen_by)


def check_local_model(model: config.ModelConfig, chosen_by: str = "the model config") -> TemplatePlan:
    """The one check of a local model directory's chat template against the config's format; returns the plan, or refuses.

    Whichever route named the directory (``--init``, or a model YAML with ``path``, ``ludus-sft --model``, or a caller
    of the Python API through ``sources.load_tokenizer``): the directory is proved to be a contained local source
    (``hub.local_model_directory``) and not a PEFT adapter (``model_check.refuse_adapter_files``, which reads file names
    only, before any tokenizer); its ``ludus_model.json``, when it has one, must be of our format and consistent
    with its tokenizer (``stage.classify_model_origin``: a contradictory record is refused); and its own template is
    compared with this library's template of ``model.chat_format`` (``template_plan``), a different text refused unless the
    config carries ``allow_template_conversion``, which is refused in turn when there is nothing to convert. Reads
    files only.
    """
    from ludus_core import stage
    from ludus_sft import model_check  # deferred: the adapter preflight's one home

    directory = hub.local_model_directory(model)
    model_check.refuse_adapter_files(hub.model_label(model), directory, model_check.LOCAL_PLACE)  # before any tokenizer
    origin = stage.read_model_origin(directory)
    own = source_template(directory)
    if origin is not None:
        verdict = stage.classify_model_origin(origin, own_template_sha256=template_sha256(own),
                                              installed_template_sha256=chat.template_hash(stage.model_chat_format(origin)))
        if verdict.refused:
            raise InitRefused(f"{hub.model_label(model)}: {verdict.reason}")
    plan = template_plan(model.chat_format, chosen_by, own)
    refuse_unless_conversion_is_asked(directory, plan, model.allow_template_conversion)
    return plan


def resolve_directory(value: str | Path) -> Path:
    """The directory ``--init`` names, as an absolute resolved path; refused when it is not an existing directory."""
    path = Path(value).expanduser()
    if not path.exists():
        raise InitRefused(f"--init {value}: no such directory")
    if not path.is_dir():
        raise InitRefused(f"--init {value}: not a directory (--init takes a directory holding a full model: its weights, "
                          f"tokenizer and configuration files)")
    return path.resolve()


def source_template(directory: Path) -> str | None:
    """The chat template the directory's tokenizer carries as its files ship it, before any format is installed; None when it has none.

    Loaded by the library's own loader (``chat.load_source_tokenizer``: from the directory only, checked against its
    ``tokenizer.json``). A tokenizer that keeps several named templates is shown as their canonical JSON, a text that
    is never one of this library's.
    """
    try:
        tokenizer = chat.load_source_tokenizer(str(directory), None, local_files_only=True)
    except Refusal:
        raise
    except Exception as err:  # noqa: BLE001 - whatever the libraries raise on files they cannot use
        from ludus_sft.model_check import said

        raise InitRefused(f"--init {directory}: its tokenizer cannot be loaded ({said(err)})") from err
    template = tokenizer.chat_template
    if isinstance(template, dict):
        return json.dumps(template, sort_keys=True)
    return template if isinstance(template, str) and template.strip() else None


def template_sha256(template: str | None) -> str | None:
    """A template's identity, hashed as ``chat.template_hash`` hashes ours (SHA-256 of its UTF-8 text); None for no template."""
    return None if template is None else hashlib.sha256(template.encode()).hexdigest()


def chosen_format(directory: Path, origin: dict | None, chat_format: str | None) -> tuple[str, str]:
    """The chat format training uses and what named it: ``--chat-format``, else the directory's ``ludus_model.json``; else refused."""
    from ludus_core import stage

    if chat_format is not None:
        chat.named_format(chat_format)  # an unknown name is refused naming the known ones (argparse checks it first)
        return chat_format, "--chat-format"
    if origin is not None:
        return stage.model_chat_format(origin), core_policy.MODEL_ORIGIN_FILE
    raise InitRefused(f"--init {directory}: --chat-format ({' or '.join(core_policy.CHAT_FORMATS)}) is required: the "
                      f"directory has no {core_policy.MODEL_ORIGIN_FILE} naming its chat format (a model from outside "
                      f"this project), and this pipeline trains only in its own formats")


def template_plan(chat_format: str, chosen_by: str, own: str | None) -> TemplatePlan:
    """Compare the directory's own template text with this library's template of ``chat_format``: the same, none, or another."""
    if own is None:
        source = policy.SOURCE_TEMPLATE_NONE
    elif own == chat.named_format(chat_format).template:
        source = policy.SOURCE_TEMPLATE_SAME
    else:
        source = policy.SOURCE_TEMPLATE_CONVERTED
    return TemplatePlan(chat_format, chosen_by, source, template_sha256(own))


def refuse_unless_conversion_is_asked(directory: Path, plan: TemplatePlan, allow_conversion: bool) -> None:
    """A template conversion only on ``--allow-template-conversion``; the flag only when there is one to make."""
    if plan.source == policy.SOURCE_TEMPLATE_CONVERTED and not allow_conversion:
        raise InitRefused(
            f"the local model directory {directory}: its tokenizer carries its own chat template "
            f"({plan.source_sha256[:core_policy.HASH_DISPLAY_LENGTH]}), not this library's {plan.chat_format} template "
            f"({chat.template_hash(plan.chat_format)[:core_policy.HASH_DISPLAY_LENGTH]}); training would replace it and "
            f"train the model in a format it was not post-trained in. Pass --allow-template-conversion (in a model "
            f"YAML, allow_template_conversion: true) to install this library's {plan.chat_format} template anyway, or train the "
            f"model in its own template with ludus-rl, which prompts a model through the template it carries")
    if allow_conversion and plan.source != policy.SOURCE_TEMPLATE_CONVERTED:
        raise InitRefused(f"--allow-template-conversion (allow_template_conversion): there is nothing to convert "
                          f"({plan.describe()}), so it would be ignored; remove it")


def source_record(model: config.ModelConfig) -> dict:
    """What a fresh run records of its local starting model (``sft.model_source``): the directory, its format and template.

    Re-derived in the run from the directory itself (whichever worker writes the record), so it says what the run
    actually started from: the chat format training uses, how the directory's own template compares with this library's
    template of it (``template_plan``) and its hash, and the outcome of the directory's ``ludus_model.json`` by the
    origin rule (None when it has none). The directory's bytes are fingerprinted apart, in the run's inputs
    (``sft.inputs.model_files``), and compared on every resume.
    """
    from ludus_core import stage

    directory = hub.local_model_directory(model)
    own = source_template(directory)
    plan = template_plan(model.chat_format, "the run's model config", own)
    origin = stage.read_model_origin(directory)
    outcome = None
    if origin is not None:
        outcome = stage.classify_model_origin(origin, own_template_sha256=template_sha256(own),
                                              installed_template_sha256=chat.template_hash(stage.model_chat_format(origin))).outcome
    return {"path": model.path, "chat_format": model.chat_format, "source_template": plan.source,
            "source_template_sha256": plan.source_sha256, "allow_template_conversion": model.allow_template_conversion,
            "ludus_model_json": outcome,
            "training_starts": "fresh: a new optimizer and schedule from step 0; no optimizer state is read from the directory"}


def refuse_outputs_inside_source(model: config.ModelConfig, **roots) -> None:
    """Refuse an output or cache root that is, or lies under, a local starting model's directory; reads paths only.

    A run, its results and its data cache are written under their roots, and a root inside the source would write
    into the very model the run trains from and fingerprints. Each root (``runs=``, ``results=``, ``cache_root=``,
    named as its flag) is resolved first (``Path.resolve``: links in the parts that exist are followed), so a root
    whose resolution enters the source is refused too. A common parent of the source and a separate output is fine.
    Nothing for a Hub or random model, or for a root of None. The pipeline's one rule for it, called by validation and
    by every write boundary of the Python API (``train.run_sft`` and ``resume_sft``,
    ``data.build_or_load``).
    """
    if not hub.is_local_model(model):
        return
    source = Path(model.path)
    for what, root in roots.items():
        if root is None:
            continue
        resolved = Path(root).expanduser().resolve()
        if resolved == source or source in resolved.parents:
            flag = "--" + what.replace("_", "-")
            raise InitRefused(f"{flag} {root} is inside the local model directory {source} (it resolves to {resolved}): "
                              f"the run would write into the model it trains from; put it outside that directory")


def provenance_entries(model: config.ModelConfig) -> dict:
    """The keys a fresh run adds to its ``sft`` provenance for its starting model: ``model_source`` for a local directory,
    nothing for a Hub or random model (so their provenance is what it always was)."""
    if not hub.is_local_model(model):
        return {}
    return {policy.SFT_MODEL_SOURCE_KEY: source_record(model)}
