"""What a LoRA recipe adds around the SFT stage; a recipe without ``sft.lora`` never comes here.

The stage stays one stage: the same data, Trainer, checkpoints, stamps, stop and resume. A recipe with an ``sft.lora``
section (``ludus_core.config.LoraConfig``) trains ordinary LoRA on its full base instead of every weight, through the
shared library's LoRA work (``ludus_core.lora``, ``ludus_core.adapter``), and this module is the SFT side's glue:

* ``with_adapter``: ``--adapter DIR`` fills the recipe's ``lora.init_adapter`` (a LoRA recipe only, never beside a
  different value in the YAML, never on ``--resume``, which the command refuses by its usual rule).
* ``preflight``: what validation and the run check before anything exists: the optional dependency, a saved base (not
  a seeded random model), the input adapter (read strictly, its hyperparameters the recipe's, bound to this base by
  source and bytes, trained in this run's chat format with this tokenizer), its matrices against the base's header,
  and the conservative adapter count the disk plan is checked with.
* ``prepare``: after the base's weights load, the policy is wrapped (seeded from the recipe's training seed, the input
  adapter's tensors put in strictly), made adapter-only on every save, bound to its base, and proved
  (``lora.lora_record``) before any Trainer or optimizer exists. Around it, the input adapter must still be the bytes
  the run froze before loading (``adapter_before``; compared before its tensors are read and again after they are
  in), and the base's files must still be the bytes read before loading (``base_before``) and the ones the input
  adapter is bound to. A Hub base not cached before loading is bound to the files the run just fetched.
* ``record`` / ``refuse_if_base_changed``: the run's ``sft.lora`` provenance (the proof, the base's source and files,
  the input adapter), written once, and compared again by a resume before anything in the run is touched; a run whose
  recorded base is not available locally refuses to resume until the pinned base is cached again.

The template rule is the SFT pipeline's own: an input adapter must carry this run's chat format and tokenizer
fingerprint (``check_template``); retargeting a trained adapter to another format is refused. The way round it is to
merge the adapter into its base and start a new run from the merged model, with a merge command this snapshot leaves out.

Dependencies come in two phases: ``preflight`` checks the exact pins
from metadata alone (``ludus_core.lora.check_dependencies``) and imports nothing, so validation before admission can
never initialize CUDA; ``require_runtime``, after admission and before the run's output exists, imports them.

QLoRA (``sft.lora.quantization``) is the same glue with the shared library's quantization
(``ludus_core.qlora``) at four points: ``refuse_unsupported_qlora`` (one CUDA card, a profile loading in float32, an
original saved base) before admission, at a start and at every resume; ``preflight`` adds the backend's release and a
base directory that is not already quantized, read from metadata only; the weights load through ``sources.load_weights`` with the section's
quantization; and ``prepare`` checks the base's files again for a quantization of their own once a Hub base is cached,
then prepares and proves the packed base (PEFT's k-bit routine, activation checkpointing as the profile asks) before
the wrap. An input adapter continues only over the same quantization (``adapter.check_hyperparameters``). A QLoRA
adapter is never merged.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path

from ludus_core import adapter, chat, disk, hub, runs
from ludus_core import policy as core_policy
from ludus_core.config import LoraConfig
from ludus_core.phases import Refusal
from ludus_sft import policy


class LoraUsageRefused(Refusal, ValueError):
    """A LoRA option used where it means nothing: ``--adapter`` without a LoRA recipe, or beside a different YAML value."""


@dataclass(frozen=True)
class LoraPreflight:
    """What ``preflight`` proved: the input adapter (or None) and the adapter count from the base's header (or None)."""

    record: adapter.AdapterRecord | None
    count: disk.ParameterCount | None


def lora_of(sections) -> LoraConfig | None:
    """The recipe's LoRA section, or None for a full-parameter recipe."""
    return sections.sft.lora


def quantization_of(sections):
    """The recipe's QLoRA request (``sft.lora.quantization``), or None (full-parameter or ordinary LoRA)."""
    lora = lora_of(sections)
    return None if lora is None else lora.quantization


def require_runtime(sections) -> None:
    """After admission, before the run's output exists: import a LoRA recipe's dependencies (PEFT; bitsandbytes for
    QLoRA), so a broken install refuses before a run directory is created; nothing for a full-parameter recipe."""
    lora = lora_of(sections)
    if lora is None:
        return
    from ludus_core import lora as core_lora

    core_lora.require_runtime(lora)


def refuse_unsupported_qlora(sections) -> None:
    """A QLoRA recipe's hardware and starting model, from the configuration alone (one CUDA card, a profile loading the
    original weights in float32, a saved full base).

    Nothing for any other recipe. Called before admission at a start and at a resume, whose profile may change
    (a resume may run on other cards): a QLoRA run continues on one card too.
    """
    q = quantization_of(sections)
    if q is None:
        return
    from ludus_core import qlora

    qlora.refuse_unsupported_hardware(sections.hardware)
    qlora.refuse_unsupported_source(sections.model)


def with_adapter(sections, value):
    """The sections with ``--adapter DIR`` as the recipe's ``lora.init_adapter``; unchanged when the flag is absent."""
    if value is None:
        return sections
    lora = lora_of(sections)
    if lora is None:
        raise LoraUsageRefused("--adapter continues a LoRA adapter, and the recipe has no sft.lora section: use a recipe "
                               "with a lora section (configs/recipes/)")
    directory = str(adapter.resolve_adapter_directory(value))
    if lora.init_adapter is not None and lora.init_adapter != directory:
        raise LoraUsageRefused(f"--adapter {directory} and the recipe's sft.lora.init_adapter {lora.init_adapter} name "
                               f"different adapters; give one")
    sft = dataclasses.replace(sections.sft, lora=dataclasses.replace(lora, init_adapter=directory))
    return dataclasses.replace(sections, sft=sft)


def input_adapter(sections) -> Path | None:
    """The input adapter's directory, or None (a fresh adapter, or a full-parameter recipe)."""
    lora = lora_of(sections)
    return None if lora is None or lora.init_adapter is None else Path(lora.init_adapter)


def refuse_outputs_inside(sections, **roots) -> None:
    """No output or cache root inside the input adapter or a cached Hub base (a local base is ``local_source``'s check)."""
    lora = lora_of(sections)
    if lora is None:
        return
    sources = {"the input adapter": input_adapter(sections)}
    if not hub.is_local_model(sections.model):
        sources["the base's cached snapshot"] = adapter.base_directory(sections.model)
    adapter.refuse_outputs_inside(sources, **roots)


def check_template(record: adapter.AdapterRecord, model, tokenizer) -> None:
    """An input adapter was trained in this run's chat format with this run's tokenizer; refuses retargeting it."""
    if record.chat_format != model.chat_format:
        trained = record.chat_format or "its native template"
        raise adapter.AdapterRefused(f"the adapter at {record.directory} was trained in {trained}, and this run trains "
                                     f"in the {model.chat_format} chat format: an adapter is not retargeted to another "
                                     f"format")
    if tokenizer is not None and chat.tokenizer_fingerprint(tokenizer, model.chat_format) != record.manifest["tokenizer_sha256"]:
        raise adapter.AdapterRefused(f"the adapter at {record.directory} was trained with another tokenizer than this "
                                     f"run's (its fingerprint differs): an adapter continues with the tokenizer it "
                                     f"learned")


def preflight(sections, tokenizer=None) -> LoraPreflight:
    """Everything a LoRA recipe needs proved before a run exists (the module docstring); reads files, builds nothing."""
    from ludus_core import lora as core_lora
    from ludus_core import publish

    lora = lora_of(sections)
    core_lora.check_dependencies(lora)  # exact pins from metadata only: nothing imported before admission
    publish.require_platform()  # final/ is published by a no-replace rename: refuse now, not after training
    if lora.quantization is not None:  # QLoRA: metadata and configuration only, nothing that could initialize CUDA
        from ludus_core import qlora

        qlora.preflight(lora.quantization, sections.hardware, sections.model, adapter.base_directory(sections.model))
    adapter.base_source(sections.model)  # a seeded random model is refused: LoRA adapts saved weights
    record = None
    if lora.init_adapter is not None:
        record = adapter.read_adapter(lora.init_adapter)
        adapter.check_tokenizer_claims(record, adapter.saved_tokenizer(record))  # its claims are true of its tokenizer
        adapter.check_hyperparameters(record, lora)
        adapter.check_base_binding(record, sections.model)
        check_template(record, sections.model, tokenizer)
    directory = adapter.base_directory(sections.model)
    shapes = adapter.base_shapes(directory) if directory is not None else None
    if record is not None:
        adapter.check_shapes(record, shapes)
    count = disk.lora_count_from_shapes(shapes, lora) if shapes is not None else None
    return LoraPreflight(record, count)


def base_files_now(sections) -> dict | None:
    """The base's ``config.json`` and weights digests as they are locally now, or None when not all are local."""
    directory = adapter.base_directory(sections.model)
    return adapter.base_files_record(directory) if directory is not None else None


def adapter_fingerprint(sections) -> dict | None:
    """The input adapter's bytes as a run freezes them (every file, the manifest included), or None without one."""
    directory = input_adapter(sections)
    if directory is None:
        return None
    return adapter.read_adapter(directory).fingerprint()


@dataclass(frozen=True)
class PreparedPolicy:
    """The LoRA policy ``prepare`` built, with its proof and the base's files as loaded."""

    model: object
    resolved: tuple[str, ...]
    proof: dict
    base_files: dict | None


def prepare(model, sections, tokenizer, *, adapter_before: dict | None = None,
            base_before: dict | None = None) -> PreparedPolicy:
    """Wrap the loaded base as the recipe's LoRA policy and prove it, before any Trainer or optimizer exists.

    ``adapter_before`` is the input adapter's fingerprint the run froze before loading (its recorded
    ``sft.inputs.adapter_files``); the adapter must still be those bytes before its tensors are read and after they are
    in, so an adapter replaced while the base loaded is refused, never trained. ``base_before`` is the base's files read
    before loading (None for a Hub base the run is fetching now: it is bound to the files just fetched).
    """
    from ludus_core import lora as core_lora

    lora = lora_of(sections)
    record = None
    if lora.init_adapter is not None:
        if adapter_before is None:
            raise adapter.AdapterRefused("a run from an input adapter needs the adapter's bytes frozen before loading")
        adapter.refuse_unless_fingerprint(Path(lora.init_adapter), adapter_before, "while the base loaded")
        record = adapter.read_adapter(lora.init_adapter)
        adapter.check_tokenizer_claims(record, adapter.saved_tokenizer(record))
        adapter.check_hyperparameters(record, lora)
        check_template(record, sections.model, tokenizer)
    base_files = base_files_now(sections)
    if base_before is not None and base_files != base_before:  # the bytes that loaded are the ones read before loading
        adapter.refuse_unless_base_files(base_before, base_files or {}, "this run, before loading,")
    if lora.quantization is not None:  # a Hub base fetched by this run is checked now: never an already quantized one
        from ludus_core import qlora

        qlora.refuse_prequantized_config(adapter.base_directory(sections.model))
    if record is not None:  # the base just loaded is the one the adapter was trained on, by source and bytes
        adapter.check_base_binding(record, sections.model)
        adapter.refuse_unless_base_files(record.base_files, base_files or {}, record.directory)
    stored = adapter.read_adapter_tensors(record) if record is not None else None
    policy_model, resolved = core_lora.prepare_policy(model, lora, seed=sections.sft.train.seed, stored=stored,
                                                      activation_checkpointing=sections.hardware.gradient_checkpointing)
    if record is not None:  # and after its tensors are in: still the frozen bytes
        adapter.refuse_unless_fingerprint(record.directory, adapter_before, "while its tensors were loaded")
    adapter.bind_base(policy_model, adapter.base_source(sections.model))
    adapter.adapter_only_saves(policy_model)
    proof = core_lora.lora_record(policy_model, lora, resolved=resolved)
    return PreparedPolicy(policy_model, resolved, proof, base_files)


def frozen_adapter(run_dir: Path, sections) -> dict | None:
    """The input adapter's fingerprint the run froze (``sft.inputs.adapter_files``), or None without an input adapter.

    Read from the run's own record, never taken again from the directory: what is compared later is what was frozen.
    """
    if input_adapter(sections) is None:
        return None
    from ludus_sft import train as sft_train

    start = sft_train.read_run_record(Path(run_dir)).get("sft")
    inputs = start.get("inputs") if isinstance(start, dict) else None
    frozen = inputs.get(policy.SFT_ADAPTER_FILES_KEY) if isinstance(inputs, dict) else None
    if not isinstance(frozen, dict):
        raise runs.RunError(f"{Path(run_dir) / 'provenance.json'} has no record of its input adapter's files; cannot "
                            f"prove the run trains the adapter it froze, so refusing")
    return frozen


def record(prepared: PreparedPolicy, sections) -> dict:
    """The run's ``sft.lora`` provenance: the proof, the base's source and files, and the input adapter."""
    directory = input_adapter(sections)
    manifest = None if directory is None else (directory / core_policy.ADAPTER_MANIFEST_FILE)
    return {
        **prepared.proof,
        "base": {"source": adapter.base_source(sections.model), "files": prepared.base_files},
        "input_adapter": None if directory is None else {
            "path": str(directory), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
    }


def recorded(run_dir: Path) -> dict | None:
    """The ``sft.lora`` record a run wrote, or None (a run whose weights never loaded, or a full-parameter run)."""
    from ludus_sft import train as sft_train

    start = sft_train.read_run_record(Path(run_dir)).get("sft")
    entry = start.get(policy.SFT_LORA_KEY) if isinstance(start, dict) else None
    return entry if isinstance(entry, dict) else None


def refuse_if_base_changed(run_dir: Path, sections, current: dict | None = None) -> None:
    """Refuse to continue a LoRA run whose base files are not the bytes it recorded; reads only.

    ``current`` is the base's files as just loaded (the run's own check around loading); without it the base's files
    are read locally when they are there (a resume's check before anything in the run is touched). A run that
    recorded none (its weights never loaded) has nothing to compare yet and records them when they load.
    """
    if lora_of(sections) is None:
        return
    entry = recorded(run_dir)
    files = None if entry is None else (entry.get("base") or {}).get("files")
    if not files:
        return
    if current is None:
        current = base_files_now(sections)
        if current is None:  # never resumed against a base it cannot compare: before anything in the run is touched
            raise runs.RunError(f"refusing to continue {Path(run_dir).name}: it recorded its base's files, and the base "
                                f"{adapter.describe_source(adapter.base_source(sections.model))} is not complete in "
                                f"the local cache; cache that pinned base again (the run compares its bytes before it "
                                f"resumes) and retry")
    if current != files:
        moved = sorted(name for name in set(files) | set(current) if files.get(name) != current.get(name))
        raise runs.RunError(f"refusing to continue {Path(run_dir).name}: its base's files changed since the run "
                            f"recorded them ({', '.join(moved[:4])}); a LoRA run trains on the exact base it started on")
