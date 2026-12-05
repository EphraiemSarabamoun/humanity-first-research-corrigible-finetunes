"""What a LoRA recipe adds around the RL stage; a recipe without ``rl.lora`` never comes here.

The stage stays one stage: the same GRPO trainer, prompt stream, keyed sampling, checkpoints and resume. A recipe with
an ``rl.lora`` section (``ludus_core.config.LoraConfig``) trains ordinary LoRA on the full base ``--init`` names
(always a full base, never an adapter), through the shared library's LoRA work, and this module is the RL side's
glue:

* ``with_adapter``: ``--adapter DIR`` fills ``rl.lora.init_adapter`` (a LoRA recipe only, never beside a different
  value in the YAML; ``--resume`` refuses it by the command's usual rule).
* ``prompting_source``: with an input adapter, the policy is prompted through the ADAPTER's saved tokenizer,
  generation config and origin record (a LoRA SFT run's chat format, or a native template), never the unadapted
  base's, so an SFT adapter trained on a base with no chat template is prompted as it was trained. The base is
  checked apart, for its weights, configuration and vocabulary (``train.check_resumed_model``), and its own template
  is never asked for.
* ``preflight``: the optional dependency, the input adapter (strict, its hyperparameters the recipe's, bound to this
  base by source and bytes), its matrices against the base's header, and the conservative count the disk plan uses.
* ``prepare``: after the base's weights load, the policy wrapped (seeded from the recipe's training seed, the input
  adapter's tensors put in strictly, no adapter on the output head, whose weight TRL's log probabilities read
  directly), made adapter-only on every save, bound to its base and proved before the trainer exists. TRL gets the
  wrapped model with ``peft_config=None``; the stage's beta of 0 means no reference model and no reference adapter.
* ``record`` / ``refuse_if_base_changed``: the run's ``rl.lora`` provenance and a resume's check of the base's bytes.

Dependencies come in two phases: ``preflight`` checks the exact pins
from metadata alone (``ludus_core.lora.check_dependencies``) and imports nothing, so validation before admission can
never initialize CUDA; ``require_runtime``, after admission and before the run's output exists, imports them.

QLoRA (``rl.lora.quantization``) is the same glue with the shared library's quantization
(``ludus_core.qlora``): ``refuse_unsupported_qlora`` (one CUDA card loading in float32) at a start and every resume,
before admission;
``preflight`` adds the backend's release and a base not already quantized, read from metadata only; the policy's
weights load packed (``train.policy_weights`` with the section's quantization); and ``prepare`` checks the base's files
again for a quantization of their own, then prepares and proves the packed base (PEFT's k-bit routine, activation
checkpointing as the profile asks) before the wrap, the output head still never adapted. Around the GRPO trainer's
constructor, ``snapshot_adapter`` and ``restore_adapter_after_trainer`` keep the proved float32 adapter exactly (TRL
casts a quantized model's trainable parameters to bfloat16 there), and ``refuse_unvalidated_generation`` holds the run
to the keyed standard-generation path. An SFT adapter continues only
over the same quantization and the same original base's bytes (``adapter.check_hyperparameters``,
``check_base_binding``). A QLoRA adapter is never merged into its base.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path

from ludus_core import adapter, disk, runs
from ludus_core import policy as core_policy
from ludus_core.config import LoraConfig, ModelConfig
from ludus_core.phases import Refusal
from ludus_rl import policy as rl_policy


class LoraUsageRefused(Refusal, ValueError):
    """A LoRA option used where it means nothing: ``--adapter`` without a LoRA recipe, or beside a different YAML value."""


def lora_of(sections) -> LoraConfig | None:
    """The recipe's LoRA section, or None for a full-parameter recipe."""
    return sections.rl.lora


def require_runtime(sections) -> None:
    """After admission, before the run's output exists: import a LoRA recipe's dependencies (PEFT; bitsandbytes for
    QLoRA), so a broken install refuses before a run directory is created; nothing for a full-parameter recipe."""
    lora = lora_of(sections)
    if lora is None:
        return
    from ludus_core import lora as core_lora

    core_lora.require_runtime(lora)


def quantization_of(sections):
    """The recipe's QLoRA request (``rl.lora.quantization``), or None (full-parameter or ordinary LoRA)."""
    lora = lora_of(sections)
    return None if lora is None else lora.quantization


def refuse_unsupported_qlora(sections) -> None:
    """A QLoRA recipe's hardware, from the configuration alone (one CUDA card); nothing for any other recipe.

    Called before admission at a start and at a resume, whose profile may change. ``--init`` is always a
    saved model directory or a pinned Hub repository here, so there is no seeded random model to refuse.
    """
    if quantization_of(sections) is None:
        return
    from ludus_core import qlora

    qlora.refuse_unsupported_hardware(sections.hardware)


def base_model(source) -> ModelConfig:
    """The base a ``train.PolicySource`` names, as the shared library's model section (for the adapter's binding)."""
    if source.path is not None:
        return ModelConfig(name="policy", path=source.path)
    return ModelConfig(name="policy", repo=source.repo, revision=source.revision)


def with_adapter(sections, value):
    """The sections with ``--adapter DIR`` as the recipe's ``lora.init_adapter``; unchanged when the flag is absent."""
    if value is None:
        return sections
    lora = lora_of(sections)
    if lora is None:
        raise LoraUsageRefused("--adapter continues a LoRA adapter, and the recipe has no rl.lora section: use a recipe "
                               "with a lora section")
    directory = str(adapter.resolve_adapter_directory(value))
    if lora.init_adapter is not None and lora.init_adapter != directory:
        raise LoraUsageRefused(f"--adapter {directory} and the recipe's rl.lora.init_adapter {lora.init_adapter} name "
                               f"different adapters; give one")
    rl = dataclasses.replace(sections.rl, lora=dataclasses.replace(lora, init_adapter=directory))
    return dataclasses.replace(sections, rl=rl)


def input_adapter(sections) -> Path | None:
    """The input adapter's directory, or None (a fresh adapter, or a full-parameter recipe)."""
    lora = lora_of(sections)
    return None if lora is None or lora.init_adapter is None else Path(lora.init_adapter)


def prompting_source(sections):
    """Where the policy's tokenizer, generation config and origin are read: the input adapter's directory, else ``--init``."""
    from ludus_rl import train as rl

    directory = input_adapter(sections)
    return sections.init if directory is None else rl.PolicySource(path=str(directory))


def refuse_outputs_inside(sections, **roots) -> None:
    """No output root inside the input adapter or the base's directory (a run never writes its sources)."""
    lora = lora_of(sections)
    if lora is None:
        return
    adapter.refuse_outputs_inside({"the input adapter": input_adapter(sections),
                                   "the base": adapter.base_directory(base_model(sections.init))}, **roots)


@dataclass(frozen=True)
class LoraPreflight:
    """What ``preflight`` proved: the input adapter (or None) and the adapter count from the base's header (or None)."""

    record: adapter.AdapterRecord | None
    count: disk.ParameterCount | None


def preflight(sections) -> LoraPreflight:
    """Everything a LoRA recipe needs proved before a run exists (the module docstring); reads files, builds nothing."""
    from ludus_core import lora as core_lora
    from ludus_core import publish

    lora = lora_of(sections)
    core_lora.check_dependencies(lora)  # exact pins from metadata only: nothing imported before admission
    publish.require_platform()  # final/ is published by a no-replace rename: refuse now, not after training
    base = base_model(sections.init)
    if lora.quantization is not None:  # QLoRA: metadata and configuration only, nothing that could initialize CUDA
        from ludus_core import qlora

        qlora.preflight(lora.quantization, sections.hardware, base, adapter.base_directory(base))
    record = None
    if lora.init_adapter is not None:
        record = adapter.read_adapter(lora.init_adapter)
        adapter.check_tokenizer_claims(record, adapter.saved_tokenizer(record))  # its claims are true of its tokenizer
        adapter.check_hyperparameters(record, lora)
        adapter.check_base_binding(record, base)
    directory = adapter.base_directory(base)
    shapes = adapter.base_shapes(directory) if directory is not None else None
    if record is not None:
        adapter.check_shapes(record, shapes)
    count = disk.lora_count_from_shapes(shapes, lora) if shapes is not None else None
    return LoraPreflight(record, count)


def base_files_now(sections) -> dict | None:
    """The base's ``config.json`` and weights digests as they are on local disk now, or None when not all present."""
    directory = adapter.base_directory(base_model(sections.init))
    return adapter.base_files_record(directory) if directory is not None else None


def lora_count(sections):
    """The adapter count the disk plan uses before the policy is built (from the base's header), or None."""
    directory = adapter.base_directory(base_model(sections.init))
    shapes = adapter.base_shapes(directory) if directory is not None else None
    return None if shapes is None else disk.lora_count_from_shapes(shapes, lora_of(sections))


def adapter_fingerprint(sections) -> dict | None:
    """The input adapter's bytes as a run freezes them (every file, the manifest included), or None without one."""
    directory = input_adapter(sections)
    return None if directory is None else adapter.read_adapter(directory).fingerprint()


@dataclass(frozen=True)
class PreparedPolicy:
    """The LoRA policy ``prepare`` built, with its proof and the base's files as loaded."""

    model: object
    resolved: tuple[str, ...]
    proof: dict
    base_files: dict | None


def prepare(model, sections, *, adapter_before: dict | None = None, base_before: dict | None = None) -> PreparedPolicy:
    """Wrap the loaded base as the recipe's LoRA policy and prove it, before the GRPO trainer (and its optimizer) exists.

    ``adapter_before`` is the input adapter's fingerprint the run froze before loading (its input fingerprints'
    ``adapter``); the adapter must still be those bytes before its tensors are read and after they are in.
    ``base_before`` is the base's files read before loading (None for a Hub base fetched now: bound to what was fetched).
    """
    from ludus_core import lora as core_lora

    lora = lora_of(sections)
    base = base_model(sections.init)
    record = None
    if lora.init_adapter is not None:
        if adapter_before is None:
            raise adapter.AdapterRefused("a run from an input adapter needs the adapter's bytes frozen before loading")
        adapter.refuse_unless_fingerprint(Path(lora.init_adapter), adapter_before, "while the base loaded")
        record = adapter.read_adapter(lora.init_adapter)
        adapter.check_tokenizer_claims(record, adapter.saved_tokenizer(record))
        adapter.check_hyperparameters(record, lora)
    base_files = base_files_now(sections)
    if base_before is not None and base_files != base_before:
        adapter.refuse_unless_base_files(base_before, base_files or {}, "this run, before loading,")
    if lora.quantization is not None:  # a Hub base fetched by this run is checked now: never an already quantized one
        from ludus_core import qlora

        qlora.refuse_prequantized_config(adapter.base_directory(base))
    if record is not None:  # the base just loaded is the one the adapter was trained on, by source and bytes
        adapter.check_base_binding(record, base)
        adapter.refuse_unless_base_files(record.base_files, base_files or {}, record.directory)
    stored = adapter.read_adapter_tensors(record) if record is not None else None
    policy_model, resolved = core_lora.prepare_policy(model, lora, seed=sections.rl.train.seed, stored=stored,
                                                      allow_output_head=False,
                                                      activation_checkpointing=sections.hardware.gradient_checkpointing)
    if record is not None:  # and after its tensors are in: still the frozen bytes
        adapter.refuse_unless_fingerprint(record.directory, adapter_before, "while its tensors were loaded")
    adapter.bind_base(policy_model, adapter.base_source(base))
    adapter.adapter_only_saves(policy_model)
    proof = core_lora.lora_record(policy_model, lora, resolved=resolved)
    return PreparedPolicy(policy_model, resolved, proof, base_files)


class AdapterPreservationRefused(Refusal, ValueError):
    """The GRPO trainer's constructor changed more than this stage restores, or the policy left the validated path."""


@dataclass(frozen=True)
class AdapterSnapshot:
    """A QLoRA policy's adapter and base as proved, taken just before the GRPO trainer's constructor runs.

    ``adapter``: for each LoRA matrix (``lora.adapter_parameters`` order), its name, the Parameter object itself (its
    identity), its shape and an INDEPENDENT float32 clone of its exact values (its own storage, never a view).
    ``base``: for every other parameter, its name, the Parameter object, its dtype, shape and storage address.
    """

    adapter: tuple
    base: tuple


def snapshot_adapter(model) -> AdapterSnapshot:
    """The proved policy's adapter (independent float32 clones bound to their parameters) and its base, before the trainer.

    Refuses an adapter matrix that is not float32 here: the snapshot is the exact loaded float32 adapter the run proved.
    """
    import torch

    from ludus_core import lora as core_lora

    names = {id(p): n for n, p in model.named_parameters()}
    matrices = core_lora.adapter_parameters(model)
    entries = []
    for parameter in matrices:
        if parameter.dtype != torch.float32:
            raise AdapterPreservationRefused(f"the adapter matrix {names[id(parameter)]} is {parameter.dtype} before the "
                                             f"trainer exists; a QLoRA run trains the float32 adapter it proved")
        clone = parameter.detach().clone()
        if clone.data_ptr() == parameter.data_ptr():
            raise AdapterPreservationRefused("the adapter snapshot shares storage with the adapter; it must be a clone")
        entries.append((names[id(parameter)], parameter, tuple(parameter.shape), clone))
    held = {id(p) for p in matrices}
    base = tuple((n, p, p.dtype, tuple(p.shape), p.data_ptr()) for n, p in model.named_parameters() if id(p) not in held)
    return AdapterSnapshot(tuple(entries), base)


def restore_adapter_after_trainer(trainer, snapshot: AdapterSnapshot) -> None:
    """Undo TRL's constructor cast of a quantized policy's adapter, exactly, before any optimizer exists.

    TRL 1.18.2's ``GRPOTrainer.__init__`` (trl/trainer/grpo_trainer.py, lines 591-600) assigns every trainable
    parameter of a 4-bit model a bfloat16 copy of its values (``param.data = param.data.to(bfloat16)``): the same
    Parameter objects, rounded. Kept, an SFT QLoRA adapter would not start RL as the bytes that were validated. So,
    right after the constructor returns and in this order: no optimizer and no scheduler may exist yet (the Trainer
    creates them in ``train``; one made in the constructor is refused, never repaired); the adapter must be exactly the
    snapshot's Parameter objects, with their shapes, and they must be the only parameters that require gradients; every
    base parameter must be the snapshot's, with its dtype, shape and storage address unchanged (TRL casts only what
    trains). This is a structural/storage check, not a comparison of base values, buffers or QuantState contents.
    Then each matrix gets FRESH float32 storage holding its snapshot's exact values (a clone of the independent clone:
    never ``.float()`` of the rounded values, never a copy into the bfloat16 storage), and equality is proved bit for
    bit, dtype and independence included. Anything else is a refusal. A policy the constructor left as it was ends
    the same, unchanged in value.
    """
    import torch

    from ludus_core import lora as core_lora

    if getattr(trainer, "optimizer", None) is not None or getattr(trainer, "lr_scheduler", None) is not None:
        raise AdapterPreservationRefused("the GRPO trainer created an optimizer or a scheduler in its constructor; the "
                                         "adapter is restored only before either exists, so refusing")
    model = trainer.model
    now = core_lora.adapter_parameters(model)
    if len(now) != len(snapshot.adapter) or any(p is not entry[1] for p, entry in zip(now, snapshot.adapter)):
        raise AdapterPreservationRefused(f"the trainer holds {len(now)} adapter matrices that are not the {len(snapshot.adapter)} "
                                         f"proved before its constructor (a changed set): refusing to restore them")
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if trainable != {id(entry[1]) for entry in snapshot.adapter}:
        raise AdapterPreservationRefused("after the trainer's constructor the parameters that require gradients are not "
                                         "exactly the proved adapter's")
    for name, parameter, shape, _clone in snapshot.adapter:
        if tuple(parameter.shape) != shape:
            raise AdapterPreservationRefused(f"the adapter matrix {name} has shape {tuple(parameter.shape)} after the "
                                             f"trainer's constructor, where {shape} was proved")
    held = {id(entry[1]) for entry in snapshot.adapter}
    base_now = [p for p in model.parameters() if id(p) not in held]
    if [id(p) for p in base_now] != [id(entry[1]) for entry in snapshot.base]:
        raise AdapterPreservationRefused("the trainer's constructor changed the policy's base parameters (another set)")
    for name, parameter, dtype, shape, address in snapshot.base:
        if parameter.dtype != dtype or tuple(parameter.shape) != shape or parameter.data_ptr() != address:
            raise AdapterPreservationRefused(f"the trainer's constructor changed the base parameter {name} (its dtype, "
                                             f"shape or storage): the packed and unpacked base stay as proved")
    for _name, parameter, _shape, clone in snapshot.adapter:
        parameter.data = clone.clone()  # fresh float32 storage with the exact proved values
    for name, parameter, _shape, clone in snapshot.adapter:
        if (parameter.dtype != torch.float32 or not bool(torch.equal(parameter.data, clone))
                or parameter.data_ptr() == clone.data_ptr()):
            raise AdapterPreservationRefused(f"the adapter matrix {name} is not its proved float32 value after restoring it")


def refuse_unvalidated_generation(trainer) -> None:
    """A QLoRA run generates only on the validated path: transformers' generate with the run's keyed sampling.

    TRL's vLLM path and its transformers continuous-batching path (which casts the unwrapped model to bfloat16 on every
    generation, grpo_trainer.py 1903-1922) are refused, and so is a sampler other than this stage's keyed one (a
    comparison's ``sampling.LibrarySampling``): the adapter-preservation guarantee covers the keyed standard path alone.
    """
    from ludus_rl import sampling

    if getattr(trainer, "use_vllm", False) or getattr(trainer.args, "use_vllm", False):
        raise AdapterPreservationRefused("a QLoRA run never generates through vLLM")
    if (getattr(trainer, "use_transformers_continuous_batching", False)
            or getattr(trainer.args, "use_transformers_continuous_batching", False)
            or getattr(trainer.args, "use_transformers_paged", False)):
        raise AdapterPreservationRefused("a QLoRA run never generates through transformers' continuous batching, which "
                                         "casts the policy to bfloat16")
    if type(getattr(trainer, "token_sampler", None)) is not sampling.KeyedSampling:
        raise AdapterPreservationRefused(f"a QLoRA run draws its tokens with the run's keyed sampling, not "
                                         f"{type(getattr(trainer, 'token_sampler', None)).__name__}")


def record(prepared: PreparedPolicy, sections) -> dict:
    """The run's ``rl.lora`` provenance: the proof, the base's source and files, and the input adapter."""
    directory = input_adapter(sections)
    return {
        **prepared.proof,
        "base": {"source": adapter.base_source(base_model(sections.init)), "files": prepared.base_files},
        "input_adapter": None if directory is None else {
            "path": str(directory),
            "manifest_sha256": hashlib.sha256((directory / core_policy.ADAPTER_MANIFEST_FILE).read_bytes()).hexdigest()},
    }


def recorded(run_dir: Path) -> dict | None:
    """The ``rl.lora`` record a run wrote, or None (its trainer never existed, or a full-parameter run)."""
    path = Path(run_dir) / "provenance.json"
    if not path.is_file():
        return None
    start = runs.read_json(path).get("rl")
    entry = start.get(rl_policy.RL_LORA_KEY) if isinstance(start, dict) else None
    return entry if isinstance(entry, dict) else None


def refuse_if_base_changed(run_dir: Path, sections, current: dict | None = None) -> None:
    """Refuse to continue a LoRA run whose base files are not the bytes it recorded; reads only.

    ``current`` is the base's files as just loaded (the run's own check around loading); without it they are read
    from local disk when they are present (a resume's validation, before anything in the run is touched).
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
                                f"{adapter.describe_source(adapter.base_source(base_model(sections.init)))} is not "
                                f"complete in the local cache; cache that pinned base again (the run compares its bytes "
                                f"before it resumes) and retry")
    if current != files:
        moved = sorted(name for name in set(files) | set(current) if files.get(name) != current.get(name))
        raise runs.RunError(f"refusing to continue {Path(run_dir).name}: its base's files changed since the run "
                            f"recorded them ({', '.join(moved[:4])}); a LoRA run trains on the exact base it started on")
