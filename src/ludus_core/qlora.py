"""QLoRA: the base quantized to 4 bits while it loads, and the proof of what was loaded, before LoRA wraps it.

The one home of the quantization both pipelines share. QLoRA here is the
ordinary LoRA adapter of ``ludus_core.lora`` trained over a frozen base whose linear projections are bitsandbytes
4-bit NormalFloat (NF4) blocks in uint8 storage, double-quantized by default, computing in the recipe's
``compute_dtype``. A recipe opts in with ``lora.quantization`` (``config.QLoraConfig``); everything not chosen there
is fixed (``policy.QLORA_*``). The work is done in this order, and this module owns each step's rule:

1. ``preflight`` (validation, before admission and before any run exists): the pinned backend's release read from
   its metadata alone (``check_bitsandbytes_release``; importing bitsandbytes on a machine with a GPU initializes
   CUDA, which must not happen before admission pins a card the profile names), one admitted CUDA card and no other mode
   (``refuse_unsupported_hardware``: not the cpu, not several cards or workers, and a profile whose ``weights_dtype``
   is the fixed load dtype, ``policy.QLORA_LOAD_DTYPE``, float32), an original saved full base
   (``refuse_unsupported_source``: never a seeded random model), and a base directory whose ``config.json`` records
   no quantization of its own (``refuse_prequantized_config``: a GPTQ, AWQ or bitsandbytes checkpoint is never taken
   as the original base).
2. ``from_pretrained_kwargs`` (the load, after admission): what every loader of a QLoRA base adds to its one
   ``from_pretrained`` call: the ``BitsAndBytesConfig`` of the contract and an explicit single-device map onto the
   admitted card (``placement``: CUDA index 0, the one visible device; admission pins it when the profile names a
   card, and ``check_card_ready`` requires exactly one visible device either way). The loaders load the
   ORIGINAL weights in float32 and nothing else (``load_dtype``: any other dtype asked of a QLoRA load is refused
   before it starts), so the values bitsandbytes rounds into NF4 never depend on a profile; a checkpoint stored in
   bfloat16 loads into float32 exactly. Never ``device_map="auto"``,
   never a CPU or disk offload, never a full-precision load onto the card converted afterwards. It first checks the
   card is ready (``check_card_ready``: CUDA available, exactly one device visible, bfloat16 supported when the
   compute dtype is bfloat16). The loaders keep their own load report checks (missing, unexpected and mismatched
   weights), unchanged.
3. ``prove_loaded`` (right after the load): the model is read as it is, never trusted for its flags alone. The
   library's marks must say 4-bit bitsandbytes with exactly the contract's settings, AND every packed layer must be
   an exact ``bitsandbytes.nn.Linear4bit`` whose weight is an exact ``Params4bit`` in uint8 storage holding a
   populated NF4 quantization state of the layer's own shape, with the double-quantization state the recipe asked for
   and the compute dtype it asked for, packed from float32 values (each layer's quantization state records the dtype
   it was quantized from, which must be ``policy.QLORA_LOAD_DTYPE``), on the placement device, as is every other
   parameter and buffer (nothing on
   the meta device, the CPU or disk). At least one layer must be packed, and nothing else may be stored as an integer
   type or as a quantization library's class. The record counts the base's logical parameters from each packed
   layer's original shape (``logical_numel``), never its packed storage.
4. ``prepare_base`` (before LoRA wraps it): PEFT's documented routine for a k-bit base, the pinned release's
   ``prepare_model_for_kbit_training``: every base parameter frozen, every other half-precision parameter cast to
   float32 (with the fixed float32 load there is none), activation checkpointing (non-reentrant,
   ``policy.GRADIENT_CHECKPOINTING_KWARGS``) when the stage asks for it, and no accelerator cache emptied
   (``auto_clear_cache=False``). It is proved again afterwards: still packed as
   loaded, everything frozen, every parameter outside the packed layers exactly float32. An evaluation prepares the
   same way without checkpointing, so it computes with the effective base the adapter was trained over.

What it never does: accept a quantized model it did not load (an arbitrary quantized input is not QLoRA), widen the
contract from an adapter's manifest, run on the cpu or on several cards, merge a QLoRA adapter into a full-precision
base (the merge refuses that before anything exists; its module is not part of this snapshot), or touch a full-parameter or ordinary LoRA run: with
``lora.quantization`` absent nothing here is called and nothing is imported.

Test seams, by name: ``placement`` and ``check_card_ready`` are the only two functions a CPU test replaces (with a
labeled double standing in for the admitted card), so everything else above runs for real on a CPU-packed base.
"""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path

from ludus_core import config, policy
from ludus_core.config import HardwareConfig, LoraConfig, ModelConfig, QLoraConfig
from ludus_core.lora import LoraRefused


class QLoraRefused(LoraRefused):
    """A QLoRA run cannot be prepared or proved: wrong hardware, a source it cannot quantize, or a base not packed as asked."""


# ---------------------------------------------------------------------------------------
# The recipe's request
# ---------------------------------------------------------------------------------------


def quantization_of(lora: LoraConfig | None) -> QLoraConfig | None:
    """A recipe's QLoRA request, or None (a full-parameter recipe, or ordinary LoRA)."""
    return None if lora is None else lora.quantization


def describe(q: QLoraConfig) -> str:
    """The contract in words for a refusal or a ``--check`` line (``QLoraConfig.describe``)."""
    return q.describe()


# ---------------------------------------------------------------------------------------
# Preflight: metadata and configuration only (nothing imported that could initialize CUDA)
# ---------------------------------------------------------------------------------------


def bitsandbytes_version() -> str | None:
    """The installed bitsandbytes release, read from its metadata without importing it, or None."""
    try:
        return importlib.metadata.version(policy.BITSANDBYTES_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_bitsandbytes_release() -> str:
    """The pinned backend is installed at its pinned release, read from metadata only; else a one-line refusal.

    Never imports bitsandbytes: on a machine with a GPU its import queries every card (and so initializes CUDA in
    this process), which admission must precede. ``import_bitsandbytes`` imports it once the card is admitted.
    """
    have, want = bitsandbytes_version(), policy.BITSANDBYTES_VERSION
    if have is None:
        raise QLoraRefused(f"QLoRA quantizes the base with {policy.BITSANDBYTES_DISTRIBUTION}=={want}, which is not "
                           f"installed: install requirements.txt (it pins {policy.BITSANDBYTES_DISTRIBUTION}), or train "
                           f"ordinary LoRA without lora.quantization")
    if have != want:
        raise QLoraRefused(f"QLoRA is pinned to {policy.BITSANDBYTES_DISTRIBUTION}=={want} (requirements.txt), but "
                           f"{have} is installed: install {policy.BITSANDBYTES_DISTRIBUTION}=={want}")
    return have


def refuse_unsupported_hardware(hardware: HardwareConfig) -> None:
    """Refuse every hardware profile but one CUDA card loading in float32: QLoRA's first support (one line).

    Read from the profile alone (no card is queried): a cpu profile is refused (the packed layers are placed on the
    admitted card, never computed on the cpu), and so is a profile of several cards or workers (no multi-GPU, no DDP),
    and a profile whose ``weights_dtype`` is not the fixed load dtype (``policy.QLORA_LOAD_DTYPE``): the original
    weights are loaded in float32 before they are packed, and the packed layers' compute dtype is the recipe's
    ``lora.quantization.compute_dtype``, chosen apart.
    """
    if hardware.device != "cuda":
        raise QLoraRefused(f"QLoRA (lora.quantization) runs on one admitted CUDA card, and the hardware profile "
                           f"{hardware.name!r} runs on the {hardware.device}: use a one-card cuda profile (for example "
                           f"configs/hardware/sft_gpu32.yaml), or train ordinary LoRA without lora.quantization on the cpu")
    cards = config.worker_count(hardware)
    if cards != 1:
        raise QLoraRefused(f"QLoRA (lora.quantization) runs on a single card for now, and the hardware profile "
                           f"{hardware.name!r} names {cards} cards (several workers or DDP are not supported with a "
                           f"quantized base): use a one-card profile")
    refuse_unsupported_load_dtype(hardware.weights_dtype, f"the hardware profile {hardware.name!r}")


def refuse_unsupported_load_dtype(weights_dtype: str, where: str) -> None:
    """Refuse a QLoRA load of the original weights in any dtype but ``policy.QLORA_LOAD_DTYPE`` (float32), in one line."""
    if weights_dtype != policy.QLORA_LOAD_DTYPE:
        raise QLoraRefused(f"QLoRA loads the original weights in {policy.QLORA_LOAD_DTYPE} before packing them to 4 bits, "
                           f"so the packed base never depends on a profile, and {where} asks for weights_dtype "
                           f"{weights_dtype!r}: set weights_dtype: {policy.QLORA_LOAD_DTYPE} (for example --set "
                           f"hardware.weights_dtype={policy.QLORA_LOAD_DTYPE}) and choose the packed layers' compute "
                           f"dtype with lora.quantization.compute_dtype (bfloat16 by default)")


def load_dtype(q: QLoraConfig | None, weights_dtype: str) -> str:
    """The dtype a loader loads the original weights in: ``weights_dtype`` as ever without QLoRA; for QLoRA the fixed
    ``policy.QLORA_LOAD_DTYPE``, any other request refused before the load (the shared and the RL loaders' boundary)."""
    if q is None:
        return weights_dtype
    refuse_unsupported_load_dtype(weights_dtype, "this load")
    return policy.QLORA_LOAD_DTYPE


def probe_weights_dtypes(q: QLoraConfig | None, ordinary: tuple[str, ...]) -> tuple[str, ...]:
    """The weight dtypes a probe measures (``config.probe_weights_dtypes``, the rule's one home); the report says so
    (``probe_scope``)."""
    return config.probe_weights_dtypes(q, ordinary)


def probe_scope(q: QLoraConfig | None) -> dict:
    """What a probe report adds for QLoRA (the contract and the one-pass scope); nothing for any other probe."""
    if q is None:
        return {}
    return {"quantization": q.record(),
            "weights_dtype_passes": f"one pass only: QLoRA loads the original weights in {policy.QLORA_LOAD_DTYPE} "
                                    f"(the fixed load dtype) and computes in {q.compute_dtype}; no bfloat16 load is "
                                    f"measured or compared"}


def refuse_unsupported_source(model: ModelConfig) -> None:
    """Refuse a starting model QLoRA cannot quantize while it loads: a seeded random model has no original full weights."""
    if model.random_init is not None:
        raise QLoraRefused(f"QLoRA quantizes an original full base while it loads, and model {model.name} is a seeded "
                           f"random model (random_init): save it to a directory and name that directory as the base")


def refuse_prequantized_config(directory: Path | None, what: str = "the base") -> None:
    """Refuse a base directory whose ``config.json`` records a quantization of its own; nothing when it is not here.

    QLoRA quantizes the ORIGINAL full-precision weights while they load. A checkpoint that is already quantized (GPTQ,
    AWQ, a saved bitsandbytes model, any ``quantization_config``) is not that base, whatever settings it claims, so it
    is refused rather than loaded "as is" (``policy.QUANTIZATION_CONFIG_KEY``). GGUF-only weights have no loader here
    (the pipelines' model checks refuse them already).
    """
    if directory is None:
        return
    path = Path(directory) / policy.BASE_CONFIG_FILE
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeDecodeError) as err:
        raise QLoraRefused(f"{path} cannot be read as JSON ({type(err).__name__}), so {what} cannot be proved to be an "
                           f"unquantized original") from None
    found = data.get(policy.QUANTIZATION_CONFIG_KEY) if isinstance(data, dict) else None
    if found:
        method = found.get("quant_method") if isinstance(found, dict) else None
        raise QLoraRefused(f"{what} at {Path(directory)} is already quantized (its config.json records a "
                           f"{policy.QUANTIZATION_CONFIG_KEY}{f' of {method}' if method else ''}); QLoRA quantizes the "
                           f"original full-precision weights while they load: name the unquantized original base")


def preflight(q: QLoraConfig, hardware: HardwareConfig, model: ModelConfig, base_directory: Path | None) -> None:
    """Everything QLoRA needs proved before admission and before a run exists (step 1 of the module docstring)."""
    check_bitsandbytes_release()
    refuse_unsupported_hardware(hardware)
    refuse_unsupported_source(model)
    refuse_prequantized_config(base_directory)


# ---------------------------------------------------------------------------------------
# The load: after admission only
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """Where a packed base goes: the ``device_map`` handed to the loader, and the device every tensor must then be on."""

    device_map: dict
    device: str


def placement() -> Placement:
    """The one visible card: CUDA index ``policy.QLORA_DEVICE_INDEX``.

    A profile that names its card has it pinned by admission as the only visible device. With plain device choice (a
    profile that names no card, as this snapshot's do) admission pins nothing, and ``check_card_ready`` refuses unless
    exactly one CUDA device is visible.

    A test seam by name (the module docstring): a CPU test replaces it with a labeled double placing the base on the
    cpu; production code never passes another device.
    """
    index = policy.QLORA_DEVICE_INDEX
    return Placement(device_map={"": index}, device=f"cuda:{index}")


def import_bitsandbytes():
    """The pinned bitsandbytes module, imported now (after admission: its import initializes CUDA on a GPU machine)."""
    check_bitsandbytes_release()
    try:
        import bitsandbytes
    except Exception as err:  # noqa: BLE001 - any failure to import the backend is the refusal
        raise QLoraRefused(f"{policy.BITSANDBYTES_DISTRIBUTION} {bitsandbytes_version()} is installed but cannot be "
                           f"imported ({type(err).__name__}: {str(err).splitlines()[0] if str(err) else ''})") from None
    return bitsandbytes


def check_card_ready(q: QLoraConfig) -> None:
    """After admission, before the load: CUDA is available, exactly one card is visible, and it can compute in bfloat16.

    Admission (``guards.select_gpu``) ran first, pinning the card when the profile names one (with plain device choice
    nothing is pinned, and the one-visible-device check here is what holds the run to one card), so querying CUDA now
    is safe. A test seam by name
    (the module docstring): a CPU test replaces it with a labeled double; the real check runs on the card.
    """
    import torch

    if not torch.cuda.is_available():
        raise QLoraRefused("QLoRA places its packed base on the admitted CUDA card, and CUDA is not available in this "
                           "process: run it on a one-card cuda profile")
    visible = torch.cuda.device_count()
    if visible != 1:
        raise QLoraRefused(f"QLoRA runs on the one admitted card, and {visible} CUDA devices are visible: set "
                           f"CUDA_VISIBLE_DEVICES to one card")
    if q.compute_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise QLoraRefused(f"lora.quantization.compute_dtype is bfloat16, which the admitted card "
                           f"({torch.cuda.get_device_name(0)}) does not support: choose float16 or float32")


def bnb_config(q: QLoraConfig):
    """The ``transformers.BitsAndBytesConfig`` of the contract and the recipe's two settings; nothing else is set."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=policy.QLORA_QUANT_TYPE,
                              bnb_4bit_use_double_quant=q.double_quant,
                              bnb_4bit_compute_dtype=getattr(torch, q.compute_dtype),
                              bnb_4bit_quant_storage=getattr(torch, policy.QLORA_QUANT_STORAGE))


def from_pretrained_kwargs(q: QLoraConfig | None) -> dict:
    """What a loader adds to its one ``from_pretrained`` call: nothing without QLoRA; else the contract and the placement.

    With ``q`` the backend is imported (admission has run: every loader is called in the run, after it), the card is
    checked (``check_card_ready``), and the call gets ``quantization_config`` and ``device_map`` (``placement``).
    """
    if q is None:
        return {}
    import_bitsandbytes()
    check_card_ready(q)
    return {"quantization_config": bnb_config(q), "device_map": dict(placement().device_map)}


# ---------------------------------------------------------------------------------------
# The proof of what was loaded
# ---------------------------------------------------------------------------------------


def packed_linear_class():
    """The one module class a packed projection may be: exactly ``bitsandbytes.nn.Linear4bit``."""
    return import_bitsandbytes().nn.Linear4bit


def _is_bitsandbytes(obj) -> bool:
    """Whether an object's class comes from the bitsandbytes package."""
    return type(obj).__module__.split(".")[0] == policy.BITSANDBYTES_DISTRIBUTION


def logical_numel(parameter) -> int:
    """A parameter's logical element count: a packed 4-bit weight counts its original shape, never its packed bytes."""
    state = getattr(parameter, "quant_state", None)
    if _is_bitsandbytes(parameter) and state is not None:
        count = 1
        for n in state.shape:
            count *= int(n)
        return count
    return parameter.numel()


def _dtype_name(dtype) -> str:
    """A torch dtype as the configuration names it (``bfloat16``)."""
    return str(dtype).removeprefix("torch.")


def _library_config_problem(model, q: QLoraConfig) -> str | None:
    """Why the model library's own record of the quantization is not exactly the contract asked for, or None."""
    if not getattr(model, "is_loaded_in_4bit", False) or getattr(model, "hf_quantizer", None) is None:
        return "is not marked by the model library as loaded in 4 bits by its quantizer"
    found = getattr(getattr(model, "config", None), policy.QUANTIZATION_CONFIG_KEY, None)
    data = found.to_dict() if hasattr(found, "to_dict") else found
    if not isinstance(data, dict):
        return f"carries no {policy.QUANTIZATION_CONFIG_KEY} of the load"
    want = {"quant_method": policy.QLORA_BACKEND, "load_in_4bit": True, "load_in_8bit": False,
            "bnb_4bit_quant_type": policy.QLORA_QUANT_TYPE, "bnb_4bit_use_double_quant": q.double_quant,
            "bnb_4bit_compute_dtype": q.compute_dtype, "bnb_4bit_quant_storage": policy.QLORA_QUANT_STORAGE,
            "llm_int8_enable_fp32_cpu_offload": False}
    for key, value in want.items():
        got = data.get(key)
        got = _dtype_name(got) if hasattr(got, "is_floating_point") else getattr(got, "value", got)  # a dtype, an enum
        if str(got) != str(value):
            return f"was loaded with {key} {got!r}, where the recipe's QLoRA needs {value!r}"
    if data.get("llm_int8_skip_modules"):
        return f"was loaded leaving modules unquantized by name ({data['llm_int8_skip_modules']!r}), which QLoRA never asks"
    return None


def _layer_problem(name: str, module, q: QLoraConfig, device, bnb) -> str | None:
    """Why one packed layer is not the contract's NF4 layer on the placement device, or None."""
    import torch

    if type(module) is not bnb.nn.Linear4bit:
        return f"holds {name}, a {type(module).__name__}, not exactly a bitsandbytes Linear4bit"
    weight = module.weight
    if type(weight) is not bnb.nn.Params4bit:
        return f"holds {name} whose weight is a {type(weight).__name__}, not a packed Params4bit"
    if weight.dtype is not torch.uint8 or getattr(weight, "quant_storage", None) is not torch.uint8:
        return f"holds {name} stored as {weight.dtype} (storage {getattr(weight, 'quant_storage', None)}), not uint8"
    if getattr(weight, "bnb_quantized", False) is not True:
        return f"holds {name} whose weight is not packed yet"
    from ludus_core import qlora_state

    problem = qlora_state.layer_problem(module, q, device, bnb)
    return None if problem is None else f"holds {name} whose packed state {problem}"


def _unpacked_projection(model, bnb) -> str | None:
    """A linear projection the quantizer should have packed but did not, or None.

    The model library quantizes every ``torch.nn.Linear`` of the base except its output head (which it keeps in full
    precision on purpose, with no module skipped by name: ``_library_config_problem``), so any other plain or
    subclassed Linear here was not quantized as the contract says. A LoRA adapter's own matrices (PEFT's ``lora_*``
    containers, present once the base is wrapped) are not the base's projections and are left to ``lora.lora_record``.
    """
    import torch

    head = model.get_output_embeddings() if callable(getattr(model, "get_output_embeddings", None)) else None
    heads = {id(head), id(getattr(head, "base_layer", None))} - {id(None)}
    for name, module in model.named_modules():
        if any(part.startswith("lora_") for part in name.split(".")):
            continue
        if isinstance(module, torch.nn.Linear) and type(module) is not bnb.nn.Linear4bit and id(module) not in heads:
            return f"holds {name}, an unpacked {type(module).__name__} projection the 4-bit load should have packed"
    return None


def quantization_problem(model, q: QLoraConfig) -> str | None:
    """Why ``model`` is not the base QLoRA asked for, packed as the module docstring's step 3 says, or None.

    Reads the model as it is. Every packed layer is checked, not only the ones an adapter will wrap, and every other
    parameter and buffer too: none may be stored as an integer type or a quantization library's class outside a packed
    layer, and none may be off the placement device (the meta device, the cpu or disk included).
    """
    import torch

    bnb = import_bitsandbytes()
    device = torch.device(placement().device)
    problem = _library_config_problem(model, q)
    if problem is not None:
        return problem
    mapped = getattr(model, "hf_device_map", None)
    if mapped and set(map(str, mapped.values())) != {str(v) for v in placement().device_map.values()}:
        return f"was placed by a device map {sorted(set(map(str, mapped.values())))}, not wholly on the admitted card"
    layers = [(name, module) for name, module in model.named_modules()
              if isinstance(module, bnb.nn.Linear4bit) or _is_bitsandbytes(module)]
    if not layers:
        return "holds no packed 4-bit layer"
    unpacked = _unpacked_projection(model, bnb)
    if unpacked is not None:
        return unpacked
    inside = set()
    for name, module in layers:
        problem = _layer_problem(name, module, q, device, bnb)
        if problem is not None:
            return problem
        inside.update(id(p) for p in module.parameters(recurse=False))
    for name, parameter in model.named_parameters():
        if id(parameter) in inside:
            continue
        if _is_bitsandbytes(parameter) or not parameter.dtype.is_floating_point:
            return f"holds {name} stored as {type(parameter).__name__} {parameter.dtype} outside a packed 4-bit layer"
        if parameter.device != device:
            return f"holds {name} on {parameter.device}, not the admitted {device} (no offload)"
    for name, buffer in model.named_buffers():
        if buffer.device != device:
            return f"holds the buffer {name} on {buffer.device}, not the admitted {device} (no offload)"
    return None


def quantization_record(model, q: QLoraConfig) -> dict:
    """What was proved of a packed base, for provenance and the adapter's manifest (call after ``quantization_problem``)."""
    bnb = import_bitsandbytes()
    layers = [module for _, module in model.named_modules() if type(module) is bnb.nn.Linear4bit]
    packed = {id(module.weight) for module in layers}
    named = list(model.named_parameters())
    return {
        **q.record(),
        "backend_version": bitsandbytes_version(),
        "device": placement().device,
        "packed_layers": len(layers),
        "packed_parameters": sum(logical_numel(module.weight) for module in layers),
        "packed_storage_bytes": sum(module.weight.numel() * module.weight.element_size() for module in layers),
        "other_parameters": sum(p.numel() for _, p in named if id(p) not in packed),
        "other_dtypes": sorted({_dtype_name(p.dtype) for _, p in named if id(p) not in packed}),
        "packed_from_dtypes": sorted({_dtype_name(module.weight.quant_state.dtype) for module in layers}),
        "blocksize": sorted({int(module.weight.quant_state.blocksize) for module in layers}),
    }


def prove_loaded(model, q: QLoraConfig) -> dict:
    """Refuse (``QLoraRefused``) a base that is not packed as the recipe asked (``quantization_problem``); else its record."""
    problem = quantization_problem(model, q)
    if problem is not None:
        raise QLoraRefused(f"the loaded base ({type(model).__name__}) {problem}: QLoRA trains only over a base this "
                           f"run quantized to {describe(q)} on the admitted card")
    return quantization_record(model, q)


def check_loaded(model, q: QLoraConfig | None) -> dict | None:
    """``prove_loaded`` for a QLoRA load, nothing for any other: the one call every loader makes after its load."""
    return None if q is None else prove_loaded(model, q)


# ---------------------------------------------------------------------------------------
# PEFT's preparation of a k-bit base
# ---------------------------------------------------------------------------------------


def prepare_base(model, q: QLoraConfig, *, activation_checkpointing: bool) -> dict:
    """Prepare a proved packed base for LoRA with the pinned PEFT's k-bit routine and prove the result; return its record.

    ``prepare_model_for_kbit_training`` freezes every base parameter, casts every other half-precision parameter to
    float32 (packed weights are left as they are; with the fixed float32 load every other parameter already is) and,
    with ``activation_checkpointing``, enables non-reentrant activation checkpointing (so no input embedding hook is
    added and no embedding or output weight is unfrozen). The accelerator cache is not emptied. Afterwards the base must still be packed as loaded, every parameter frozen, and
    every parameter outside the packed layers exactly float32. An evaluation passes ``activation_checkpointing``
    False: the same effective base, frozen, without checkpointing.
    """
    import torch

    from ludus_core import lora

    peft = lora.require_peft()
    prove_loaded(model, q)
    peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=activation_checkpointing,
                                         activation_checkpointing_kwargs=dict(policy.GRADIENT_CHECKPOINTING_KWARGS),
                                         auto_clear_cache=False)
    record = prove_loaded(model, q)
    unfrozen = [name for name, p in model.named_parameters() if p.requires_grad]
    if unfrozen:
        raise QLoraRefused(f"after PEFT's k-bit preparation {len(unfrozen)} base parameter(s) still require gradients "
                           f"(the first: {unfrozen[0]}): the packed base trains nothing")
    bnb = import_bitsandbytes()
    other = [(name, p.dtype) for name, p in model.named_parameters()
             if type(p) is not bnb.nn.Params4bit and p.dtype != torch.float32]
    if other:
        raise QLoraRefused(f"after PEFT's k-bit preparation {other[0][0]} is {other[0][1]}: every parameter outside the "
                           f"packed layers must be float32 (the fixed load dtype, which the routine keeps)")
    return record
