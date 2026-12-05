"""LoRA on an unquantized full base: preparing the policy, proving what it trains, and loading an adapter strictly.

The one home of the LoRA model work both pipelines share. A
pipeline loads its full base exactly as a full-parameter run would, with its own loaders and guards,
then hands it here:

1. The optional dependency, pinned (``policy.PEFT_VERSION``), in two phases. Validation (before admission) calls
   ``check_dependencies``: the exact pins read from the installed
   metadata only (``check_peft_installation``, and for QLoRA ``qlora.check_bitsandbytes_release``), nothing
   imported, so nothing can initialize CUDA before admission (which pins a card the profile names). The run, after admission, imports
   them (``require_runtime`` before its output exists, ``require_peft`` wherever PEFT is used). Full-parameter runs
   never import this module's PEFT side, so they work without PEFT installed.
2. ``prepare_policy``: refuses an unsuitable base (quantized, already an adapter model, empty), resolves
   the recipe's targets on the loaded modules (``resolve_targets``, the one place the target policy
   lives), wraps the base once with ``peft.get_peft_model`` inside a forked torch RNG seeded from the
   stage's training seed (so every worker initializes the same adapter and no other random stream
   moves), and, for a run that starts from an existing adapter, loads its tensors strictly
   (``load_adapter_state``): every stored tensor present, none extra, each shape right, finite, and
   equal to what the model then holds.
3. ``lora_record``: proves from the model as it is, by object identity rather than names or
   configuration, that only the default adapter's LoRA A and B matrices require gradients, that every
   base parameter is frozen, that nothing is quantized and that the trainable count is positive and
   below the total. A stage calls it before any optimizer exists and again after its Trainer is built;
   its record is the run's ``training_mode: lora`` provenance (never ``full_parameter``).

Data flow::

    full base (pipeline loaders) --prepare_policy--> PeftModel --lora_record--> provenance
                                     ^ init adapter tensors (adapter.py validated them first)

What this module never does: build an optimizer or a Trainer, read an adapter's own configuration as
authority (the recipe decides the adapter's shape; ``ludus_core.adapter`` checks a stored adapter
agrees), resize or re-initialize a stored adapter, or touch a full-parameter run.

QLoRA (a section with ``quantization``) takes the same path with one explicit
difference at each of three places, all decided by the recipe's section and never by what the base happens to be: the
unsuitable-base check proves the base packed as asked (``ludus_core.qlora.prove_loaded``) instead of refusing it as
quantized; the target policy supports exactly bitsandbytes' ``Linear4bit`` instead of ``torch.nn.Linear`` (the
unquantized output head keeps the ordinary rules); and ``prepare_policy`` runs PEFT's k-bit preparation
(``qlora.prepare_base``) before the one wrap. ``lora_record`` then proves the same identity facts, counts the base's
logical parameters from its packed layers' original shapes, and records ``training_mode: qlora``. An ordinary
section still refuses any quantized base, exactly as before: a quantized model is never QLoRA by itself.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence

import torch

from ludus_core import policy
from ludus_core.config import LoraConfig
from ludus_core.phases import Refusal


class LoraRefused(Refusal, ValueError):
    """A LoRA run cannot be prepared or proved: a missing dependency, an unsuitable base, bad targets or adapter tensors."""


# ---------------------------------------------------------------------------------------
# The optional dependency
# ---------------------------------------------------------------------------------------


def check_peft_installation() -> str:
    """The pinned PEFT release is installed, read from its metadata alone; returns the release, or a one-line refusal.

    Imports nothing (``importlib.metadata`` reads the distribution's metadata files), so validation may call it before
    admission: a missing or wrong release refuses there, saying what to install, exactly as it always did.
    """
    want = policy.PEFT_VERSION
    try:
        have = importlib.metadata.version(policy.PEFT_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        raise LoraRefused(f"LoRA (training, evaluating an adapter or merging one) needs the optional dependency "
                          f"peft=={want}, which is not installed: install requirements.txt (it pins "
                          f"peft), or train full-parameter without a lora "
                          f"section") from None
    if have != want:
        raise LoraRefused(f"LoRA is pinned to peft=={want} (requirements.txt), but peft {have} is installed: "
                          f"install peft=={want}")
    return have


def check_dependencies(lora: LoraConfig | None = None) -> None:
    """Validation's dependency phase for a LoRA or QLoRA section: every exact pin from metadata, nothing imported.

    The one call every pipeline's preflight, an adapter evaluation's validation and a merge's validation make. PEFT's
    pin always; a QLoRA section's bitsandbytes pin too (``qlora.check_bitsandbytes_release``: importing bitsandbytes
    queries every card on a GPU machine and so initializes CUDA, which must not happen before admission).
    """
    check_peft_installation()
    if lora is not None and lora.quantization is not None:
        from ludus_core import qlora

        qlora.check_bitsandbytes_release()


def require_runtime(lora: LoraConfig) -> None:
    """The run's dependency phase, after admission and before its output exists: import what the section needs, now.

    PEFT (``require_peft``), and bitsandbytes for QLoRA (``qlora.import_bitsandbytes``), so a broken install refuses in
    one line before a run directory is created rather than after the weights load. Called only after admission has
    pinned the card: on a GPU machine the bitsandbytes import initializes CUDA.
    """
    require_peft()
    if lora.quantization is not None:
        from ludus_core import qlora

        qlora.import_bitsandbytes()


def require_peft():
    """The ``peft`` module at the pinned release, imported now: the run's phase only, after admission.

    The pin is checked first from metadata (``check_peft_installation``), so a wrong release refuses without importing
    it; an import that then fails (a broken install, a dependency it cannot load) is a refusal too, never a traceback.
    Validation never calls this: it calls ``check_dependencies``.
    """
    have = check_peft_installation()
    try:
        import peft
    except Exception as err:  # noqa: BLE001 - any failure to import the optional dependency is the refusal
        raise LoraRefused(f"peft {have} is installed but cannot be imported ({type(err).__name__}: "
                          f"{str(err).splitlines()[0] if str(err) else ''}); reinstall it from requirements.txt") from None
    return peft


def peft_version() -> str | None:
    """The installed peft release, read from its metadata without importing it, or None."""
    try:
        return importlib.metadata.version(policy.PEFT_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------------------
# The base and the targets
# ---------------------------------------------------------------------------------------


def refuse_unsuitable_base(model, lora: LoraConfig | None = None) -> None:
    """Refuse a base LoRA cannot train on: no parameters, already an adapter model, or quantized (ordinary LoRA).

    Reuses the full-parameter path's own readings (``stage.peft_problem``, ``stage.quantized_problem``),
    so both modes agree on what an adapter model and a quantized model are. For ordinary LoRA (no
    ``lora.quantization``, or no section given) a quantized base is refused, as it always was. A QLoRA
    section instead requires the base packed exactly as it asks (``qlora.prove_loaded``, which refuses
    anything else); no other quantized base is ever accepted.
    """
    from ludus_core import stage

    named = list(model.named_parameters())
    if not named:
        raise LoraRefused(f"the loaded base ({type(model).__name__}) has no parameters to adapt")
    problem = stage.peft_problem(model)
    if problem is not None:
        raise LoraRefused(f"LoRA wraps a plain full base once, and the loaded base ({type(model).__name__}) {problem}; "
                          f"start from the full base and give the adapter with --adapter")
    if lora is not None and lora.quantization is not None:
        from ludus_core import qlora

        qlora.prove_loaded(model, lora.quantization)
        return
    problem = stage.quantized_problem(model, named)
    if problem is not None:
        raise LoraRefused(f"LoRA here is ordinary LoRA on an unquantized base (not QLoRA), and the loaded base "
                          f"({type(model).__name__}) {problem}")


def _output_head(model):
    """The base's output head module (``get_output_embeddings``), or None."""
    getter = getattr(model, "get_output_embeddings", None)
    return getter() if callable(getter) else None


def _input_embedding(model):
    """The base's input embedding module (``get_input_embeddings``), or None."""
    getter = getattr(model, "get_input_embeddings", None)
    return getter() if callable(getter) else None


def _linear_kinds():
    """The module classes PEFT's ``all-linear`` shorthand selects: torch's Linear and transformers' Conv1D."""
    from transformers.pytorch_utils import Conv1D

    return (torch.nn.Linear, Conv1D)


def _supported_projection(lora: LoraConfig):
    """The one module class a target may be: ``torch.nn.Linear`` for ordinary LoRA, bitsandbytes' ``Linear4bit`` for QLoRA."""
    if lora.quantization is None:
        return torch.nn.Linear
    from ludus_core import qlora

    return qlora.packed_linear_class()


def _projection_words(lora: LoraConfig, *, one: bool = False) -> str:
    """How a refusal names the supported projections of a section (``one``: a single one); ordinary LoRA's words as ever."""
    if lora.quantization is None:
        return "an ordinary torch.nn.Linear projection" if one else "ordinary torch.nn.Linear projections"
    words = "packed 4-bit bitsandbytes Linear4bit projection"
    return f"a {words} (QLoRA adapts the quantized layers)" if one else f"{words}s (QLoRA adapts the quantized layers)"


def resolve_targets(model, lora: LoraConfig, *, allow_output_head: bool = True) -> tuple[str, ...]:
    """The full names of the base modules the recipe's ``target_modules`` adapts, sorted; refuses what it cannot support.

    The one home of the target policy. Supported: a module whose type is exactly ``torch.nn.Linear``
    (an ordinary dense projection). ``policy.LORA_ALL_LINEAR`` is PEFT's own selection (every Linear
    and Conv1D, less the output head) and must then consist of ordinary Linear modules alone: a base
    whose selection holds a Conv1D, a quantized or subclassed Linear is refused rather than silently
    trained on a subset. A literal suffix matches a module named it exactly or ending in ``.suffix``
    (PEFT's own rule for a list), must match at least one module, and every module it matches must be
    supported: an embedding, a tied output head, a container or an expert tensor is refused.
    ``allow_output_head`` False also refuses an untied output head (the RL stage: TRL computes log
    probabilities from the head's weight directly, so an adapter there would never train).

    A QLoRA section (``lora.quantization``) supports exactly bitsandbytes' ``Linear4bit`` instead
    (``_supported_projection``), so ``all-linear`` over a packed base must select packed layers alone: a
    plain Linear or any other class left in its selection is refused, never silently omitted. The output
    head, which the model library leaves unquantized, keeps the ordinary head rules: a literal target may
    name it only when it is an untied, exact ``torch.nn.Linear`` and ``allow_output_head`` holds.
    """
    supported = _supported_projection(lora)
    head = _output_head(model)
    embedding = _input_embedding(model)
    tied = (head is not None and embedding is not None
            and getattr(head, "weight", None) is not None and head.weight is getattr(embedding, "weight", None))
    modules = {name: module for name, module in model.named_modules() if name}
    if lora.target_modules == policy.LORA_ALL_LINEAR:
        kinds = _linear_kinds()
        chosen = sorted(name for name, module in modules.items() if isinstance(module, kinds) and module is not head)
        odd = [name for name in chosen if type(modules[name]) is not supported]
        if odd:
            raise LoraRefused(f"lora.target_modules {policy.LORA_ALL_LINEAR!r} selects {len(odd)} module(s) that are "
                              f"not {_projection_words(lora)} (the first: {odd[0]}, a "
                              f"{type(modules[odd[0]]).__name__}); this LoRA supports only those, so name the "
                              f"projections to adapt explicitly")
        if not chosen:
            raise LoraRefused(f"lora.target_modules {policy.LORA_ALL_LINEAR!r} finds no "
                              f"{'packed 4-bit' if lora.quantization is not None else 'ordinary linear'} projection in "
                              f"the loaded base ({type(model).__name__})")
        return tuple(chosen)
    chosen: set[str] = set()
    for suffix in lora.target_modules:
        matches = sorted(name for name in modules if name == suffix or name.endswith("." + suffix))
        if not matches:
            raise LoraRefused(f"lora.target_modules names {suffix!r}, which matches no module of the loaded base "
                              f"({type(model).__name__}); each name must match at least one projection")
        for name in matches:
            module = modules[name]
            if module is head and (tied or not allow_output_head):
                why = ("is tied to the input embedding" if tied else
                       "is read directly by the RL trainer's log probabilities, so an adapter there never trains")
                raise LoraRefused(f"lora.target_modules {suffix!r} matches the output head {name}, which {why}: "
                                  f"refusing to adapt it")
            if module is embedding or isinstance(module, torch.nn.Embedding):
                raise LoraRefused(f"lora.target_modules {suffix!r} matches the embedding {name}: this LoRA adapts "
                                  f"ordinary linear projections only")
            if module is head and type(module) is torch.nn.Linear:
                continue  # an untied output head the recipe may adapt (left unquantized by the model library)
            if type(module) is not supported:
                raise LoraRefused(f"lora.target_modules {suffix!r} matches {name}, a {type(module).__name__}, not "
                                  f"{_projection_words(lora, one=True)}: this LoRA supports only those")
        chosen.update(matches)
    return tuple(sorted(chosen))


def peft_config_for(peft, lora: LoraConfig):
    """The ``peft.LoraConfig`` of a recipe's section: ordinary LoRA, every unsupported option at its off value, stated.

    Causal-LM task, no bias training, no DoRA, no rank-stabilized scaling, no modules saved in full,
    no parameter targets, no layer replication. The targets go to PEFT as the recipe wrote them (the
    shorthand or the literal suffix list); ``prepare_policy`` then checks PEFT wrapped exactly the
    modules ``resolve_targets`` chose.
    """
    targets = lora.target_modules if isinstance(lora.target_modules, str) else list(lora.target_modules)
    return peft.LoraConfig(task_type="CAUSAL_LM", r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                           target_modules=targets, bias="none", use_dora=False, use_rslora=False,
                           modules_to_save=None, init_lora_weights=True)


# ---------------------------------------------------------------------------------------
# Wrapping and loading
# ---------------------------------------------------------------------------------------


def _cuda_devices(model) -> list[int]:
    """The CUDA device indices the model's parameters live on (the RNG streams a seeded wrap must fork)."""
    return sorted({p.device.index for p in model.parameters() if p.device.type == "cuda" and p.device.index is not None})


def wrap_base(model, lora: LoraConfig, *, seed: int, allow_output_head: bool = True):
    """Wrap a full base with a fresh default LoRA adapter, seeded; return ``(peft_model, resolved_targets)``.

    The adapter's random initialization (PEFT's: A Kaiming-uniform, B zero) draws inside
    ``torch.random.fork_rng`` seeded with ``seed`` (the stage's training seed), so it is the same on
    every worker and in every rerun, and the caller's random streams are exactly as they were after.
    Only the generators the fork saves are seeded: the CPU's default generator and the default generator
    of each CUDA device the model's parameters are on (``torch.manual_seed`` would seed every
    accelerator's, which the fork does not restore); MPS, XPU and every other device are left untouched.
    """
    peft = require_peft()
    refuse_unsuitable_base(model, lora)
    resolved = resolve_targets(model, lora, allow_output_head=allow_output_head)
    devices = _cuda_devices(model)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for index in devices:  # the fork initialized these devices before yielding
            torch.cuda.default_generators[index].manual_seed(seed)
        wrapped = peft.get_peft_model(model, peft_config_for(peft, lora), adapter_name=policy.LORA_ADAPTER_NAME)
    got = wrapped_targets(wrapped)
    if got != resolved:
        missing, extra = sorted(set(resolved) - set(got)), sorted(set(got) - set(resolved))
        raise LoraRefused(f"PEFT wrapped other modules than lora.target_modules resolves to (missing {missing[:3]}, "
                          f"extra {extra[:3]}): refusing a LoRA whose trained set is not the one asked for")
    return wrapped, resolved


def _lora_layers(model):
    """Every PEFT LoRA layer in a model, as ``(name, module)``."""
    from peft.tuners.lora import LoraLayer

    return [(name, module) for name, module in model.named_modules() if isinstance(module, LoraLayer)]


def base_module_name(peft_name: str) -> str:
    """A module or parameter name of a PeftModel as the plain base names it (``base_model.model.`` and ``base_layer.`` gone)."""
    name = peft_name.removeprefix("base_model.model.")
    return name.replace(".base_layer.", ".").removesuffix(".base_layer")


def wrapped_targets(model) -> tuple[str, ...]:
    """The base module names that carry a LoRA layer in a wrapped model, sorted."""
    return tuple(sorted(base_module_name(name) for name, _ in _lora_layers(model)))


def adapter_state(model) -> dict:
    """The default adapter's tensors as PEFT saves them (``get_peft_model_state_dict``, no embedding layers)."""
    peft = require_peft()
    return peft.get_peft_model_state_dict(model, adapter_name=policy.LORA_ADAPTER_NAME, save_embedding_layers=False)


def load_adapter_state(model, stored: dict) -> None:
    """Put an adapter's stored tensors into a freshly wrapped model, strictly; refuse anything but an exact, complete load.

    ``stored`` is what ``adapter.read_adapter_tensors`` read from a validated adapter. Every key PEFT
    would save must be present and nothing else (a missing tensor is never left at its random
    initialization), each shape equal, each value finite; after the load every adapter tensor of the
    model equals its stored value (compared in the stored dtype). A warning from the library is not
    treated as proof of anything.
    """
    peft = require_peft()
    want = adapter_state(model)
    missing, extra = sorted(set(want) - set(stored)), sorted(set(stored) - set(want))
    if missing or extra:
        raise LoraRefused(f"the adapter's tensors do not match the LoRA the recipe builds on this base: "
                          f"{len(missing)} missing (the first: {missing[0] if missing else '-'}), "
                          f"{len(extra)} extra (the first: {extra[0] if extra else '-'}); refusing to initialize or "
                          f"drop any of them")
    for key, tensor in stored.items():
        if tuple(tensor.shape) != tuple(want[key].shape):
            raise LoraRefused(f"the adapter's tensor {key} has shape {tuple(tensor.shape)} where the recipe's LoRA on "
                              f"this base has {tuple(want[key].shape)} (a different rank or target); refusing to "
                              f"resize it")
        if not tensor.dtype.is_floating_point or not bool(torch.isfinite(tensor).all()):
            raise LoraRefused(f"the adapter's tensor {key} is not finite floating point ({tensor.dtype}); refusing it")
    result = peft.set_peft_model_state_dict(model, stored, adapter_name=policy.LORA_ADAPTER_NAME)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise LoraRefused(f"loading the adapter left {len(unexpected)} tensor(s) unused (the first: {unexpected[0]})")
    held = adapter_state(model)
    differs = [key for key, tensor in stored.items() if not torch.equal(held[key].detach().to(tensor.dtype).cpu(), tensor)]
    if differs:
        raise LoraRefused(f"after loading, {len(differs)} adapter tensor(s) differ from the stored adapter (the first: "
                          f"{differs[0]}): the load was not complete")


def prepare_policy(model, lora: LoraConfig, *, seed: int, stored: dict | None = None, trainable: bool = True,
                   allow_output_head: bool = True, activation_checkpointing: bool = False):
    """The LoRA policy a stage trains or evaluates: the base wrapped once, from fresh weights or a stored adapter's.

    ``stored`` (an adapter's validated tensors) replaces the fresh initialization exactly
    (``load_adapter_state``). ``trainable`` False freezes the adapter too and puts the model in eval
    mode (evaluation, a merge's reference); True leaves exactly the adapter's matrices trainable, which
    ``lora_record`` then proves. Returns ``(peft_model, resolved_targets)``.

    A QLoRA section first prepares its proved packed base with PEFT's k-bit routine (``qlora.prepare_base``,
    with ``activation_checkpointing`` as the stage's profile asks; an evaluation's is False), then wraps it
    as above. ``activation_checkpointing`` means nothing to ordinary LoRA, whose stage enables it through
    its Trainer as before.
    """
    if lora.quantization is not None:
        from ludus_core import qlora

        qlora.prepare_base(model, lora.quantization, activation_checkpointing=activation_checkpointing and trainable)
    wrapped, resolved = wrap_base(model, lora, seed=seed, allow_output_head=allow_output_head)
    if stored is not None:
        load_adapter_state(wrapped, stored)
    if not trainable:
        for parameter in wrapped.parameters():
            parameter.requires_grad_(False)
        wrapped.eval()
    return wrapped, resolved


# ---------------------------------------------------------------------------------------
# The proof of what trains
# ---------------------------------------------------------------------------------------


def adapter_parameters(model) -> list:
    """The default adapter's LoRA A and B weight tensors, by identity, in module order (what an optimizer must hold)."""
    out = []
    for _, layer in _lora_layers(model):
        for holder in (layer.lora_A, layer.lora_B):
            module = holder[policy.LORA_ADAPTER_NAME] if policy.LORA_ADAPTER_NAME in holder else None
            if module is not None:
                out.append(module.weight)
    return out


def _config_problem(cfg, lora: LoraConfig) -> str | None:
    """Why the model's stored PEFT configuration is not the ordinary LoRA the recipe asks for, or None."""
    if type(cfg).__name__ != "LoraConfig" or str(getattr(cfg, "peft_type", "")).split(".")[-1] != "LORA":
        return f"its adapter is a {type(cfg).__name__}, not LoRA"
    expected = {"r": lora.r, "lora_alpha": lora.alpha, "lora_dropout": lora.dropout, "bias": "none",
                "use_dora": False, "use_rslora": False}
    for key, value in expected.items():
        if getattr(cfg, key, None) != value:
            return f"its adapter's {key} is {getattr(cfg, key, None)!r}, not {value!r}"
    for key in ("modules_to_save", "target_parameters", "trainable_token_indices", "layer_replication",
                "rank_pattern", "alpha_pattern"):
        if getattr(cfg, key, None):
            return f"its adapter sets {key} ({getattr(cfg, key)!r}), which ordinary LoRA here does not support"
    if getattr(cfg, "lora_bias", False):
        return "its adapter trains a LoRA bias, which ordinary LoRA here does not support"
    return None


def lora_record(model, lora: LoraConfig, *, resolved: Sequence[str]) -> dict:
    """Prove a prepared LoRA policy trains exactly its adapter, before any optimizer exists; return the record for provenance.

    Read from the model as it is: it must be a PeftModel holding exactly one adapter, the default and
    active one, of ordinary LoRA with the recipe's rank, scale and dropout; each LoRA layer's base layer
    an ordinary ``torch.nn.Linear``, with exactly the default A and B matrices (no embedding adapter,
    no DoRA magnitude); the layers exactly ``resolved``; the base unquantized; and the parameters that
    require gradients exactly those A and B matrices, compared by identity. The trainable count must be
    positive and below the total. Refuses (``LoraRefused``) otherwise; changes nothing.
    """
    peft = require_peft()
    from ludus_core import stage

    if not isinstance(model, peft.PeftModel):
        raise LoraRefused(f"a LoRA run trains a PEFT model, and the policy is a {type(model).__name__}")
    names = list(model.peft_config)
    if names != [policy.LORA_ADAPTER_NAME] or list(model.active_adapters) != [policy.LORA_ADAPTER_NAME]:
        raise LoraRefused(f"a LoRA run trains exactly one adapter ({policy.LORA_ADAPTER_NAME!r}, active), and the "
                          f"policy holds {names} with {list(model.active_adapters)} active")
    problem = _config_problem(model.peft_config[policy.LORA_ADAPTER_NAME], lora)
    if problem is not None:
        raise LoraRefused(f"the policy is not the recipe's ordinary LoRA: {problem}")
    named = list(model.named_parameters())
    quantization = None
    if lora.quantization is None:
        problem = stage.quantized_problem(model.get_base_model(), list(model.get_base_model().named_parameters()))
        if problem is not None:
            raise LoraRefused(f"the policy's base {problem}; LoRA here trains on an unquantized base")
    else:
        from ludus_core import qlora

        quantization = qlora.prove_loaded(model.get_base_model(), lora.quantization)  # every packed layer, not a flag
    supported = _supported_projection(lora)
    head = _output_head(model.get_base_model())
    layers = _lora_layers(model)
    for name, layer in layers:
        kind = type(layer.base_layer)
        if kind is not supported and not (layer is head and kind is torch.nn.Linear):
            raise LoraRefused(f"the LoRA layer at {name} wraps a {kind.__name__}, not "
                              f"{_projection_words(lora, one=True)}")
        if set(layer.lora_A) != {policy.LORA_ADAPTER_NAME} or set(layer.lora_B) != {policy.LORA_ADAPTER_NAME}:
            raise LoraRefused(f"the LoRA layer at {name} holds adapters {sorted(layer.lora_A)}, not exactly "
                              f"{policy.LORA_ADAPTER_NAME!r}")
        if len(layer.lora_embedding_A) or len(layer.lora_embedding_B) or len(layer.lora_magnitude_vector):
            raise LoraRefused(f"the LoRA layer at {name} carries embedding or magnitude (DoRA) adapters")
        a, b = layer.lora_A[policy.LORA_ADAPTER_NAME], layer.lora_B[policy.LORA_ADAPTER_NAME]
        base = layer.base_layer
        if (tuple(a.weight.shape) != (lora.r, base.in_features) or tuple(b.weight.shape) != (base.out_features, lora.r)
                or a.bias is not None or b.bias is not None):
            raise LoraRefused(f"the LoRA layer at {name} has matrices {tuple(a.weight.shape)} and "
                              f"{tuple(b.weight.shape)}, not rank {lora.r} on a {base.in_features}->"
                              f"{base.out_features} projection without bias")
    got = wrapped_targets(model)
    if got != tuple(sorted(resolved)):
        raise LoraRefused(f"the policy's LoRA layers ({len(got)}) are not the targets the recipe resolved to "
                          f"({len(resolved)})")
    expected = {id(p) for p in adapter_parameters(model)}
    trainable = [(n, p) for n, p in named if p.requires_grad]
    stray = [n for n, p in trainable if id(p) not in expected]
    if stray:
        raise LoraRefused(f"{len(stray)} parameter tensor(s) outside the LoRA matrices require gradients (the first: "
                          f"{stray[0]}): a LoRA run trains its adapter alone")
    held = {id(p) for _, p in trainable}
    frozen_lora = [n for n, p in named if id(p) in expected and id(p) not in held]
    if frozen_lora or len(held) != len(expected):
        raise LoraRefused(f"{len(expected) - len(held)} of the adapter's LoRA matrices do not require gradients (the "
                          f"first: {frozen_lora[0] if frozen_lora else '-'}): refusing to train part of the adapter")
    if quantization is not None:
        from ludus_core import qlora

        total = sum(qlora.logical_numel(p) for _, p in named)  # a packed weight counts its original shape
        not_float = [n for n, p in trainable if not p.dtype.is_floating_point]
        if not_float:
            raise LoraRefused(f"the adapter's matrix {not_float[0]} is not floating point")
    else:
        total = sum(p.numel() for _, p in named)
    n_trainable = sum(p.numel() for _, p in trainable)
    if not 0 < n_trainable < total:
        raise LoraRefused(f"a LoRA run trains some but not all parameters; the policy trains {n_trainable} of {total}")
    record = {
        "training_mode": policy.TRAINING_MODE_LORA if quantization is None else policy.TRAINING_MODE_QLORA,
        "total_parameters": total,
        "trainable_parameters": n_trainable,
        "base_parameters": total - n_trainable,
        "adapter_tensors": len(expected),
        "lora": lora.hyperparameters(),
        "requested_targets": lora.hyperparameters()["target_modules"],
        "resolved_targets": list(got),
        "adapter_dtypes": sorted({str(p.dtype).removeprefix("torch.") for _, p in trainable}),
        "base_dtypes": sorted({str(p.dtype).removeprefix("torch.") for _, p in named if id(p) not in expected}),
        "peft_version": peft_version(),
    }
    if quantization is not None:
        record["quantization"] = quantization
    return record


def refuse_foreign_optimizer_parameters(optimizer, model) -> None:
    """Refuse an optimizer that holds anything but the adapter's LoRA matrices, or misses one of them.

    The optimizer's parameters are compared by identity with ``adapter_parameters``; a LoRA stage calls
    it once its Trainer has built the optimizer, before the first step.
    """
    held = [p for group in optimizer.param_groups for p in group["params"]]
    want = {id(p) for p in adapter_parameters(model)}
    stray = [p for p in held if id(p) not in want]
    if stray or {id(p) for p in held} != want:
        raise LoraRefused(f"the optimizer holds {len(held)} tensor(s), {len(stray)} of them outside the adapter, for an "
                          f"adapter of {len(want)}: a LoRA run optimizes its adapter's matrices alone")


def adapter_count(model):
    """The prepared policy's adapter as the disk plan counts it (``disk.ParameterCount``): exact, from the model itself."""
    from ludus_core import disk

    params = adapter_parameters(model)
    return disk.ParameterCount(total=sum(p.numel() for p in params), tensors=len(params))


def adapter_only_optimizer(model):
    """A Trainer callback that refuses, as training begins, an optimizer holding anything but ``model``'s adapter.

    The Trainer builds its optimizer inside ``train``; transformers hands it to every callback's ``on_train_begin``
    before the first step, where this compares its parameters with the adapter's by identity
    (``refuse_foreign_optimizer_parameters``). A resume that goes straight to ``final/`` trains nothing and never
    calls it.
    """
    from transformers import TrainerCallback

    class AdapterOnlyOptimizer(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer=None, **kwargs):
            if optimizer is None:
                raise LoraRefused("the Trainer began training without showing its optimizer, so its parameters cannot "
                                  "be proved to be the adapter's alone")
            refuse_foreign_optimizer_parameters(optimizer, model)
            return control

    return AdapterOnlyOptimizer()
