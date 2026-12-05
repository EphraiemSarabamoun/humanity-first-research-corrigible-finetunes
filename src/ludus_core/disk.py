"""What a training run writes to disk, and how the library keeps it above the floor.

A run can start happily and fill the disk forty minutes in: a
checkpoint is the weights plus the optimizer's state, several of them live on disk at once, and ``final/`` comes on
top. This module holds the one estimate of those sizes (``estimate``), computed from the model's parameters, the
weights' type and the optimizer, without building a model at validation: the parameters come from the
weight file's header, as the pipelines already read it (``ParameterCount.from_shapes``), or, once the stage has built
the model anyway, from the model itself (``ParameterCount.of_model``).

**The formula** (bytes; ``w`` is 4 for float32 weights, 2 for bfloat16; ``N`` the parameters, a tied tensor once;
``T`` the tensors):

* the weights: ``N * w``, in the checkpoint's ``model.safetensors`` and in ``final/``;
* the optimizer's state: plain AdamW (``adamw_torch``) keeps two moments in the weights' dtype, ``2 * N * w``;
  8-bit AdamW (``adamw_bnb_8bit``) keeps, for each tensor of at least 4,096 elements that is not an embedding, two
  uint8 moments, a float32 absmax per 256 elements for each and two 256-entry float32 code tables
  (``2 * n + 8 * ceil(n / 256) + 2048``), and for every other tensor (an input embedding, which transformers keeps in
  32 bits, or a tensor under bitsandbytes' 4,096-element minimum) two float32 moments, ``8 * n``;
* what a tensor costs in the files besides its numbers, ``2048 * T`` (a generous upper bound), and
  an allowance for everything else (``policy.CHECKPOINT_FILES_ALLOWANCE_BYTES``: the tokenizer, which both pipelines
  save with every checkpoint, the Trainer's small files, configs, the stamp).

So the estimate is meant as an upper bound: against a real tiny checkpoint the weights and the optimizer's state
agree with their files to within the per-tensor bound, and the whole estimate exceeds the checkpoint by less than
the allowance.

**The plan and its refusal** (``plan_for``, ``refuse_unless_fits``). A run keeps ``keep`` stamped checkpoints, writes
one more before the oldest goes, and writes ``final/`` at the end: its peak is ``(keep + 1)`` checkpoints plus
``final/``, and it must fit above the disk floor, which is the larger of the fixed ``policy.DISK_FLOOR_GB`` and one
checkpoint plus ``policy.DISK_FLOOR_MARGIN_GB``, so the save the floor's stop makes always has room. Validation, before anything is created, refuses in one line when
the disk cannot hold it, with the figures (needed, free, a checkpoint) and what would make it fit: the other
optimizer the profiles offer, fewer checkpoints kept, how much to free.

**At a resume** (``resume_credit``, ``refuse_unless_room_to_resume``):
the run already holds part of its peak, so the room it must have is the plan's need less the bytes of its own stamped
checkpoints, capped at the plan's kept checkpoints and one more; never an unstamped folder or a stray file, which the
run never frees. The check is made at validation and again once the checkpoint is chosen and the ones that do not
verify are set aside (``stage.choose_checkpoint(..., plan=)``), with free space read at the run directory itself.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ludus_core import guards, policy


@dataclass(frozen=True)
class ParameterCount:
    """A model's parameters as the disk estimate needs them: how many, in how many tensors, and how many keep 32-bit
    moments under the 8-bit optimizer.

    ``total`` counts every parameter (a tied tensor once); ``tensors`` the tensors. Of these, ``float32_moments``
    are the parameters whose 8-bit optimizer state is two float32 moments anyway (every input embedding and every
    tensor under ``policy.BNB_MIN_8BIT_SIZE`` elements), and ``quantized_blocks`` the absmax blocks of the others
    (``ceil(n / policy.BNB_BLOCKSIZE)`` summed), ``quantized_tensors`` their number. Plain AdamW needs only
    ``total`` and ``tensors``.
    """

    total: int
    tensors: int
    float32_moments: int = 0
    quantized_blocks: int = 0
    quantized_tensors: int = 0

    def __post_init__(self) -> None:
        for name in ("total", "tensors", "float32_moments", "quantized_blocks", "quantized_tensors"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"ParameterCount.{name} must be a whole number of at least 0, got {value!r}")
        if self.float32_moments > self.total:
            raise ValueError(f"ParameterCount.float32_moments ({self.float32_moments}) exceeds total ({self.total})")

    @property
    def quantized(self) -> int:
        """The parameters whose 8-bit optimizer state is quantized (``total - float32_moments``)."""
        return self.total - self.float32_moments

    @classmethod
    def from_sizes(cls, sizes: Iterable[tuple[int, bool]]) -> "ParameterCount":
        """The count of tensors given as ``(elements, is_embedding)``: the one rule the two constructors below share."""
        total = tensors = float32 = blocks = quantized_tensors = 0
        for elements, embedding in sizes:
            elements = int(elements)
            total += elements
            tensors += 1
            if embedding or elements < policy.BNB_MIN_8BIT_SIZE:
                float32 += elements
            else:
                blocks += math.ceil(elements / policy.BNB_BLOCKSIZE)
                quantized_tensors += 1
        return cls(total, tensors, float32, blocks, quantized_tensors)

    @classmethod
    def from_shapes(cls, shapes: Mapping[str, Sequence[int]], embeddings: Iterable[str] = ()) -> "ParameterCount":
        """The count from a weight file's header (tensor name to shape, as the pipelines read it).

        ``embeddings`` names the input embedding's tensor (``model.embed_tokens.weight`` for Qwen3 and OLMo 2);
        a name it gives that the header lacks is ignored. A header lists a tied tensor once, as the model counts it.
        """
        named = set(embeddings)
        return cls.from_sizes((math.prod(int(d) for d in shape), name in named) for name, shape in shapes.items())

    @classmethod
    def of_model(cls, model) -> "ParameterCount":
        """The count of a model the stage has built: its parameters (a tied tensor once), its embeddings by module type."""
        import torch

        embedding_ids = {id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Embedding)}
        return cls.from_sizes((p.numel(), id(p) in embedding_ids) for p in model.parameters())


@dataclass(frozen=True)
class RunSizes:
    """What one run writes: a checkpoint's estimated size and ``final/``'s, with what they were computed from."""

    parameters: ParameterCount
    weights_dtype: str
    optimizer: str
    checkpoint_bytes: int
    final_bytes: int

    def describe(self) -> str:
        """The sizes in one phrase, for a refusal's line."""
        return (f"{gb(self.checkpoint_bytes)} GB a checkpoint ({self.optimizer}, {self.weights_dtype} weights, "
                f"{self.parameters.total:,} parameters), {gb(self.final_bytes)} GB final/")


def weights_bytes(count: ParameterCount, weights_dtype: str) -> int:
    """The weights' bytes: every parameter in the weights' dtype."""
    if weights_dtype not in policy.WEIGHT_DTYPE_BYTES:
        raise ValueError(f"unknown weights dtype {weights_dtype!r}; known: {sorted(policy.WEIGHT_DTYPE_BYTES)}")
    return count.total * policy.WEIGHT_DTYPE_BYTES[weights_dtype]


def optimizer_bytes(count: ParameterCount, weights_dtype: str, optimizer: str) -> int:
    """The optimizer state's bytes for ``optimizer`` (one of ``policy.OPTIMIZERS``), by the module's formula."""
    if optimizer == "adamw_torch":
        return policy.ADAMW_MOMENTS * weights_bytes(count, weights_dtype)
    if optimizer == "adamw_bnb_8bit":
        return (2 * count.quantized + 2 * 4 * count.quantized_blocks + policy.BNB_QMAP_BYTES * count.quantized_tensors
                + policy.BNB_FLOAT32_MOMENT_BYTES * count.float32_moments)
    raise ValueError(f"unknown optimizer {optimizer!r}; known: {policy.OPTIMIZERS}")


def estimate(count: ParameterCount, weights_dtype: str, optimizer: str) -> RunSizes:
    """One checkpoint's size and ``final/``'s, upper bounds by the module's formula, from the count, dtype and optimizer."""
    weights = weights_bytes(count, weights_dtype)
    per_tensor = policy.CHECKPOINT_BYTES_PER_TENSOR * count.tensors
    checkpoint = weights + optimizer_bytes(count, weights_dtype, optimizer) + per_tensor + policy.CHECKPOINT_FILES_ALLOWANCE_BYTES
    final = weights + per_tensor + policy.CHECKPOINT_FILES_ALLOWANCE_BYTES
    return RunSizes(count, weights_dtype, optimizer, checkpoint, final)


def estimate_for(hardware, count: ParameterCount) -> RunSizes:
    """The estimate for a hardware profile (its ``weights_dtype`` and ``optimizer``): what a pipeline calls."""
    return estimate(count, hardware.weights_dtype, hardware.optimizer)


def gb(n: int | float) -> str:
    """Bytes as decimal gigabytes with one decimal, as ``df -H`` and every disk figure of the library are written."""
    return f"{n / policy.BYTES_PER_GB:.1f}"


# --- The plan, and the refusal at validation ------------------------------------------------


class DiskRefused(guards.GuardRefused):
    """The disk cannot hold the run's peak above the floor: one line with the figures and what would make it fit."""


@dataclass(frozen=True)
class DiskPlan:
    """A run's disk plan: its sizes, the checkpoints it keeps, the fixed floor and the margin (its floor follows)."""

    sizes: RunSizes
    keep: int
    fixed_floor_gb: float = policy.DISK_FLOOR_GB
    margin_gb: float = policy.DISK_FLOOR_MARGIN_GB

    @property
    def floor_bytes(self) -> int:
        """The floor the run stays above (``floor_bytes_for``)."""
        return floor_bytes_for(self.sizes, floor_gb=self.fixed_floor_gb, margin_gb=self.margin_gb)

    @property
    def peak_bytes(self) -> int:
        """The most the run holds at once: ``keep`` stamped checkpoints, one being written, and ``final/``."""
        return (self.keep + 1) * self.sizes.checkpoint_bytes + self.sizes.final_bytes

    @property
    def needed_bytes(self) -> int:
        """The free disk the run needs to start: its peak above the floor."""
        return self.floor_bytes + self.peak_bytes

    @property
    def floor_gb(self) -> float:
        """The floor in decimal gigabytes, as the disk guard takes it."""
        return self.floor_bytes / policy.BYTES_PER_GB


def floor_bytes_for(sizes: RunSizes, *, floor_gb: float = policy.DISK_FLOOR_GB,
                    margin_gb: float = policy.DISK_FLOOR_MARGIN_GB) -> int:
    """The floor a run stays above: the larger of the fixed figure and one checkpoint plus the margin.

    The disk guard stops the run once free space falls under the floor, and a stop saves a checkpoint; a floor of at
    least one checkpoint and the margin leaves that save its room (a model whose checkpoint is larger than the fixed
    figure would otherwise have no room to save it).
    """
    fixed = guards.check_threshold("disk floor (GB)", floor_gb) * policy.BYTES_PER_GB
    margin = guards.check_threshold("disk floor margin (GB)", margin_gb) * policy.BYTES_PER_GB
    return int(max(fixed, sizes.checkpoint_bytes + margin))


def plan_for(sizes: RunSizes, *, keep: int = policy.CHECKPOINTS_KEPT, floor_gb: float = policy.DISK_FLOOR_GB,
             margin_gb: float = policy.DISK_FLOOR_MARGIN_GB) -> DiskPlan:
    """The run's plan from its sizes: ``keep`` checkpoints kept (at least one), above the floor ``floor_bytes_for`` sets."""
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
        raise ValueError(f"keep must be a whole number of at least 1, got {keep!r}")
    guards.check_threshold("disk floor (GB)", floor_gb)
    guards.check_threshold("disk floor margin (GB)", margin_gb)
    return DiskPlan(sizes, keep, floor_gb, margin_gb)


def plan_for_hardware(hardware, count: ParameterCount, *, floor_gb: float = policy.DISK_FLOOR_GB,
                      margin_gb: float = policy.DISK_FLOOR_MARGIN_GB) -> DiskPlan:
    """The run's plan on a hardware profile: its sizes (``estimate_for``) and the checkpoints the profile keeps (its
    ``checkpoints_kept``), above the floor ``floor_bytes_for`` sets. What a
    pipeline calls; the same profile's ``checkpoints_kept`` goes to the pruning (``stage.stage_callbacks``' ``keep``),
    and handing ``stage_callbacks`` this plan does that by itself."""
    return plan_for(estimate_for(hardware, count), keep=hardware.checkpoints_kept, floor_gb=floor_gb, margin_gb=margin_gb)


def alternatives(plan: DiskPlan, free: int) -> list[str]:
    """What would make the plan fit ``free`` bytes: the other optimizer, fewer checkpoints kept, how much to free."""
    found = []
    for other in (o for o in policy.OPTIMIZERS if o != plan.sizes.optimizer):
        sizes = estimate(plan.sizes.parameters, plan.sizes.weights_dtype, other)
        other_plan = replace(plan, sizes=sizes)
        found.append(f"the {other} profile ({gb(sizes.checkpoint_bytes)} GB a checkpoint) needs {gb(other_plan.needed_bytes)} GB"
                     f"{fits(other_plan, free)}")
    for keep in range(plan.keep - 1, 0, -1):
        fewer = replace(plan, keep=keep)
        found.append(f"keeping {keep} checkpoint{'s' if keep > 1 else ''} needs {gb(fewer.needed_bytes)} GB{fits(fewer, free)}")
    found.append(f"or free {gb(plan.needed_bytes - free)} GB more")
    return found


def fits(plan: DiskPlan, free: int) -> str:
    """`` (fits)`` when the plan fits ``free`` bytes, else nothing: for the refusal's alternatives."""
    return " (fits)" if plan.needed_bytes <= free else ""


def refuse_unless_fits(path: str | Path, plan: DiskPlan, *,
                       free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes) -> int:
    """Refuse (``DiskRefused``, one line) unless the disk at ``path`` holds the plan's peak above its floor; the free bytes.

    Called at validation, before anything is created: a free space that cannot be read is a refusal too, never a
    pass. The line gives what is needed and what is free, a checkpoint's and ``final/``'s size, the checkpoints kept
    and the floor, and what would make it fit.
    """
    try:
        free = int(free_bytes(path))
    except Exception as err:  # any failure to read is a refusal, not a pass
        raise DiskRefused(f"cannot read free disk space at {path}: {err}") from err
    if free >= plan.needed_bytes:
        return free
    s = plan.sizes
    raise DiskRefused(
        f"the run needs {gb(plan.needed_bytes)} GB free at {path} and {gb(free)} GB is: {plan.keep} checkpoint"
        f"{'s' if plan.keep > 1 else ''} kept and one being written at {gb(s.checkpoint_bytes)} GB each ({s.optimizer}, "
        f"{s.weights_dtype} weights, {s.parameters.total:,} parameters), final/ {gb(s.final_bytes)} GB, above the "
        f"{gb(plan.floor_bytes)} GB floor; " + "; ".join(alternatives(plan, free)))


# --- At a resume: the credit of what the run already holds --------


def resume_credit(plan: DiskPlan, run_dir: str | Path, *, excluding: Iterable = ()) -> tuple[int, int, int]:
    """What a resume is credited with: (the bytes its stamped checkpoints hold, the cap, the credit).

    Only what the run can free: its STAMPED checkpoint folders in ``<run_dir>/checkpoints`` (``stage.stamped_checkpoints``:
    a ``checkpoint-<step>`` folder holding its stamp file; the stamp's presence, no hashing), each counted as a
    checkpoint's bytes are (``folder_bytes``); never an unstamped folder an interrupted save left, never a stray file.
    Capped at the plan's kept checkpoints and one more at the plan's checkpoint size (``plan.keep + 1``: the most the
    run ever holds at once). ``excluding`` are checkpoints this resume rejected (``stage.choose_checkpoint``'s), by
    name, credited no more even where a worker has not seen them moved yet; one set aside lies outside the
    folder in any case. Crediting every byte of the folder would be wrong: a corrupt or unstamped checkpoint, which the
    run never frees, would let a resume be accepted that a save then takes under the floor.
    """
    from ludus_core import runs, stage  # stage imports this module: imported when called

    folder = runs.Run(Path(run_dir).name, Path(run_dir)).checkpoints
    rejected = {Path(p).name for p in excluding}
    stamped = [p for p in stage.stamped_checkpoints(folder) if p.name not in rejected] if folder.is_dir() else []
    held = sum(folder_bytes(p) for p in stamped)
    cap = (plan.keep + 1) * plan.sizes.checkpoint_bytes
    return held, cap, min(held, cap)


def refuse_unless_room_to_resume(run_dir: str | Path, plan: DiskPlan | None, *,
                                 free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
                                 excluding: Iterable = (), keep_hint: str | None = None) -> int | None:
    """Refuse a resume (``DiskRefused``, one line) unless the free disk and the run's stamped checkpoints together hold
    the plan; the free bytes, or None without a plan (nothing to check).

    The one function both pipelines call, twice: at validation, and in the run right after it has chosen its checkpoint
    and set the rejected ones aside, before any step (``stage.choose_checkpoint(..., plan=)`` makes that second call
    itself), since a stamped checkpoint may still fail to verify. The run needs the plan's whole need (its kept
    checkpoints, one more being written, ``final/``, above the floor) less ``resume_credit``'s credit (``excluding``:
    the checkpoints this resume rejected: credited no more even before they are moved). Free space is read where the
    run's checkpoints are written, at ``run_dir``
    itself, on its own file system (a run directory that is a link to another disk is measured on that disk), as the
    disk guard inside the run reads it; a free space that cannot be read is a refusal, never a pass. A fresh run is
    checked by ``refuse_unless_fits``, unchanged. The line gives the resume's need, what is free, the credit and what it
    was counted from, the plan's figures, and what would make it fit (``resume_alternatives``; ``keep_hint`` is how
    the pipeline's resume keeps fewer checkpoints, with ``{keep}``, said beside each such alternative).
    """
    if plan is None:
        return None
    path = Path(run_dir)
    try:
        free = int(free_bytes(path))
    except Exception as err:  # any failure to read is a refusal, not a pass
        raise DiskRefused(f"cannot read free disk space at {path}: {err}") from err
    held, cap, credit = resume_credit(plan, path, excluding=excluding)
    if free + credit >= plan.needed_bytes:
        return free
    s = plan.sizes
    raise DiskRefused(
        f"the resume needs {gb(plan.needed_bytes - credit)} GB free at {path} and {gb(free)} GB is: the run's plan of "
        f"{gb(plan.needed_bytes)} GB less the {gb(credit)} GB its stamped checkpoints already hold ({gb(held)} GB in "
        f"{path.name}/checkpoints/, credited up to {plan.keep + 1} checkpoints, {gb(cap)} GB); {plan.keep} "
        f"checkpoint{'s' if plan.keep > 1 else ''} kept and one being written at {gb(s.checkpoint_bytes)} GB each "
        f"({s.optimizer}, {s.weights_dtype} weights, {s.parameters.total:,} parameters), final/ {gb(s.final_bytes)} GB, "
        f"above the {gb(plan.floor_bytes)} GB floor; " + "; ".join(resume_alternatives(plan, free, held, keep_hint)))


def resume_alternatives(plan: DiskPlan, free: int, held: int, keep_hint: str | None = None) -> list[str]:
    """What would make a resume fit: fewer checkpoints kept, or how much more to free, each need less its own credit
    (``held`` capped at that plan's kept checkpoints and one more: ``resume_credit``'s rule), so every figure is what the
    resume needs. The other optimizer, which ``alternatives`` offers a start, is not offered: the run's checkpoints hold
    its own optimizer's state. ``keep_hint`` (with ``{keep}``) says, in the pipeline's words, how a resume keeps fewer.
    """
    def need(other: DiskPlan) -> int:
        return other.needed_bytes - min(held, (other.keep + 1) * other.sizes.checkpoint_bytes)

    found = []
    for keep in range(plan.keep - 1, 0, -1):
        fewer = need(replace(plan, keep=keep))
        how = f" ({keep_hint.format(keep=keep)})" if keep_hint else ""
        found.append(f"keeping {keep} checkpoint{'s' if keep > 1 else ''}{how} needs {gb(fewer)} GB"
                     f"{' (fits)' if fewer <= free else ''}")
    found.append(f"or free {gb(need(plan) - free)} GB more")
    return found


def folder_bytes(folder: str | Path) -> int:
    """The bytes of every file under ``folder`` (a checkpoint, as it lies on disk)."""
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file())


# --- LoRA ------------------------------------------------------------------------------------------
# A LoRA run's checkpoints and final/ hold its adapter, never the base's weights: the estimate counts the adapter's
# numbers (as float32 whatever the base's dtype, policy.LORA_STATE_BYTES, since PEFT may keep adapters in float32 on
# a bfloat16 base) and an optimizer state over the adapter alone. Before the policy is built the count comes from the
# base's header (lora_count_from_shapes), conservatively; once it is built, from the adapter itself
# (lora.adapter_count), exactly, and the stage installs that plan (stage.install_disk_plan) before its Trainer exists.


class LoraTargetsRefused(guards.GuardRefused):
    """A recipe's explicit LoRA targets match no 2-D weight of the base's header: nothing would be adapted."""


def _matches(module: str, suffix: str) -> bool:
    """PEFT's (and ``lora.resolve_targets``') rule for a literal target: the module is named it, or ends in ``.suffix``."""
    return module == suffix or module.endswith("." + suffix)


def lora_count_from_shapes(shapes: Mapping[str, Sequence[int]], lora) -> ParameterCount:
    """A conservative count of the adapter a recipe's ``lora`` builds on a base, from its weights' header alone.

    Each adapted projection of shape ``[out, in]`` adds ``r * (in + out)`` numbers in two tensors. Explicit suffixes
    count every 2-D ``<module>.weight`` whose module matches (``_matches``), and a suffix that matches none refuses
    (``LoraTargetsRefused``): the header suffices to know nothing would train. ``policy.LORA_ALL_LINEAR`` counts every
    2-D weight of the header, embeddings and the output head included: an upper bound of the linear projections the
    run resolves (``lora.resolve_targets``), never below it.
    """
    matrices = {name.removesuffix(".weight"): tuple(shape) for name, shape in shapes.items()
                if name.endswith(".weight") and len(shape) == 2}
    if lora.target_modules == policy.LORA_ALL_LINEAR:
        chosen = list(matrices)
    else:
        chosen = []
        for suffix in lora.target_modules:
            found = [module for module in matrices if _matches(module, suffix)]
            if not found:
                raise LoraTargetsRefused(f"lora.target_modules names {suffix!r}, which matches no 2-D weight in the "
                                         f"base's header: nothing would be adapted")
            chosen.extend(found)
        chosen = sorted(set(chosen))
    total = sum(lora.r * (matrices[module][0] + matrices[module][1]) for module in chosen)
    return ParameterCount(total=total, tensors=2 * len(chosen))


def lora_estimate(count: ParameterCount, optimizer: str) -> RunSizes:
    """A LoRA run's checkpoint and ``final/`` sizes: the adapter in float32, and its optimizer state alone.

    AdamW keeps two float32 moments per adapter number; 8-bit AdamW is counted as if it kept them in float32 too (an
    upper bound of its uint8 moments, absmax and code tables). The per-tensor bound and the files allowance are the
    full-parameter estimate's. The weights' dtype the record names is ``float32``: the adapter's, not the base's.
    """
    if optimizer not in policy.OPTIMIZERS:
        raise ValueError(f"unknown optimizer {optimizer!r}; known: {policy.OPTIMIZERS}")
    weights = count.total * policy.LORA_STATE_BYTES
    moments = policy.ADAMW_MOMENTS * weights
    per_tensor = policy.CHECKPOINT_BYTES_PER_TENSOR * count.tensors
    checkpoint = weights + moments + per_tensor + policy.CHECKPOINT_FILES_ALLOWANCE_BYTES
    final = weights + per_tensor + policy.CHECKPOINT_FILES_ALLOWANCE_BYTES
    return RunSizes(count, "float32", optimizer, checkpoint, final)


def lora_plan_for_hardware(hardware, count: ParameterCount, *, floor_gb: float = policy.DISK_FLOOR_GB,
                           margin_gb: float = policy.DISK_FLOOR_MARGIN_GB) -> DiskPlan:
    """A LoRA run's plan on a hardware profile: ``lora_estimate`` with the profile's optimizer and ``checkpoints_kept``,
    above the same floor rule as a full-parameter run (the fixed floor and the margin are unchanged)."""
    return plan_for(lora_estimate(count, hardware.optimizer), keep=hardware.checkpoints_kept, floor_gb=floor_gb,
                    margin_gb=margin_gb)
