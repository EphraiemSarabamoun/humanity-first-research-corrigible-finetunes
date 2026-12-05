"""The RL run's disk plan: what its checkpoints need, refused before it starts when the disk cannot hold them.

The library computes and enforces the plan (``ludus_core.disk``, ``ludus_core.stage``). This module gives it the one
thing it needs from the stage, the policy's parameter count, and hands the plan on:

* **at validation, a fresh run** (``refuse_unless_room``): the count from the weights' header validation already
  reads (``model_metadata``: no model is built), the plan from the profile (its ``weights_dtype``,
  ``optimizer`` and ``checkpoints_kept``), and the library's refusal (``disk.refuse_unless_fits``) where the
  run's admission measures free disk: the kept checkpoints, one more while the newest is written, ``final/``, above the
  floor, or one line with the figures (``disk.DiskRefused``).
* **at validation, a resume** (``refuse_unless_room_to_resume``): the library's
  ``disk.refuse_unless_room_to_resume``, which credits the run's own STAMPED checkpoints (never an unstamped folder or a
  stray file), capped at the kept checkpoints and one more, and reads free space at the run directory itself.
* **in the run** (``plan_in_run``): the same plan to ``stage.stage_callbacks`` (the disk guard at the plan's floor,
  the plan's retention, room made before a save) and, at a resume, to ``stage.choose_checkpoint``, which makes the
  resume's check again once the checkpoints that do not verify are set aside, before any step, in the first worker.

Nothing is refused without a count: a model whose weights are not in the folder yet (a Hub repo the run downloads), or
weights with no header (``pytorch_model.bin``); retention then keeps the profile's ``checkpoints_kept`` all the same.
"""

from __future__ import annotations

from pathlib import Path

from ludus_core import disk, guards
from ludus_rl import model_metadata
from ludus_rl import policy as rl_policy


def parameter_count(folder: Path | None, location: str) -> "disk.ParameterCount | None":
    """The policy's parameters as the plan counts them, from the weights' header in ``folder`` (every shard merged), with
    the input embedding the model library names counted as one whose 8-bit state stays in 32 bits; None when ``folder``
    is None or holds no header to read. Read, never built."""
    if folder is None:
        return None
    files = model_metadata.weights_header_files(folder, location)
    if not files:
        return None
    shapes: dict = {}
    for path in files:
        shapes.update(model_metadata.header_shapes(path, location))
    name = model_metadata.embedding_tensor_name(model_metadata.config_mapping(folder).get("model_type"))
    return disk.ParameterCount.from_shapes(shapes, embeddings=[name] if name else [])


def plan_for(hardware, count, *, lora=None) -> "disk.DiskPlan | None":
    """The run's plan on ``hardware`` (its weights dtype, optimizer and ``checkpoints_kept``) for ``count``; None without
    a count. With the recipe's ``lora``, ``count`` is the adapter's and the plan the library's
    LoRA plan: checkpoints of the adapter and its optimizer state alone, above the same floor."""
    if count is None:
        return None
    return disk.plan_for_hardware(hardware, count) if lora is None else disk.lora_plan_for_hardware(hardware, count)


def refuse_unless_room(hardware, count, path: str | Path, *, lora=None) -> None:
    """A fresh run's refusal (``disk.DiskRefused``, one line) when the disk at ``path`` (where admission measures it)
    cannot hold the plan; free space read by ``disk_reader``. Nothing is refused without a count."""
    plan = plan_for(hardware, count, lora=lora)
    if plan is not None:
        disk.refuse_unless_fits(path, plan, free_bytes=disk_reader)


def refuse_unless_room_to_resume(hardware, count, run_dir: str | Path, *, lora=None) -> None:
    """A resume's refusal at validation: the library's ``disk.refuse_unless_room_to_resume`` on the
    run directory (free space read there, by ``disk_reader``) with the plan, crediting the run's own stamped checkpoints,
    its alternatives saying how an RL resume keeps fewer (``rl_policy.RL_RESUME_KEEP_HINT``). Nothing without a count."""
    disk.refuse_unless_room_to_resume(run_dir, plan_for(hardware, count, lora=lora), free_bytes=disk_reader,
                                      keep_hint=rl_policy.RL_RESUME_KEEP_HINT)


def choose_checkpoint(run_dir: Path, plan, free_bytes):
    """The resume's checkpoint (``stage.choose_checkpoint``), with the plan so the library makes the resume's disk check
    again once the checkpoints that do not verify are set aside, before any step, in the first worker:
    ``disk.DiskRefused`` in one line when the room is not there. Without a plan, nothing is checked."""
    from ludus_core import stage

    return stage.choose_checkpoint(Path(run_dir) / "checkpoints", plan=plan, free_bytes=free_bytes,
                                   keep_hint=rl_policy.RL_RESUME_KEEP_HINT)


def callbacks_for(run, hardware, plan, free_bytes):
    """The stage's callbacks with the run's disk plan (``stage.stage_callbacks(..., plan=)``: the guard at its floor,
    its retention, room before a save), or without one, retention keeping the profile's ``checkpoints_kept``."""
    from ludus_core import stage

    if plan is None:
        return stage.stage_callbacks(run, free_bytes=free_bytes, keep=hardware.checkpoints_kept)
    return stage.stage_callbacks(run, free_bytes=free_bytes, plan=plan)


def disk_reader(path: str | Path) -> int:
    """Free bytes on the file system holding ``path``, as admission reads them (``guards.free_disk_bytes``); looked up
    when called, so a test can stand in for the disk at validation."""
    return guards.free_disk_bytes(path)
