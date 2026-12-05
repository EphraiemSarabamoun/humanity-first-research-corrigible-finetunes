"""The run's disk plan: what its checkpoints need, refused before it starts when the disk cannot hold them.

The library computes and enforces the plan (``ludus_core.disk``, ``ludus_core.stage``);
this module is where SFT gets the one thing the plan needs from it, the model's
parameter count, and hands the plan on:

* **at validation** (``refuse_unless_room``), from the weights' header that validation already reads
  (``model_check.check_model``'s ``parameters``: no model is built). The plan's peak (the
  checkpoints the profile keeps, one more while the newest is written) above its floor must fit the
  disk where the run's admission measures it, or the command refuses in one line with the figures
  (``disk.DiskRefused``). A seeded random model has no weight file and is not refused here; a model whose weights the run downloads has no header yet, and neither is.
* **at a resume** (``refuse_unless_room_to_resume``), the same plan, less what the
  run already holds and can free, by the library's rule (``disk.refuse_unless_room_to_resume``,
  ``disk.resume_credit``): the free space at the run directory is credited with the bytes of the run's
  STAMPED checkpoints, up to the plan's kept checkpoints and one more; a checkpoint set aside
  is not credited. The run makes the same check again once it has chosen its checkpoint and set the
  rejected ones aside, before any step: ``stage.choose_checkpoint(..., plan=)``, which
  ``train.continue_run`` hands this plan (``resume_plan``). The refusal's one line shows the credit beside the plan's other figures. A fresh
  run is checked as before, by the library's own refusal.
* **in the run** (``run_count``, ``callbacks_for``), before the weights load, so a stop asked while
  they load is still caught: the same header count from the local cache, or, for a seeded random
  model, the count of the same model built on torch's meta device (no memory, no weights, the global
  random state left as it was). Every worker computes the same count, so the same plan. The plan goes
  to ``stage.stage_callbacks``: the disk guard stops at the plan's floor, retention keeps the plan's
  checkpoints and room is made before a save. Without a plan (weights the run downloads), retention
  keeps the profile's ``checkpoints_kept`` all the same.

**A LoRA run** (a recipe with ``sft.lora``) writes checkpoints of its adapter and its
optimizer state over the adapter alone, never the base's weights, so every function here takes the recipe's ``lora``
and then plans with the library's LoRA estimate (``disk.lora_plan_for_hardware``): before the weights load, from a
conservative count off the base's header (``lora_count``: exact for named targets, an upper bound for all-linear);
once the policy is built, the stage installs the exact plan from its actual adapter (``stage.install_disk_plan``)
before its Trainer exists. The floor, the margin and the free-space admission are the same as a full run's.

How many checkpoints are kept is the hardware profile's ``checkpoints_kept`` (a field of the library's
``HardwareConfig``): 2, unless the profile says 1 (the disk belongs to the machine, so the
hardware profile decides). A profile without the key stores and fingerprints as before.
"""

from __future__ import annotations

from pathlib import Path

from ludus_core import disk, guards, stage
from ludus_sft import policy


def plan_for(hardware, count, *, lora=None) -> "disk.DiskPlan | None":
    """The run's plan for ``hardware`` (its weights dtype, optimizer and ``checkpoints_kept``) and ``count``; None without a count.

    With the recipe's ``lora`` the count is the adapter's and the plan the library's LoRA plan (adapter-only state)."""
    if count is None:
        return None
    return disk.plan_for_hardware(hardware, count) if lora is None else disk.lora_plan_for_hardware(hardware, count)


def refuse_unless_room(hardware, count, path: str | Path, *, lora=None) -> None:
    """Validation's refusal (``disk.DiskRefused``, one line) when the disk at ``path`` cannot hold the run's plan.

    ``path`` is where the run's admission measures free disk (the runs root, which exists). Free space is read by
    ``disk_reader`` (the guards' own reader, looked up when called, so a test can stand in for the disk).
    Nothing is refused without a count (a seeded random model, or weights the run downloads).
    """
    plan = plan_for(hardware, count, lora=lora)
    if plan is not None:
        disk.refuse_unless_fits(path, plan, free_bytes=disk_reader)


def refuse_unless_room_to_resume(hardware, count, run_dir: str | Path, *, free_bytes=None, excluding=(), lora=None) -> None:
    """A resume's disk check at validation: the library's ``disk.refuse_unless_room_to_resume``
    for this pipeline, the plan made from ``hardware`` and ``count``, nothing checked without a count.

    The rule, its credit (only stamped checkpoints, capped at the plan's kept checkpoints and one more) and its line are
    the library's; what this pipeline gives it is its reader (``disk_reader``, or ``free_bytes``), the checkpoints a
    resume rejected (``excluding``) and how its resume keeps fewer checkpoints (``policy.RESUME_KEEP_HINT``). The run's
    second check, once the rejected checkpoints are set aside, is ``stage.choose_checkpoint``'s (``train.continue_run``
    hands it the plan).
    """
    disk.refuse_unless_room_to_resume(run_dir, plan_for(hardware, count, lora=lora),
                                      free_bytes=disk_reader if free_bytes is None else free_bytes,
                                      excluding=excluding, keep_hint=policy.RESUME_KEEP_HINT)


def resume_plan(hardware, model_cfg, lora=None) -> "disk.DiskPlan | None":
    """The plan a resume is checked against, in the run as at validation: the profile's, from the local weights'
    header (``model_check.local_parameter_count``: none for a seeded model, which is not checked); with the recipe's
    ``lora``, the LoRA plan from the base's header (``lora_count``)."""
    from ludus_sft import model_check

    if lora is not None:
        return plan_for(hardware, lora_count(model_cfg, lora), lora=lora)
    return plan_for(hardware, model_check.local_parameter_count(model_cfg))


def lora_count(model_cfg, lora):
    """A LoRA recipe's adapter count from the base's local header (``disk.lora_count_from_shapes``: exact
    for named targets, an upper bound for all-linear); None when the base's weights are not local yet."""
    from ludus_core import adapter

    directory = adapter.base_directory(model_cfg)
    shapes = adapter.base_shapes(directory) if directory is not None else None
    return None if shapes is None else disk.lora_count_from_shapes(shapes, lora)


def disk_reader(path: str | Path) -> int:
    """Free bytes on the filesystem holding ``path``, as admission reads them (``guards.free_disk_bytes``)."""
    return guards.free_disk_bytes(path)


def run_count(model_cfg, tokenizer, lora=None):
    """The parameter count the run's plan is made from, before the weights load; None when the weights are not local yet.

    A seeded random model: the model ``stage.build_random_model`` builds, built on the meta device inside a forked
    random state, counted (``disk.ParameterCount.of_model``). A model with weights: their header in the local cache,
    as validation counted it (``model_check.local_parameter_count``). With the recipe's ``lora``, the adapter's count
    from the base's header (``lora_count``), or None until the policy is built (the stage then installs its plan).
    """
    if lora is not None:
        return lora_count(model_cfg, lora)
    if model_cfg.random_init is None:
        from ludus_sft import model_check

        return model_check.local_parameter_count(model_cfg)
    import torch

    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        model = stage.build_random_model(model_cfg.random_init, tokenizer)
    return disk.ParameterCount.of_model(model)


def callbacks_for(run, hardware, count, free_bytes, *, lora=None) -> "stage.StageCallbacks":
    """The stage's callbacks with the run's disk plan (``stage.stage_callbacks(..., plan=...)``), or, without a plan,
    with retention keeping the profile's ``checkpoints_kept`` (``keep=``). ``free_bytes`` is the disk reader."""
    plan = plan_for(hardware, count, lora=lora)
    if plan is None:
        return stage.stage_callbacks(run, free_bytes=free_bytes, keep=hardware.checkpoints_kept)
    return stage.stage_callbacks(run, free_bytes=free_bytes, plan=plan)


def install_lora_plan(callbacks, run, hardware, model, free_bytes) -> "disk.DiskPlan":
    """A LoRA run's exact plan from its built policy's adapter (``lora.adapter_count``), put into its callbacks before
    the Trainer exists (``stage.install_disk_plan``): the save plan covers the adapter the run actually holds."""
    from ludus_core import lora as core_lora

    plan = disk.lora_plan_for_hardware(hardware, core_lora.adapter_count(model))
    stage.install_disk_plan(callbacks, run, plan, free_bytes=free_bytes)
    return plan
