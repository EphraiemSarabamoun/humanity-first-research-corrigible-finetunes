"""Admission guards for disk and GPU. Every guard fails closed: it allows only on positive proof.

Why: a disk that fills during a run can lose the run and what else is on it, a card may be
busy with other work, and a card can drop off the PCIe bus. A guard that cannot
read the state it guards (``nvidia-smi`` fails, a field reads ``[N/A]``, the free-space call
raises) refuses, rather than assuming the coast is clear.

The disk check applies to every run. The device checks depend on the profile: a cuda profile
that names its card (``gpu:``) or cards (``gpus:``) has the pinned or chosen card read through
``nvidia-smi`` and refused when other processes hold too much memory on it (unless the profile
sets ``allow_shared_gpu``), while a cuda profile
that names no card is plain device choice (``plain_device``): it runs on the CUDA device the
environment exposes, and no card is pinned, read or checked.

The readers (free space, ``nvidia-smi``) are passed in as arguments, so tests drive every
guard with fakes in both the allow and the refuse direction.

Admission has a reading mode for a dry run (``read_admission``): the same two checks, which only read, asked without changing anything.

**Several cards**. A profile that names its cards under
``gpus:`` (``config.CardsHardwareConfig``) is admitted card by card (``select_gpus``,
``admit_cards``): each chosen card passes the guard's existing rule on its own (``_refuse_unless_free``:
other processes hold no more than the policy limit on it). A pinned list is admitted card for
card; a kind is chosen among the cards that match it and are free, lowest index first, and if
fewer are free than it asks the refusal says how many were asked, how many matched the kind and
how many of those were free. ``CUDA_VISIBLE_DEVICES`` becomes the chosen cards in order, so the
worker of local rank ``i`` uses ``cuda:i``, the ``i``-th chosen card. A profile with ``gpu:`` (or
a list or kind of one card) is admitted by ``select_gpu``; one that names several cards
is refused there, since a stage in one process runs on one card.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path

from ludus_core import policy
from ludus_core.config import HardwareConfig, card_kind, pinned_cards, worker_count
from ludus_core.phases import Refusal

_ASCII_DIGITS = re.compile(r"[0-9]+")  # int() would also take "12_288", full-width digits and signs
GPU_QUERY_FIELDS = ("index", "uuid", "name", "memory.total", "memory.used")
VISIBLE_DEVICES_VAR = "CUDA_VISIBLE_DEVICES"


class GuardRefused(Refusal, RuntimeError):
    """A guard could not prove it is safe to proceed: a refusal (``phases.Refusal``), still a RuntimeError."""


@dataclass(frozen=True)
class GPUReading:
    """One card as nvidia-smi reported it at admission time."""

    index: int
    uuid: str
    name: str
    memory_total_mib: int
    memory_used_mib: int


@dataclass(frozen=True)
class DeviceInfo:
    """The device a run was admitted to, for provenance."""

    type: str
    name: str
    uuid: str | None = None
    memory_total_mib: int | None = None


# ---------------------------------------------------------------------------------------
# Disk
# ---------------------------------------------------------------------------------------


def free_disk_bytes(path: str | Path) -> int:
    """Read the free space on the filesystem holding ``path`` (the real reader)."""
    return shutil.disk_usage(path).free


def check_disk_to_start(
    path: str | Path,
    *,
    free_bytes: Callable[[str | Path], int] = free_disk_bytes,
    minimum_gb: float = policy.MIN_FREE_DISK_GB_TO_START,
) -> int:
    """Refuse to start a run unless at least ``minimum_gb`` is free; return the free bytes."""
    check_threshold("minimum free disk (GB)", minimum_gb)
    try:
        free = int(free_bytes(path))
    except Exception as err:  # any failure to read is a refusal, not a pass
        raise GuardRefused(f"cannot read free disk space at {path}: {err}") from err
    need = minimum_gb * policy.BYTES_PER_GB
    if free < need:
        raise GuardRefused(
            f"only {free / policy.BYTES_PER_GB:.1f} GB free at {path}; a run needs {minimum_gb} GB to start"
        )
    return free


def disk_below_floor(
    path: str | Path,
    *,
    free_bytes: Callable[[str | Path], int] = free_disk_bytes,
    floor_gb: float = policy.DISK_FLOOR_GB,
) -> bool:
    """True when a running job must stop cleanly: free space is under the floor or unreadable."""
    check_threshold("disk floor (GB)", floor_gb)
    try:
        free = int(free_bytes(path))
    except Exception:
        return True
    return free < floor_gb * policy.BYTES_PER_GB


# ---------------------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------------------


def query_nvidia_smi() -> str:
    """Run nvidia-smi for the admission fields (the real reader). Raises on any failure."""
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(GPU_QUERY_FIELDS)}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=policy.NVIDIA_SMI_TIMEOUT_SECONDS,
        check=True,
    )
    return result.stdout


def parse_gpu_csv(text: str) -> list[GPUReading]:
    """Parse nvidia-smi CSV (noheader, nounits) into readings that make physical sense.

    Any line that does not is a refusal of the whole reading, not a skipped card: a
    malformed field (numbers must be plain ASCII digits: no sign, separator or full-width
    digit), a blank UUID or name, a total that is not positive, used above total, or a UUID
    (compared without regard to letter case) or index listed twice. (On a
    duplicated UUID the two rows may disagree, so no row can be trusted, whatever the order.)
    """
    readings = [_parse_gpu_line(line) for line in text.strip().splitlines()]
    for field in ("uuid", "index"):
        values = [card_key(r.uuid) if field == "uuid" else r.index for r in readings]
        duplicated = sorted({v for v in values if values.count(v) > 1}, key=str)
        if duplicated:
            raise GuardRefused(f"nvidia-smi lists {field} {duplicated} more than once; the reading is ambiguous")
    return readings


def _parse_gpu_line(line: str) -> GPUReading:
    """One nvidia-smi line as a GPUReading, refusing any field that is unreadable or impossible."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(GPU_QUERY_FIELDS):
        raise GuardRefused(f"unreadable nvidia-smi line: {line!r}")
    index, uuid, name, total, used = parts
    if not all(_ASCII_DIGITS.fullmatch(field) for field in (index, total, used)):
        raise GuardRefused(f"unreadable nvidia-smi line (numbers must be plain ASCII digits): {line!r}")
    reading = GPUReading(int(index), uuid, name, int(total), int(used))
    problems = []
    if reading.index < 0:
        problems.append("negative index")
    if not reading.uuid.startswith(policy.GPU_UUID_PREFIX) or len(reading.uuid) <= len(policy.GPU_UUID_PREFIX):
        problems.append("missing or malformed UUID")
    if not reading.name:
        problems.append("blank name")
    if reading.memory_total_mib <= 0:
        problems.append("total memory not positive")
    if reading.memory_used_mib < 0:
        problems.append("negative used memory")
    if reading.memory_used_mib > reading.memory_total_mib:
        problems.append("used memory above total")
    if problems:
        raise GuardRefused(f"impossible nvidia-smi line ({', '.join(problems)}): {line!r}")
    return reading


def card_key(uuid: str) -> str:
    """A card's identity for comparison: UUIDs are hex, so letter case does not distinguish cards."""
    return uuid.lower()


def check_threshold(what: str, value: float) -> float:
    """Refuse a guard threshold that is not a positive finite number (zero, negative, NaN, inf).

    A zero or NaN threshold would make the guard it configures allow everything (or, for
    the GPU limit, refuse everything for a reason nobody intended), so it is a caller error.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise GuardRefused(f"{what} must be a positive finite number, got {value!r}")
    return value


def select_gpu(
    hardware: HardwareConfig,
    *,
    query: Callable[[], str] = query_nvidia_smi,
    environ: MutableMapping[str, str] | None = None,
    cuda_initialized: Callable[[], bool] | None = None,
    foreign_limit_mib: float = policy.GPU_FOREIGN_MEMORY_LIMIT_MIB,
) -> DeviceInfo:
    """Admit a run to the profile's device and, when the profile names a card, pin ``CUDA_VISIBLE_DEVICES`` to it.

    CPU profiles hide every GPU. A CUDA profile that names no card is plain device choice
    (``plain_device``): no card is pinned and nothing below is checked. A CUDA profile that names
    its card (``gpu:``, or one card under ``gpus:``) is admitted only when: the environment has
    not already chosen a different device set (an explicitly empty ``CUDA_VISIBLE_DEVICES``
    means "no GPU here", e.g. under the test suite, and is never overridden); torch has not
    initialised CUDA yet (after that, visibility can no longer be restricted); nvidia-smi
    can be read; the profile's card is present by UUID; and other processes hold no more
    than the limit on it (``foreign_limit``: the profile's ``foreign_memory_limit_mib`` when it
    sets one, else ``foreign_limit_mib``, the policy's) unless the profile sets
    ``allow_shared_gpu``, which keeps its meaning: no check of foreign memory at all. The card is
    matched without regard to letter case, and once admitted ``CUDA_VISIBLE_DEVICES`` and the
    returned record carry its UUID exactly as nvidia-smi reported it.

    ``environ`` is the mapping ``CUDA_VISIBLE_DEVICES`` is read from and pinned in: the process's
    own (``os.environ``, read when the call is made) when None. It is never the default value
    itself, so rendering this signature can never print the environment (credentials included).
    """
    environ = os.environ if environ is None else environ
    limit = check_threshold("GPU foreign-memory limit (MiB)", foreign_limit(hardware, foreign_limit_mib))
    if hardware.device == "cpu":
        environ[VISIBLE_DEVICES_VAR] = ""
        return DeviceInfo(type="cpu", name="cpu")
    if hardware.gpu is None and getattr(hardware, "gpus", None) is None:
        return plain_device(environ)
    if hardware.gpu is None:  # a CardsHardwareConfig naming its cards under gpus:
        if worker_count(hardware) != 1:
            raise GuardRefused(f"profile {hardware.name!r} names {worker_count(hardware)} cards; a stage in one process "
                               f"runs on one, and runs over several cards are not part of this snapshot")
        [device] = select_gpus(hardware, query=query, environ=environ, cuda_initialized=cuda_initialized,
                               foreign_limit_mib=foreign_limit_mib)
        return device
    uuid = hardware.gpu.uuid
    preset = environ.get(VISIBLE_DEVICES_VAR)
    if preset == "":
        raise GuardRefused(f"{VISIBLE_DEVICES_VAR} is set empty: GPUs are disabled in this environment")
    if preset is not None and card_key(preset) != card_key(uuid):
        raise GuardRefused(f"{VISIBLE_DEVICES_VAR}={preset!r} already chooses devices; unset it to admit {uuid}")
    initialized = cuda_initialized if cuda_initialized is not None else _torch_cuda_initialized
    if initialized():
        raise GuardRefused("torch has already initialised CUDA; GPU admission must run before that")
    try:
        text = query()
    except Exception as err:
        raise GuardRefused(f"cannot read nvidia-smi: {err}") from err
    reading = _pinned_reading(parse_gpu_csv(text), hardware.gpu)
    _refuse_unless_free(reading, uuid, hardware, limit)
    # The card as nvidia-smi spells it (the profile may differ in letter case): that is the
    # identity the driver reported, so it is what the environment and the device record carry.
    environ[VISIBLE_DEVICES_VAR] = reading.uuid
    return _device_of(reading)


def plain_device(environ: MutableMapping[str, str]) -> DeviceInfo:
    """Plain device choice: a cuda profile that names no card runs on the CUDA device the environment exposes.

    ``CUDA_VISIBLE_DEVICES`` is left as the user set it (unset: every card, the first being CUDA device 0); no card
    is pinned, nvidia-smi is not read and other processes' memory is not weighed. An empty ``CUDA_VISIBLE_DEVICES``
    still refuses, as it does for a pinned card: GPUs are disabled in that environment.
    """
    if environ.get(VISIBLE_DEVICES_VAR) == "":
        raise GuardRefused(f"{VISIBLE_DEVICES_VAR} is set empty: GPUs are disabled in this environment")
    return DeviceInfo(type="cuda", name="cuda")


def _pinned_reading(readings: list[GPUReading], card) -> GPUReading:
    """The reading of one card a profile pins by UUID (letter case aside); refused when nvidia-smi does not list it."""
    reading = next((r for r in readings if card_key(r.uuid) == card_key(card.uuid)), None)
    if reading is None:
        raise GuardRefused(f"card {card.uuid} ({card.name}) is not visible to nvidia-smi")
    return reading


def _refuse_unless_free(reading: GPUReading, uuid: str, hardware: HardwareConfig, limit: float) -> None:
    """The guard's rule for one card: other processes hold no more than ``limit`` MiB on it, unless the profile shares it.

    ``limit`` is the one ``foreign_limit`` gives for the profile, for each card alike.
    """
    if not hardware.allow_shared_gpu and reading.memory_used_mib > limit:
        raise GuardRefused(
            f"{reading.name} {uuid} already has {reading.memory_used_mib} MiB in use by other "
            f"processes (limit {limit} MiB); set allow_shared_gpu: true only if sharing the card is intended"
        )


def _device_of(reading: GPUReading) -> DeviceInfo:
    """An admitted card's record for provenance, as nvidia-smi reported it."""
    return DeviceInfo(type="cuda", name=reading.name, uuid=reading.uuid, memory_total_mib=reading.memory_total_mib)


def foreign_limit(hardware: HardwareConfig, default: float = policy.GPU_FOREIGN_MEMORY_LIMIT_MIB) -> float:
    """The most memory other processes may hold on the profile's card, in MiB.

    The profile's own ``foreign_memory_limit_mib`` when it sets one (a card that also drives a desktop
    can hold more than the policy's default), else ``default``. A value, threaded into the guard's
    comparison, so every function that admits a card applies the same limit.
    """
    own = getattr(hardware, "foreign_memory_limit_mib", None)
    return own if own is not None else default


def select_gpus(
    hardware: HardwareConfig,
    *,
    query: Callable[[], str] = query_nvidia_smi,
    environ: MutableMapping[str, str] | None = None,
    cuda_initialized: Callable[[], bool] | None = None,
    foreign_limit_mib: float = policy.GPU_FOREIGN_MEMORY_LIMIT_MIB,
) -> tuple[DeviceInfo, ...]:
    """Admit a run to every card the profile names and pin ``CUDA_VISIBLE_DEVICES`` to them, in order.

    A cpu profile, or one that names one card under ``gpu:``, is ``select_gpu``'s, unchanged, as
    a tuple of one. A profile that names its cards under ``gpus:``: the environment must not
    have chosen GPUs away (an empty ``CUDA_VISIBLE_DEVICES`` is never overridden), torch must
    not have initialised CUDA, and nvidia-smi must be read, as for one card. A pinned list is
    admitted card for card, each by the guard's rule (``_refuse_unless_free``), in the profile's
    order; a kind (``config.GPUKind``) is chosen among the cards whose name contains the kind's
    name (letter case aside) with at least its memory and that pass the rule, lowest index first,
    and refused, with how many were asked, matched and free, when fewer are free than it asks. A
    ``CUDA_VISIBLE_DEVICES`` already set must name exactly the chosen cards, in order; then it is
    set to them, as nvidia-smi spells them.

    The limit each card is held to is ``foreign_limit``'s: the profile's ``foreign_memory_limit_mib``
    when it sets one, for every card of the profile alike, else ``foreign_limit_mib``.
    ``environ`` is the process's own environment when None (never a default value, so the
    signature never shows it).
    """
    environ = os.environ if environ is None else environ
    limit = check_threshold("GPU foreign-memory limit (MiB)", foreign_limit(hardware, foreign_limit_mib))
    if hardware.device == "cpu" or hardware.gpu is not None or getattr(hardware, "gpus", None) is None:
        return (select_gpu(hardware, query=query, environ=environ, cuda_initialized=cuda_initialized,
                           foreign_limit_mib=foreign_limit_mib),)
    preset = environ.get(VISIBLE_DEVICES_VAR)
    if preset == "":
        raise GuardRefused(f"{VISIBLE_DEVICES_VAR} is set empty: GPUs are disabled in this environment")
    initialized = cuda_initialized if cuda_initialized is not None else _torch_cuda_initialized
    if initialized():
        raise GuardRefused("torch has already initialised CUDA; GPU admission must run before that")
    try:
        text = query()
    except Exception as err:
        raise GuardRefused(f"cannot read nvidia-smi: {err}") from err
    readings = parse_gpu_csv(text)
    pinned = pinned_cards(hardware)
    if pinned:
        chosen = [_pinned_reading(readings, card) for card in pinned]
        for card, reading in zip(pinned, chosen):
            _refuse_unless_free(reading, card.uuid, hardware, limit)
    else:
        chosen = _cards_of_kind(readings, hardware, limit)
    if len(chosen) > 1:   # the worker entry points are not in this snapshot (README.md, CHANGES.md)
        raise GuardRefused(f"profile {hardware.name!r} chooses {len(chosen)} cards; runs over several cards are not "
                           f"part of this snapshot, which runs one card")
    visible = ",".join(r.uuid for r in chosen)
    if preset is not None and [card_key(part) for part in preset.split(",")] != [card_key(r.uuid) for r in chosen]:
        raise GuardRefused(f"{VISIBLE_DEVICES_VAR}={preset!r} already chooses devices; unset it to admit {visible}")
    environ[VISIBLE_DEVICES_VAR] = visible
    return tuple(_device_of(r) for r in chosen)


def _cards_of_kind(readings: list[GPUReading], hardware: HardwareConfig, limit: float) -> list[GPUReading]:
    """The cards a kind chooses: those that match it and pass the guard's rule, lowest index first; too few is a refusal."""
    kind = card_kind(hardware)
    matching = [r for r in sorted(readings, key=lambda r: r.index)
                if kind.name.lower() in r.name.lower() and r.memory_total_mib >= kind.min_memory_mib]
    free = [r for r in matching if hardware.allow_shared_gpu or r.memory_used_mib <= limit]
    if len(free) < kind.count:
        raise GuardRefused(f"profile {hardware.name!r} asks for {kind.count} cards whose name contains {kind.name!r} with "
                           f"at least {kind.min_memory_mib} MiB: {len(matching)} match the kind and {len(free)} of those "
                           f"are free (other processes hold at most {limit} MiB on a free card)")
    return free[:kind.count]


def _torch_cuda_initialized() -> bool:
    """True if torch is imported and has already initialised CUDA in this process."""
    torch = sys.modules.get("torch")
    return bool(torch is not None and torch.cuda.is_initialized())


# ---------------------------------------------------------------------------------------
# Admission of a run (disk, then device)
# ---------------------------------------------------------------------------------------


def admit_run(
    hardware: HardwareConfig,
    path: str | Path,
    *,
    free_bytes: Callable[[str | Path], int] = free_disk_bytes,
    query: Callable[[], str] = query_nvidia_smi,
    environ: MutableMapping[str, str] | None = None,
    cuda_initialized: Callable[[], bool] | None = None,
) -> DeviceInfo:
    """Admit a run: enough free disk at ``path``, then the profile's device (``select_gpu``).

    Every stage calls this before it loads any model or data, so a refusal costs nothing
    and a card the profile names is checked and pinned before torch can touch it. A cuda profile
    that names no card is plain device choice: only the disk is checked, and the run uses the
    CUDA device the environment exposes. ``environ`` is ``select_gpu``'s: the
    process's own environment when None (never a default value, so the signature never shows it).
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    check_disk_to_start(path, free_bytes=free_bytes)
    return select_gpu(hardware, query=query, environ=environ, cuda_initialized=cuda_initialized)


def admit_cards(
    hardware: HardwareConfig,
    path: str | Path,
    *,
    free_bytes: Callable[[str | Path], int] = free_disk_bytes,
    query: Callable[[], str] = query_nvidia_smi,
    environ: MutableMapping[str, str] | None = None,
    cuda_initialized: Callable[[], bool] | None = None,
) -> tuple[DeviceInfo, ...]:
    """Admit a run on every card its profile names: enough free disk at ``path``, then each card (``select_gpus``).

    ``admit_run`` for a stage that starts one worker per card:
    the command admits every card in its own process, before any worker or torch, and hands the
    cards to ``ludus_core.workers.run_workers``. For a cpu profile or one card it is ``admit_run``'s
    admission as a tuple of one. ``environ`` is ``select_gpus``'s: the process's own environment
    when None (never a default value, so the signature never shows it).
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    check_disk_to_start(path, free_bytes=free_bytes)
    return select_gpus(hardware, query=query, environ=environ, cuda_initialized=cuda_initialized)


# ---------------------------------------------------------------------------------------
# Admission in its reading mode: what it would say now, changing nothing
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionReading:
    """What admission would say now: the free space where a run would be measured, and the device it would get."""

    path: Path
    free_bytes: int
    device: DeviceInfo

    def describe(self) -> str:
        """The reading in the words a command's ``--check`` line ends with."""
        device = self.device
        card = f"the card {device.name} ({device.uuid})" if device.type == "cuda" else "the cpu"
        return f"admission would pass now: {self.free_bytes / policy.BYTES_PER_GB:.1f} GB free at {self.path}, {card}"


@dataclass(frozen=True)
class CardsReading(AdmissionReading):
    """What admission would say now for a profile of several cards: ``device`` is the first, ``devices`` all, in order."""

    devices: tuple[DeviceInfo, ...] = ()

    def describe(self) -> str:
        """The reading in the words a command's ``--check`` line ends with, every card named in order."""
        cards = ", ".join(f"the card {d.name} ({d.uuid})" for d in self.devices)
        return (f"admission would pass now: {self.free_bytes / policy.BYTES_PER_GB:.1f} GB free at {self.path}, "
                f"{len(self.devices)} cards: {cards}")


def read_admission(
    hardware: HardwareConfig,
    path: str | Path,
    *,
    free_bytes: Callable[[str | Path], int] | None = None,
    query: Callable[[], str] | None = None,
) -> AdmissionReading:
    """Ask admission's two checks what they would say now, changing nothing; refuse (``GuardRefused``) as they would.

    For a dry run (a command's ``--check``): a long job
    should hear now that the disk is too full or a card the profile names is busy (a profile
    that names no card has no card check). The checks are the guards' own,
    ``check_disk_to_start`` at ``path`` and then ``select_gpu`` for the profile, so each rule has
    one implementation; what makes this a reading and nothing more:

    * the GPU guard gets a private copy of the environment, so the ``CUDA_VISIBLE_DEVICES`` it
      pins for an admitted card is written into the copy and nothing in the process changes;
    * no directory is made (``admit_run`` makes the one it measures): ``path`` must already
      exist, the nearest existing directory of where the run would go;
    * the model library's GPU side is never started: the card is read through ``nvidia-smi``
      only, and the "has CUDA been initialised" check looks at torch only if it is already
      imported, importing and initialising nothing.

    ``free_bytes`` and ``query`` are the readers, ``free_disk_bytes`` and ``query_nvidia_smi`` when
    None, looked up when the check runs, so a test can replace the module's readers. The answer
    is advice for this moment: the run's own admission asks again when it starts.

    A profile of several cards (``select_gpus``) is answered the same way and returns a
    ``CardsReading``, an ``AdmissionReading`` whose ``devices`` are every card it would get.
    """
    path = Path(path)
    free = check_disk_to_start(path, free_bytes=free_bytes if free_bytes is not None else free_disk_bytes)
    devices = select_gpus(hardware, query=query if query is not None else query_nvidia_smi, environ=dict(os.environ))
    if len(devices) == 1:
        return AdmissionReading(path, free, devices[0])
    return CardsReading(path, free, devices[0], devices=devices)
