"""What the workers of one run agree on, and the one home of the collective calls that agree it.

Why: several workers train one model, so anything that decides what a step does next (save, stop, why it
stops, whether a figure is not a number, whether the inputs are the same) must be decided alike by every
worker at the same point. A worker that stops alone leaves the others waiting in their next collective for a
peer that left; a worker that stamps alone can stamp before another worker's file has landed. Every such
decision goes through the functions here, so the collective calls of the library live in one module.

**With one worker nothing here makes a collective call**: each function returns what that worker alone
decided, unchanged (``several`` is False outside a run of several workers, and in a run of one). That is what
keeps a one-card run byte for byte as before.

With several workers the process group must be up: the transformers ``Trainer`` (through accelerate) starts it
when its arguments are built from the environment ``ludus_core.workers`` writes. A call made before that, or
outside a worker run, while the environment says there are several workers, is a programming error and raises
(``GroupNotReady``): a silent fallback to "decide alone" is exactly the failure this module exists to prevent.

Every function is called by every worker at the same point of the run, in the same order; that is the contract
of a collective call, and each caller's docstring says where it calls.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from ludus_core import workers
from ludus_core.phases import Refusal


class GroupNotReady(RuntimeError):
    """The environment says several workers, but no process group is up to agree with: a call made too early."""


class InputsDiffer(Refusal, ValueError):
    """The workers of one run did not build the same inputs (across workers): a refusal of the run."""


def several() -> bool:
    """True when this process is one of several workers whose process group is up; False for one worker.

    Raises ``GroupNotReady`` when the environment names several workers (``workers.worker_count``) but
    ``torch.distributed`` has no group yet.
    """
    if workers.worker_count() <= 1:
        return False
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise GroupNotReady(f"worker {workers.worker_rank()} of {workers.worker_count()} has no process group yet: "
                            f"agree after the Trainer exists (its arguments start the group)")
    return dist.get_world_size() > 1


def _device():
    """Where a reduction's tensor lives: the cpu for gloo, this worker's card for nccl (which reduces on cards only)."""
    import torch
    import torch.distributed as dist

    if dist.get_backend() == "nccl":
        return torch.device("cuda", workers.local_rank())
    return torch.device("cpu")


def any_raised(flags: Sequence[bool]) -> list[bool]:
    """Each flag OR-ed over every worker, in one reduction (the maximum of 0 and 1); one worker's own flags unchanged."""
    local = [bool(flag) for flag in flags]
    if not several():
        return local
    import torch
    import torch.distributed as dist

    tensor = torch.tensor([int(flag) for flag in local], dtype=torch.int64, device=_device())
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return [bool(value) for value in tensor.tolist()]


def gather(value) -> list:
    """Every worker's ``value`` (any picklable object), in rank order; ``[value]`` for one worker."""
    if not several():
        return [value]
    import torch.distributed as dist

    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def barrier() -> None:
    """Wait until every worker reaches this point; nothing for one worker."""
    if several():
        import torch.distributed as dist

        dist.barrier()


def first_raised(values: Sequence) -> object:
    """The first value in rank order that is not None (the lowest-ranked worker's), or None: a rule both sides share."""
    return next((value for value in values if value is not None), None)


def digest(fingerprints: Mapping) -> str:
    """One SHA-256 of a mapping of input fingerprints, independent of key order (its canonical JSON)."""
    return hashlib.sha256(json.dumps(fingerprints, sort_keys=True, default=str).encode()).hexdigest()


def same_inputs(fingerprints: Mapping, what: str = "inputs") -> None:
    """Refuse (``InputsDiffer``) unless every worker built inputs with the same fingerprints (across workers).

    Called by every worker once its trainer exists, before the first step. The fingerprints themselves are
    gathered only when the digests differ, so the line can name the first worker that differs from the first
    and the keys that differ; one worker checks nothing.
    """
    if not several():
        return
    digests = gather(digest(fingerprints))
    if len(set(digests)) == 1:
        return
    every = gather(dict(fingerprints))
    first = every[0]
    worker = next(rank for rank, value in enumerate(digests) if value != digests[0])
    keys = sorted(key for key in set(first) | set(every[worker]) if first.get(key) != every[worker].get(key))
    raise InputsDiffer(f"worker {worker} of {len(digests)} built other {what} than worker 0 ({', '.join(map(str, keys))} "
                       f"differ); every worker must train on the same inputs")
