"""Whether the data path's worker processes can open their socket under the temporary directory.

The data path (``ludus_sft/data.py``) runs its row filters and its tokeniser in worker
processes when the source is large. datasets' worker pool starts multiprocessing's manager process, which listens
on a Unix socket inside the temporary directory, ``policy.WORKER_SOCKET_SUFFIX`` below it, and
Linux limits a socket's path to ``policy.SOCKET_PATH_LIMIT_BYTES`` bytes with its terminating
NUL. Under a longer temporary directory multiprocessing's manager cannot bind, and the build fails with a
bare ``EOFError`` that names neither the cause nor the limit. This module refuses instead, before any work.

The temporary directory measured is the one the library will use, ``tempfile.gettempdir()``
(``TMPDIR``, ``TEMP`` or ``TMP``, else the system's), as an absolute path, in bytes.
"""

from __future__ import annotations

import os
import tempfile

from ludus_sft import policy
from ludus_sft.refusals import TempDirTooLong


def socket_path_bytes(tempdir: str | None = None) -> int:
    """Bytes of the socket path the worker pool opens under ``tempdir`` (the library's temporary directory by default)."""
    tempdir = tempdir if tempdir is not None else tempfile.gettempdir()
    return len(os.fsencode(tempdir)) + len(policy.WORKER_SOCKET_SUFFIX)


def max_tempdir_bytes() -> int:
    """The longest temporary directory, in bytes, under which the worker pool's socket still fits."""
    return policy.SOCKET_PATH_LIMIT_BYTES - 1 - len(policy.WORKER_SOCKET_SUFFIX)


def fits(tempdir: str | None = None) -> bool:
    """True when the worker pool's socket path is shorter than the system's limit under ``tempdir``."""
    return socket_path_bytes(tempdir) < policy.SOCKET_PATH_LIMIT_BYTES


def starts_workers(procs: int | None) -> bool:
    """True when datasets' map, given ``num_proc=procs``, starts a worker pool (datasets 5.2: any procs >= 1)."""
    return procs is not None and procs >= 1


def refuse_unless_workers_can_start(procs: int | None, tempdir: str | None = None) -> None:
    """Refuse (``TempDirTooLong``) when a map with ``num_proc=procs`` would start workers whose socket cannot fit.

    Called before the work that would start them, so a refusal costs nothing: nothing has been
    filtered, tokenised or written. ``procs`` is what the data path passes to datasets' map.
    """
    tempdir = tempdir if tempdir is not None else tempfile.gettempdir()
    if starts_workers(procs) and not fits(tempdir):
        raise TempDirTooLong(refusal_message(tempdir))


def refusal_message(tempdir: str) -> str:
    """Why a build is refused under ``tempdir``: the cause, the limit, and what to do."""
    limit = policy.SOCKET_PATH_LIMIT_BYTES
    return (f"the temporary directory {tempdir} ({len(os.fsencode(tempdir))} bytes) is too long for the data path's "
            f"worker processes: their pool listens on a socket at {tempdir}{policy.WORKER_SOCKET_SUFFIX} "
            f"({socket_path_bytes(tempdir)} bytes), and the system limits a socket's path to {limit - 1} bytes "
            f"({limit} with its terminating NUL); set TMPDIR to a directory of at most {max_tempdir_bytes()} bytes "
            f"(/tmp, say) and run the command again")
