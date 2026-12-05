"""Publishing a new directory: rename a uniquely owned staging directory into place only if nothing is there.

The LoRA ``final/`` writer (``adapter.write_adapter_final``) promises a NEW
directory and never an overwrite. A check that the destination is absent followed by ``os.rename`` cannot keep that
promise: POSIX ``rename`` silently replaces an empty directory (or, for a file source, any file) that appeared after
the check. This module is the one place that publishes, through the operating system's no-replace rename:

* Linux: ``renameat2(AT_FDCWD, old, AT_FDCWD, new, RENAME_NOREPLACE)`` (glibc 2.28 or later). The kernel refuses with
  ``EEXIST`` when ``new`` exists in any form (a file, an empty or nonempty directory, a symbolic link, a broken one),
  atomically with the rename; a filesystem without the flag refuses with ``EINVAL`` (rename(2), "RENAME_NOREPLACE
  requires support from the underlying filesystem"). The constants are the local system headers' (``<linux/fs.h>``,
  glibc ``<stdio.h>``, ``<linux/fcntl.h>``). Tested here, on ext4.
* macOS: ``renamex_np(old, new, RENAME_EXCL)``, ``RENAME_EXCL`` = 0x00000004 as Apple's XNU ``bsd/sys/stdio.h``
  defines it (no macOS header was read on the Linux system this was written on). UNTESTED: no macOS run has
  exercised this code path.
* Anything else, a libc without the function, or a filesystem that refuses the flag: a refusal that says so. There is
  no fallback to a check followed by ``os.rename``, which could overwrite.

``publish_new_directory`` touches no pre-existing entry: an existing destination stays exactly as it was (same inode,
same contents) and the caller turns the ``FileExistsError`` into its own refusal and removes only its own staging.
``check_no_replace_support`` proves the platform and the filesystem before a long load or save, by one no-replace
rename between two names inside the caller's own staging directory. What this does NOT promise: any lock against an
input that is changed and then restored, or against a parent directory renamed while a writer works.
"""

from __future__ import annotations

import ctypes
import errno
import functools
import os
import sys
from pathlib import Path

from ludus_core.phases import Refusal

# <linux/fcntl.h> / glibc <bits/fcntl-linux.h>: the directory descriptor meaning "relative to the working directory".
AT_FDCWD = -100
# <linux/fs.h> and glibc <stdio.h>: renameat2's flag "don't overwrite newpath; EEXIST if it exists".
RENAME_NOREPLACE = 1 << 0
# Apple XNU bsd/sys/stdio.h: renamex_np's flag "fail with EEXIST if the destination exists".
RENAME_EXCL = 0x00000004
# What an existing destination looks like to a no-replace rename (EEXIST; ENOTEMPTY kept for a nonempty directory).
EXISTS_ERRNOS = (errno.EEXIST, errno.ENOTEMPTY)
# What an unsupported filesystem or kernel looks like: refused, never retried another way.
UNSUPPORTED_ERRNOS = (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)
PROBE_NAME = ".no-replace-probe"


class NoReplaceUnsupported(Refusal, RuntimeError):
    """This platform, its libc or the filesystem cannot rename without replacing; nothing is published another way."""


@functools.lru_cache(maxsize=1)
def _native():
    """The platform's no-replace rename as ``f(old: bytes, new: bytes) -> int`` (C's 0 or -1), or a refusal.

    Resolved once. ``use_errno=True`` gives ctypes a private copy of ``errno`` that ``_invoke`` reads straight after
    the call, before any other C call can change it.
    """
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)  # the process's own C library
        function = getattr(libc, "renameat2", None)
        if function is None:
            raise NoReplaceUnsupported("this C library has no renameat2 (glibc 2.28 or later provides it): a new "
                                       "directory cannot be published without the risk of replacing one, so nothing "
                                       "is published")
        function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        return lambda old, new: function(AT_FDCWD, old, AT_FDCWD, new, RENAME_NOREPLACE)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)  # libSystem
        function = getattr(libc, "renamex_np", None)
        if function is None:
            raise NoReplaceUnsupported("this macOS has no renamex_np (macOS 10.12 or later provides it): nothing is "
                                       "published")
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        return lambda old, new: function(old, new, RENAME_EXCL)
    raise NoReplaceUnsupported(f"publishing a new directory without replacing an existing one needs Linux renameat2 "
                               f"or macOS renamex_np, and this platform is {sys.platform!r}: nothing is published")


def require_platform() -> None:
    """Refuse now, before any long work, when this platform or its C library has no no-replace rename."""
    _native()


def _invoke(old: bytes, new: bytes) -> tuple[int, int]:
    """One no-replace rename: C's return value and the errno read immediately after it (the tests' injection seam)."""
    function = _native()
    ctypes.set_errno(0)
    result = function(old, new)
    return result, ctypes.get_errno()


def rename_no_replace(old: str | Path, new: str | Path) -> None:
    """Rename ``old`` to ``new`` only if ``new`` does not exist, atomically; never replaces anything.

    Raises ``FileExistsError`` when ``new`` exists (left untouched), ``NoReplaceUnsupported`` when the filesystem or
    kernel cannot do it, and ``OSError`` with the real errno for anything else.
    """
    result, err = _invoke(os.fsencode(old), os.fsencode(new))
    if result == 0:
        return
    if err in EXISTS_ERRNOS:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(old), None, str(new))
    if err in UNSUPPORTED_ERRNOS:
        raise NoReplaceUnsupported(f"the filesystem holding {Path(new).parent} refused a no-replace rename "
                                   f"({errno.errorcode.get(err, err)}: {os.strerror(err)}); a new directory cannot be "
                                   f"published there without the risk of replacing one, so nothing is published")
    raise OSError(err, os.strerror(err) if err else "the no-replace rename failed", str(old), None, str(new))


def check_no_replace_support(staging: Path) -> None:
    """Prove the no-replace rename works where ``staging`` (the caller's own, just made) lives, before long work.

    One rename of a fresh file between two names inside ``staging``, then the file is removed: nothing outside the
    caller's own staging directory is touched.
    """
    require_platform()
    first, second = Path(staging) / PROBE_NAME, Path(staging) / f"{PROBE_NAME}.renamed"
    first.touch(exist_ok=False)
    try:
        rename_no_replace(first, second)
    finally:
        for path in (first, second):
            if path.exists():
                path.unlink()


def publish_new_directory(staging: Path, target: Path) -> None:
    """Publish the caller's own ``staging`` directory as ``target``, which must not exist in any form.

    ``FileExistsError`` when something is at ``target`` (a file, a directory, a link, a broken link), left exactly as
    it was; the caller translates it into its refusal and removes its own staging. No fallback, no retry.
    """
    rename_no_replace(staging, target)
