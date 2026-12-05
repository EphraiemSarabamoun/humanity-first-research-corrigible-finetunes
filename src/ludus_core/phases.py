"""The refusal contract's one home: every command runs in two phases.

**Phase 1, validation** reads the command line, the files the user named and, on a resume, the
run directory, and builds everything that can be built without data or weights: every
configuration object, resolved name, path and range. It creates nothing and downloads
nothing. ANY exception it raises, whatever its type, is a refusal: one line on stderr,
``<program> <command>: refused: <why>``, exit code 2, nothing else printed. An exception the
project raised on purpose (a ``Refusal``) gives its own message; any other gives
``invalid input (<type>: <first line of its message>)``. So no input can produce a traceback
in this phase, by construction.

**Phase 2, the run.** A ``Refusal`` raised on purpose (a guard, a proof about the data that
fails, a frozen input that moved) ends with the same one line and exit code 2; output from
libraries may precede it. Anything else is a crash: its traceback and exit code 1.

``KeyboardInterrupt`` and ``SystemExit`` are never refusals: they pass through both phases
untouched (``--help`` still exits 0). ``LUDUS_TRACEBACK=1`` prints a refusal's traceback before
its line, for whoever is debugging. The names and the length limit are in ``policy.py``.

**Rendering the one line cannot itself escape**: an exception whose text method
raises anything, a ``BaseException`` included, is still refused in one line with exit code 2,
in validation and, for a ``Refusal``, in the run (``_reason``). Only the rendering is shielded.
**The exception's text is rendered inside the capture**: in validation the line is
built before the descriptors are restored (``_rendered``), so whatever a text method writes is
held with the rest of validation's output. The run is not captured, so this covers validation.

**Validation's output is captured at the file descriptor**,
so its one line (the refusal's, or the plan's line ``--check`` prints) is all a command says,
for every command of both pipelines. While ``validate`` runs, the process's standard output
and standard error (file descriptors 1 and 2) point at anonymous buffers: nothing any dependency
writes there, by any route, reaches the terminal (Python's own streams and its warnings, a
logging handler that kept the stream it was given at import, a C library's ``printf``, a child
process). The descriptors are restored before the line is printed, on every path (a refusal,
any exception, ``KeyboardInterrupt``). Python warnings need no handling of their own: Python
prints a warning to ``sys.stderr``, which in a command is descriptor 2, so the capture holds it
with everything else. Held is not lost: with ``LUDUS_TRACEBACK=1`` what was captured is shown
on stderr after the traceback (before the refusal's line, or before the ``--check`` line when
validation passes). When validation ends by ``KeyboardInterrupt`` or ``SystemExit`` (``--help``
printed its text and exits 0), what it wrote is written back where it was going, as if nothing
had held it. The run phase's output is never captured. Undoing the capture leaves the process as
it found it and defers interrupts: a SIGINT that arrives while it is
undone is held and delivered once the descriptors are back and the capture's own files are
closed (``_undo_capture``, ``_InterruptDeferral``).

**The stated limits**, what the capture and the one-line rule do not cover:

- *A thread that outlives validation.* Output is captured while validation runs. A
  thread that validation started and that is still alive afterwards writes to the terminal once
  the descriptors are restored: the library cannot hold the terminal for a thread it does not
  own without holding it for the run as well. No dependency of the pipelines does this today.
- *Interrupts that are not signals.* An exception injected by something other than
  a signal (a debugger, a tracing hook, another thread) is outside the rule. And the deferral is
  made only where Python allows a handler to be installed, the main thread of the main
  interpreter with a SIGINT handler Python can put back; elsewhere the undoing still runs
  to completion, holding what arrives. The handler goes in as the undoing's first act: an interrupt that
  Python handles before it (during validation) ends validation, as any interrupt does.
- *A command started without its standard streams.* If descriptor 1 or 2 is closed
  when a command starts, validation runs uncaptured and nothing is redirected. A line that cannot
  be written to a closed standard error is dropped, and the exit code stands.
- *The raw configuration API.* An exception that is not an ``Exception`` (an
  interrupt, an exit, or a class written to behave like one) passes through. Turning anything at
  all into the one line is ``run_command``'s job in validation.

Only what reaches descriptors 1 and 2 is held: where a host replaced ``sys.stdout``
or ``sys.stderr`` with an object of its own (a test runner does), what Python writes there goes
to that object.

**Commands send no usage telemetry**. The Hub client reports library usage when it
downloads (huggingface_hub 2.4 also fetches an "agent harness" registry to describe its caller).
``run_command`` turns that off at start, before validation, unless the user has set
``policy.HUB_TELEMETRY_ENV`` themselves (whatever its value: their choice stands), so nothing
about a run leaves the machine beyond the downloads it asks for.

The line is one line whatever the message holds (``one_line``, public so a pipeline makes its
``--check`` line by the same rule): its lines are joined with ``"; "``, any other character
that is not printable is written as an escape (``\\x1b``), and a message longer than
``policy.REFUSAL_MAX_CHARS`` characters is cut, ending with how much was cut, so that it is at
most that long with the mark included.

This module imports nothing of the library but its policy constants, so every module that
defines a refusal can import ``Refusal`` from it.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import signal
import sys
import tempfile
import threading
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import BinaryIO, TextIO, TypeVar

from ludus_core import policy

Plan = TypeVar("Plan")
T = TypeVar("T")


class Refusal(Exception):
    """An exception the project raises on purpose to refuse: the command ends with its message, exit code 2.

    The library's refusals derive from it as well as from what they always were
    (``ConfigError`` is still a ``ValueError``, ``GuardRefused`` and ``RunError`` still
    ``RuntimeError``s), so code that caught them before still does. A pipeline derives its own.
    """


class UsageRefused(Refusal, ValueError):
    """The command line asks for something the command cannot do (argparse's errors, through ``ArgumentParser``)."""


class ArgumentParser(argparse.ArgumentParser):
    """argparse, with a usage error raised as a ``UsageRefused`` instead of printed with the usage and exit 2.

    argparse would print two lines and call ``sys.exit(2)``, which phase 1 lets pass (a
    ``SystemExit`` is never a refusal); a command that parses its arguments in ``validate``
    with this parser gets the contract's one line instead. Subcommand parsers inherit the
    class. ``--help`` still prints the help and exits 0 on every parser that does not refuse: a
    subcommand whose ``refuse_with`` is set refuses even with ``--help``.

    ``refuse_with``, set on a subcommand's parser, is a refusal raised the moment argparse selects that subcommand,
    however the command line spells it (a leading ``--`` included), before any of its arguments is read.
    """

    refuse_with: str | None = None

    def error(self, message: str):
        raise UsageRefused(f"{message} (see {self.prog} --help)")

    def parse_known_args(self, args=None, namespace=None):
        """argparse's parse, unless this parser is a subcommand that refuses (``refuse_with``)."""
        if self.refuse_with is not None:
            raise UsageRefused(self.refuse_with)
        return super().parse_known_args(args, namespace)


def run_command(
    program: str,
    command: str | None,
    validate: Callable[[], Plan],
    execute: Callable[[Plan], int],
    *,
    stderr: TextIO | None = None,
) -> int:
    """Run one command under the refusal contract; return its exit code.

    ``validate()`` is phase 1: it returns the plan, everything the run needs, built and
    checked. It runs with the process's standard output and standard error captured
    (``_output_captured``), so it prints nothing of its own. Any exception from it but
    ``KeyboardInterrupt`` and ``SystemExit`` is a refusal (exit code 2, one line), rendered while
    the capture still holds (what the exception's text method writes is held with the
    rest of validation's output), and ``execute`` is not called; those two pass through untouched, after what validation wrote is written back
    (``--help``'s text). ``execute(plan)`` is phase 2, never captured: its return value is the
    exit code; a ``Refusal`` from it is a refusal too; any other exception propagates untouched, a
    crash. ``command`` is the subcommand as the user named it, or None when there is none (or the
    command line did not get that far): the line then starts ``<program>: refused:``. ``stderr`` is
    where the line goes (``sys.stderr`` when None), and where what validation wrote is shown under
    ``LUDUS_TRACEBACK=1``. Before anything else it turns the Hub client's usage telemetry off
    (``_hub_telemetry_off``).
    """
    _hub_telemetry_off()
    captured = _Captured()
    refusal: _Rendered | None = None
    try:
        with _output_captured(captured):
            try:
                plan = validate()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as err:  # phase 1: whatever it is, it is a refusal
                refusal = _rendered(err)  # inside the capture, which holds what a text method writes
    except (KeyboardInterrupt, SystemExit):
        captured.write_back()
        raise
    if refusal is not None:
        return _refuse(program, command, refusal, stderr, captured)
    if _traceback_asked() and _writable(_stream(stderr)):
        _dropped_if_broken(captured.show, _where(program, command), _stream(stderr))
    try:
        return execute(plan)
    except Refusal as err:  # phase 2: only what the project raised on purpose; the run is never captured
        return _refuse(program, command, _rendered(err), stderr)


def _hub_telemetry_off() -> bool:
    """Turn the Hub client's usage telemetry off for this process unless the user has set the switch; True if it did.

    Every command, at start. The switch is ``policy.HUB_TELEMETRY_ENV`` in the
    environment, so the run's own processes (data workers) inherit it. huggingface_hub reads it
    once, when it is imported, into ``huggingface_hub.constants`` (which transformers and
    datasets consult), so when the client is already imported its constant is set too. A switch
    the user set, to any value, is theirs and is left as it is.
    """
    if policy.HUB_TELEMETRY_ENV in os.environ:
        return False
    os.environ[policy.HUB_TELEMETRY_ENV] = policy.HUB_TELEMETRY_OFF
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:  # imported before the command started: it read the environment already
        constants.HF_HUB_DISABLE_TELEMETRY = True
    return True


@dataclass
class _Captured:
    """What validation wrote to the process's standard output and standard error (bytes, as written)."""

    stdout: bytes = b""
    stderr: bytes = b""

    def show(self, where: str, stream: TextIO) -> None:
        """Write what was captured to ``stream`` for whoever is debugging (``LUDUS_TRACEBACK=1``), each channel headed."""
        for name, data in (("standard output", self.stdout), ("standard error", self.stderr)):
            if data:
                text = data.decode("utf-8", errors="replace")
                stream.write(f"{where}: {_CAPTURED_HEADER.format(name=name)}\n{text}")
                if not text.endswith("\n"):
                    stream.write("\n")
        stream.flush()

    def write_back(self) -> None:
        """Write what was captured to the descriptors it was written to: validation ended without a refusal to give."""
        for fd, data in ((1, self.stdout), (2, self.stderr)):
            _write_all(fd, data)


# The line that heads each captured channel when LUDUS_TRACEBACK=1 shows it.
_CAPTURED_HEADER = "validation wrote this to {name} (captured; shown because LUDUS_TRACEBACK=1):"


@contextlib.contextmanager
def _output_captured(captured: _Captured) -> Iterator[_Captured]:
    """Point descriptors 1 and 2 at anonymous buffers inside the block; restore them and fill ``captured`` after.

    Capture, not filtering, so a channel nobody listed cannot leak. Python's and the
    C library's buffers are flushed first (what was written before validation goes where it was
    going) and again at the end (what validation wrote lands in the buffers). A buffer is an
    anonymous file (``_anonymous_file``), not a pipe: nothing has to drain it while validation
    runs, and a child process that outlives validation writes into it harmlessly. A
    command started without its standard streams (descriptor 1 or 2 not open) is not captured at
    all, and nothing is redirected: a copy of the open one would take the closed one's number
    (``os.dup`` gives the lowest free descriptor) and be taken for it. Undoing the
    capture runs on every path, including an exception and ``KeyboardInterrupt``, and is finished
    whatever arrives while it runs (``_undo_capture``). It puts back what each
    descriptor pointed at and whether a child process inherited it (``_Saved``).
    """
    if not (_is_open(1) and _is_open(2)):  # started without its standard streams, so not captured
        yield captured
        return
    _flush_all()
    deferral = _InterruptDeferral()
    saved: dict[int, _Saved] = {}
    buffers: dict[int, BinaryIO] = {}
    try:
        for fd in (1, 2):
            copy = _copy_of(fd)
            if copy is None:  # not open: nothing written there reaches a terminal
                continue
            saved[fd] = _Saved(copy, os.get_inheritable(fd))
            buffers[fd] = _anonymous_file()
            os.dup2(buffers[fd].fileno(), fd)
        yield captured
    finally:
        # The undoing's first act is to hold SIGINT, and it is done here, inline, so that
        # no Python function is entered between the end of validation and the handler going in:
        # Python runs a signal's handler at its next check, and from here that is this handler.
        if deferral.allowed:
            deferral.previous = signal.signal(signal.SIGINT, deferral.record)
        _undo_capture(saved, buffers, captured, deferral)


@dataclass
class _Saved:
    """A descriptor as the capture found it: a copy of it to point it back at, and whether a child process inherited it.

    ``os.dup2`` makes its target inheritable unless told otherwise, so restoring
    without the flag would leave a descriptor the host had made non-inheritable inheritable by
    every child it starts after the command validated.
    """

    copy: BinaryIO
    inheritable: bool


def _is_open(fd: int) -> bool:
    """Whether descriptor ``fd`` is open: a closed one cannot even be asked about (``os.fstat`` fails)."""
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


def _writable(stream: TextIO | None) -> bool:
    """Whether a line can be written to ``stream``: there is one and, when it is a descriptor's, that descriptor is open.

    A line that cannot be written to a closed standard error is dropped. Writing it to
    the stream anyway would only leave it in the stream's buffer, to come out later if the host
    opens the descriptor again. A stream with no descriptor (a test's ``StringIO``) is writable.
    """
    if stream is None:  # Python started without a standard error: sys.stderr is None
        return False
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):  # io.UnsupportedOperation is both of the last two
        return True
    return _is_open(fd)


def _copy_of(fd: int) -> BinaryIO | None:
    """A copy of descriptor ``fd``, to point it back at later, as a file object; None when ``fd`` is not open.

    A file object and not a bare number so that closing it is safe to retry (``_undo_capture``):
    closing a closed file object closes nothing, where ``os.close`` called twice could close a
    descriptor that another file was given in between. Nothing is ever written through it, and
    opening a descriptor this way neither truncates nor seeks.
    """
    try:
        copy = os.dup(fd)
    except OSError:
        return None
    return open(copy, "wb", buffering=0)


def _anonymous_file() -> BinaryIO:
    """A file with no name to hold captured output: a memory file where the system has one, else an unlinked temporary file."""
    if hasattr(os, "memfd_create"):
        try:
            return open(os.memfd_create("ludus-validation-output", os.MFD_CLOEXEC), "w+b", buffering=0)
        except OSError:  # a kernel or sandbox without memfd: the temporary file below
            pass
    return tempfile.TemporaryFile(buffering=0)


def _undo_capture(saved: dict[int, _Saved], buffers: dict[int, BinaryIO], captured: _Captured,
                  deferral: _InterruptDeferral | None = None) -> None:
    """Undo the capture: flush, point 1 and 2 back, close the copies, read and close the buffers; then deliver what arrived.

    An interrupt (SIGINT) is held while this runs and delivered once the descriptors
    are back and the capture's own files are closed, so there is no point between two steps at
    which one can land. ``deferral`` was installed as the undoing's first act (in
    ``_output_captured``, inline) where Python allows it, the main thread; it is put back here,
    after the last step, and a recorded interrupt is then delivered to the handler that was
    there before (``KeyboardInterrupt``, by default), which ends the command.

    Whatever else arrives (an exception another signal's handler raises; or, off the
    main thread, an interrupt) does not cut the undoing short either. Each step is run to
    completion through ``_Held.finish``, and the first exception that arrived is raised only once
    every step is done: the terminal has its descriptors back, the capture's own files are closed
    (none is left for a retained traceback to keep open), and what validation wrote is in
    ``captured``, so ``run_command`` can still write it back after an interrupt.
    """
    held = _Held()
    held.finish(_flush_all)
    for fd, state in saved.items():
        held.finish(_point_back, fd, state)
    for state in saved.values():
        held.finish(state.copy.close)
    captured.stdout = held.finish(_read_back, buffers.get(1)) or b""
    captured.stderr = held.finish(_read_back, buffers.get(2)) or b""
    for buffer in buffers.values():
        held.finish(buffer.close)
    if deferral is not None:
        held.finish(deferral.restore)
        deferral.deliver(held)
    held.raise_first()


class _InterruptDeferral:
    """SIGINT held while the capture is undone, then delivered to the handler that was there before.

    Made before validation runs, so that installing it, the undoing's first act, calls no Python
    code of its own (``_output_captured`` installs ``record`` inline). Only where Python allows a
    handler to be installed and put back (``allowed``): the main thread of the main interpreter,
    with a SIGINT handler Python knows (one installed from C cannot be put back). Elsewhere the
    undoing still runs to completion, holding what arrives. Not a signal mask: a signal delivered
    to another thread would still raise in the main one; a handler is what Python consults.
    """

    def __init__(self) -> None:
        self.allowed = _deferral_allowed()
        self.previous = None  # the handler ``record`` replaced, once installed
        self.recorded = False

    def record(self, signum: int, frame) -> None:
        """The SIGINT handler while the undoing runs: note that an interrupt arrived, and raise nothing."""
        self.recorded = True

    def restore(self) -> None:
        """Put the previous SIGINT handler back; repeating it changes nothing."""
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)

    def deliver(self, held: _Held) -> None:
        """Deliver a recorded interrupt now, to the handler put back; what it raises ends the command.

        It is raised again (``signal.raise_signal``), so the handler the host had decides: Python's
        default raises ``KeyboardInterrupt``, an ignored SIGINT stays ignored, the host's own
        handler runs. An exception the undoing held as well becomes the interrupt's context.
        """
        if not self.recorded:
            return
        self.recorded = False
        try:
            signal.raise_signal(signal.SIGINT)
        except BaseException as err:
            if held.first is not None and err.__context__ is None:
                err.__context__ = held.first
            raise


def _deferral_allowed() -> bool:
    """Whether this thread may install a SIGINT handler and put the current one back: the main thread of the main interpreter.

    The current handler is installed again, unchanged, to ask: ``signal.signal`` refuses with a
    ``ValueError`` anywhere else (a thread, a subinterpreter). A handler Python does not know
    (``getsignal`` gives None: installed from C) could not be put back, so it is not replaced.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        current = signal.getsignal(signal.SIGINT)
        if current is None:
            return False
        signal.signal(signal.SIGINT, current)
    except (ValueError, OSError):
        return False
    return True


class _Held:
    """The first exception that arrived while the capture was being undone, held until the undoing is done."""

    def __init__(self) -> None:
        self.first: BaseException | None = None

    def finish(self, step: Callable[..., T], *args) -> T | None:
        """Run ``step(*args)`` until it completes and return its value; hold the first exception that interrupts it.

        Every step it runs is safe to repeat (``os.dup2`` onto the same descriptor, closing a
        file object, reading a buffer from its start, flushing), so an interrupted step is run
        again. At most ``policy.CAPTURE_UNDO_ATTEMPTS`` times: a step that can never succeed must
        not hang the command; it then gives None.
        """
        for _ in range(policy.CAPTURE_UNDO_ATTEMPTS):
            try:
                return step(*args)
            except BaseException as err:  # noqa: BLE001 - whatever arrives, the undoing goes on
                if self.first is None:
                    self.first = err
        return None

    def raise_first(self) -> None:
        """Raise the exception held, if one arrived."""
        if self.first is not None:
            raise self.first


def _point_back(fd: int, state: _Saved) -> None:
    """Point descriptor ``fd`` back at what it was before the capture, inherited by a child process exactly as it was."""
    os.dup2(state.copy.fileno(), fd, inheritable=state.inheritable)


def _read_back(buffer: BinaryIO | None) -> bytes:
    """Everything written to a capture buffer, from its start (the buffer stays open; ``_undo_capture`` closes it)."""
    if buffer is None:
        return b""
    buffer.seek(0)
    return buffer.read()


def _flush_all() -> None:
    """Flush Python's standard streams and the C library's ``stdio`` buffers, best effort, so bytes land where they were going."""
    for stream in {id(s): s for s in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__) if s is not None}.values():
        try:
            stream.flush()
        except (OSError, ValueError):  # closed, or a broken pipe: nothing more to flush there
            pass
    libc = _c_library()
    if libc is not None:
        libc.fflush(None)


@functools.cache
def _c_library():
    """The C library of this process (for ``fflush(NULL)``), or None where it cannot be had."""
    try:
        import ctypes

        return ctypes.CDLL(None)
    except (OSError, TypeError, AttributeError):  # no dlopen(NULL) here (Windows): Python's own flush must do
        return None


def _write_all(fd: int, data: bytes) -> None:
    """Write ``data`` to descriptor ``fd`` whole, best effort (a closed or broken descriptor drops it)."""
    view = memoryview(data)
    while view:
        try:
            view = view[os.write(fd, view):]
        except OSError:
            return


def _traceback_asked() -> bool:
    """Whether the user asked for a refusal's traceback and validation's captured output (``LUDUS_TRACEBACK=1``)."""
    return os.environ.get(policy.REFUSAL_TRACEBACK_ENV) == "1"


def _stream(stderr: TextIO | None) -> TextIO:
    """Where a command's line goes: the stream given, or ``sys.stderr`` as it is now (after the capture)."""
    return stderr if stderr is not None else sys.stderr


def _where(program: str, command: str | None) -> str:
    """The name a line starts with: ``<program> <command>``, or the program alone."""
    return f"{program} {command}" if command else program


@dataclass(frozen=True)
class _Rendered:
    """A refusal made ready to write: its line's reason (one line already) and, under ``LUDUS_TRACEBACK=1``, its traceback."""

    reason: str
    traceback: str | None = None


def _rendered(err: BaseException) -> _Rendered:
    """Render ``err`` for its refusal now; nothing in it escapes, whatever ``err``'s text method does.

    In validation this runs while the capture still holds, so what a text method
    writes to the descriptors is held with the rest of validation's output (and shown with
    ``LUDUS_TRACEBACK=1``), not printed beside the line. A refusal of the run is rendered when it
    is written, uncaptured, as the run is.
    """
    return _Rendered(one_line(_reason(err)), _traceback_text(err) if _traceback_asked() else None)


def _traceback_text(err: BaseException) -> str:
    """``err``'s traceback as ``traceback.print_exception`` would print it; its frames alone when its text method fails."""
    try:
        return "".join(traceback.format_exception(type(err), err, err.__traceback__))
    except BaseException:  # noqa: BLE001 - the traceback module renders the text and lets a BaseException out
        frames = "".join(traceback.format_tb(err.__traceback__))
        return f"Traceback (most recent call last):\n{frames}{policy.REFUSAL_UNSHOWN.format(name=type(err).__name__)}\n"


# Where this process also records its refusal's line, set by a worker's entry point (``record_refusals``);
# None in every other process.
_REFUSAL_RECORDER: Callable[[str], None] | None = None


def record_refusals(recorder: Callable[[str], None] | None) -> None:
    """Have every refusal of this process handed, as its one line, to ``recorder`` in place of being written.

    For a worker of several: its entry point sets a recorder that writes the line where its
    supervisor will read it, durably, so the supervisor can tell a refusal from a crash whatever order the
    workers end in and whatever their exit codes, and prints the deciding line itself, once. A recorder returns
    True when it recorded the line; then this process does not write it, so the line can neither be lost when the
    worker dies between recording and printing nor appear twice. A recorder that fails, or returns anything else,
    recorded nothing: the line is written here as without one, and the supervisor falls back to the exit code.
    None removes it.
    """
    global _REFUSAL_RECORDER
    _REFUSAL_RECORDER = recorder


def _refuse(program: str, command: str | None, refusal: _Rendered, stderr: TextIO | None,
            captured: _Captured | None = None) -> int:
    """Record the refusal (``record_refusals``), else write it, and return exit code 2; under ``LUDUS_TRACEBACK=1`` its traceback, then what validation wrote, first.

    A refusal its recorder recorded is not written (the supervisor prints it, once); its traceback
    still is, under ``LUDUS_TRACEBACK=1``. When the line cannot be written (standard error closed, or
    broken while writing), it is dropped, and the exit code stands.
    """
    stream, where = _stream(stderr), _where(program, command)
    recorded = _recorded(_refusal_line(where, refusal))
    if _writable(stream):
        _dropped_if_broken(_write_refusal, stream, where, refusal, captured, not recorded)
    return 2


def _recorded(line: str) -> bool:
    """Hand the refusal's line to this process's recorder, if one is set: True when it recorded it (``record_refusals``).

    Any failure of the recorder is ignored and counts as no record, so the line is then written as without one.
    """
    if _REFUSAL_RECORDER is None:
        return False
    try:
        return _REFUSAL_RECORDER(line) is True
    except Exception:  # noqa: BLE001 - the record is a hint for a supervisor; the refusal itself must stand
        return False


def _refusal_line(where: str, refusal: _Rendered) -> str:
    """A refusal's one line, without its line feed: what is written and what is recorded."""
    return f"{where}{policy.REFUSED_MARKER}{refusal.reason}"


def _write_refusal(stream: TextIO, where: str, refusal: _Rendered, captured: _Captured | None, line: bool = True) -> None:
    """Write a refusal's line to ``stream`` (not when ``line`` is False: it was recorded); under ``LUDUS_TRACEBACK=1`` its traceback, then what validation wrote, first."""
    if refusal.traceback is not None:
        stream.write(refusal.traceback)
        if captured is not None:
            captured.show(where, stream)
    if line:
        stream.write(_refusal_line(where, refusal) + "\n")
    stream.flush()


def _dropped_if_broken(write: Callable[..., None], *args) -> None:
    """Run ``write(*args)``; a stream that breaks while it writes (``OSError``, or ``ValueError`` once closed) drops what it had."""
    try:
        write(*args)
    except (OSError, ValueError):
        pass


def _reason(err: BaseException) -> str:
    """What a refusal says; it never raises, whatever ``err`` does.

    The words are ``_worded(err)``'s. Rendering runs on an exception that may be hostile, and an
    escape from here would turn the refusal into a traceback and exit code 1, so it is shielded
    as a whole: if anything in it raises, a ``BaseException`` included, the reason is the fixed
    ``policy.REFUSAL_UNRENDERABLE``. Only the rendering is shielded: a ``KeyboardInterrupt`` or
    ``SystemExit`` that validation itself raised never gets here (``run_command`` lets it pass).
    """
    try:
        return _worded(err)
    except BaseException:  # noqa: BLE001 - rendering the one line cannot itself escape
        return policy.REFUSAL_UNRENDERABLE


def _worded(err: BaseException) -> str:
    """A refusal's words: a ``Refusal``'s own message, or ``invalid input (<type>: <first line>)``."""
    text, name = _text(err), str.__str__(type(err).__name__)
    if isinstance(err, Refusal):
        return text if text.strip() else name
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    shown = f"{policy.REFUSAL_INVALID_INPUT} ({name}"
    return f"{shown}: {first})" if first else f"{shown})"


def _text(err: BaseException) -> str:
    """``str(err)`` as a plain ``str``, or a stand-in when the exception cannot say what it is.

    Its text method may raise anything, a ``BaseException`` included, or return a
    subclass of ``str`` whose own methods misbehave; ``str.__str__`` copies the text into a plain
    ``str``, so what follows works on characters only.
    """
    try:
        return str.__str__(str(err))
    except BaseException:  # noqa: BLE001 - whatever the text method raises, the line is still made
        return policy.REFUSAL_UNSHOWN.format(name=type(err).__name__)


def one_line(text: str, *, cut: bool = True) -> str:
    """``text`` as one printable line of at most ``policy.REFUSAL_MAX_CHARS`` characters: the contract's one-line rule.

    Every refusal's line is made by it, and a pipeline makes its ``--check`` line by it too,
    so a path or a value the user typed with a line break or a control character
    in it cannot break either line. The rule: the text's lines, each stripped, empty ones
    dropped, are joined with ``"; "`` (every line break Python knows counts, ``\\r\\n``, ``\\x0b``,
    ``\\x0c``, ``\\x1c`` to ``\\x1e``, ``\\x85``, ``\\u2028`` and ``\\u2029`` included); any other
    character that is not printable is written as its escape (a tab as ``\\t``, ESC as
    ``\\x1b``); and a result longer than ``policy.REFUSAL_MAX_CHARS`` characters is cut so that,
    with the ``... (N more characters)`` it then ends with, it is at most that long (``_cut``).
    Text with nothing to show gives an empty string.

    ``cut=False`` leaves the length alone: ``config.ConfigError`` makes its message one line
    that way, so that a message wrapped in another is cut once, by the refusal's line, and the
    count it gives is the count of what was cut.
    """
    joined = "; ".join(line.strip() for line in text.splitlines() if line.strip())
    shown = "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in joined)
    if cut and len(shown) > policy.REFUSAL_MAX_CHARS:
        shown = _cut(shown, policy.REFUSAL_MAX_CHARS)
    return shown


def _cut(text: str, limit: int) -> str:
    """``text`` cut so that it and its mark (``policy.REFUSAL_CUT_MARK``) are at most ``limit`` characters together.

    The mark counts exactly the characters removed, and the limit holds for the text and its mark
    together. Its length depends on that count, so the text kept is found in
    two steps: a mark sized for the whole text's length is never shorter than the real one, which
    gives a length that fits; then one more character is kept while the result still fits (a few
    steps at most, one per digit the count loses), so a cut message is exactly ``limit`` long.
    """

    def mark(keep: int) -> str:
        return policy.REFUSAL_CUT_MARK.format(count=len(text) - keep)

    keep = max(0, limit - len(policy.REFUSAL_CUT_MARK.format(count=len(text))))
    while keep < len(text) and keep + 1 + len(mark(keep + 1)) <= limit:
        keep += 1
    return text[:keep] + mark(keep)
