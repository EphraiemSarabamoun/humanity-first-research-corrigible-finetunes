"""One process per card: the one home for starting and supervising a stage's workers.

A command validates and admits every card in its own process (phase 1 unchanged, nothing
created; ``guards.admit_cards``), then calls ``run_workers`` with the admitted cards, the module
each worker runs and its arguments. With one card it starts nothing and says so
(``WorkersEnded.in_process``): the stage runs in the command's own process, as always. With
several it starts one worker per card, waits, and returns the command's exit code under the
refusal contract:

* every worker ends 0 (or the first worker ends 0, the run done or stopped by its STOP file, and
  the others are ended): exit code 0;
* any worker's refusal: its one line, once, and exit code 2. A refusal is what a worker RECORDED:
  the supervisor gives each worker a file of its own in a
  private folder (``refusal_path``; mode 700), the worker's entry point writes its refusal's line
  there durably before it exits (the entry module, ``WORKER_ENTRY``), and the supervisor reads the records only
  once every worker has ended or been ended (``read_refusals``, ``classify``). A recorded refusal is a
  refusal whatever the exit codes and in whatever order the workers ended (a refusing worker slow to
  exit beside a peer that crashes at once on the lost connection is a refusal); with several, the
  first worker's own wins, else the lowest rank's. Without a record, a worker's exit code 2 is
  a refusal only when it arrived before the rest were ended (``decide``). The settle window
  (``policy.WORKER_SETTLE_SECONDS``) is only how long the supervisor waits before it ends the rest;
  no classification reads a clock. The folder is removed on every path out;
* a crash (any other end): the failing worker's traceback and exit code 1;
* an interrupt (Ctrl-C at the command, or a worker ended by SIGINT): every worker is asked to stop;
  exit code 0 when the first worker stopped cleanly, else ``policy.EXIT_INTERRUPTED`` (130). A stop asked by a
  signal to the command: the first SIGINT or SIGTERM is passed to every
  worker once, as the agreed stop, and the supervisor waits for the workers to carry it out (a save and its stamp
  can take minutes on a large model), up to one limit (``policy.WORKER_STOP_LIMIT_SECONDS`` unless the caller gives
  ``stop_limit_seconds``) that no signal shortens; past it the workers are ended, exit code 130, the run failed,
  and one line names the limit. While the workers carry it out, one line a minute
  (``policy.WORKER_STOP_PROGRESS_SECONDS``) says that a stop is in progress, how long since it was asked and how long
  the limit still allows. A second SIGINT or SIGTERM kills nothing: it says that a stop is in progress, how
  long it may still take, and that SIGQUIT forces an end. SIGQUIT kills every worker at once: exit code
  ``policy.EXIT_FORCED`` (131), the run failed (outcome ``forced``);
* and no worker outlives the command, on any path (``_end_all``; a worker also dies with the
  command if the command is killed, through its entry module).

The first worker's output goes straight to the command's own standard output and error (only it
writes: the run directory, checkpoints, metrics, ``final/``; ``is_first_worker``). The others'
standard error is kept, and shown only when it is the reason the command ended.

**How the workers are started: our own launcher, writing torch's launcher's environment.**
Read in the installed torch 2.12 and accelerate 1.16. torch's own launcher (``torchrun``,
``torch.distributed.run``) turns any worker's failure into its own ``ChildFailedError``: exit
code 1 and a report of several lines, so a refusal's exit code 2 and its one line are lost, and
it is a supervisor of its own the refusal contract cannot reach. So this module starts the
workers itself and writes the environment torchrun writes (``distributed_environment``):
``RANK`` and ``LOCAL_RANK`` (the worker's number; one machine, so they are equal), ``WORLD_SIZE``
and ``LOCAL_WORLD_SIZE`` (how many), ``MASTER_ADDR`` and ``MASTER_PORT`` (where the first worker
listens; a port the kernel chose, which the supervisor holds while the workers run and tries again when the first
worker finds it taken: ``take_port``), ``OMP_NUM_THREADS`` 1 when the user has not set it
(torchrun's default), and ``CUDA_VISIBLE_DEVICES`` the admitted cards in order. That is what the
installed libraries need to see to train distributed:

* accelerate's ``PartialState`` (which the transformers ``Trainer`` and TRL's ``GRPOTrainer``
  build their device and process group from, through ``TrainingArguments``) takes a set
  ``LOCAL_RANK`` as a distributed launch: on cards it starts NCCL with ``init_process_group``'s
  ``env://`` (``RANK``, ``WORLD_SIZE``, ``MASTER_ADDR``, ``MASTER_PORT``) and puts worker ``i`` on
  ``cuda:i``, the ``i``-th visible card (``local_process_index % device_count``), which is why every
  worker sees all the admitted cards; on the cpu (``TrainingArguments(use_cpu=True)``, the tests)
  it starts gloo when ``WORLD_SIZE`` is above 1;
* the ``Trainer`` then wraps the model in ``DistributedDataParallel`` and averages gradients across
  the workers; ``TrainingArguments.world_size`` is the worker count;
* ``GRPOTrainer``'s configuration checks its batch against that count: the generation batch
  divisible by ``per_device_train_batch_size * world_size`` and by ``num_generations``, the global
  batch (``world_size * per_device_train_batch_size * gradient_accumulation_steps``) by
  ``num_generations``.

Which examples each worker trains on in a step is ``ludus_core.step_split``'s, not the libraries'
sampler. The helpers ``worker_rank``, ``worker_count``, ``local_rank`` and ``is_first_worker``
answer "which worker am I, of how many, am I the first" from that environment, importing nothing
(no torch): outside a worker they say 0, 1, 0 and True.

One machine only: every worker runs here, and ``MASTER_ADDR`` is this machine. Cards on several
machines are not built.

**In this snapshot** the worker entry module that ``WORKER_ENTRY`` names is not included. A one-card run, which
starts no worker (``WorkersEnded.in_process``), is unaffected; a run on several cards cannot start its workers.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import stat
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from ludus_core import policy

WORKER_ENTRY = "ludus_core._worker"  # the module a worker starts with (python -m); not part of this snapshot
REFUSED_EXIT = 2  # the refusal contract's exit code for a refusal
SIGINT_EXITS = (-signal.SIGINT, 128 + signal.SIGINT)  # how a process ended by SIGINT, or Python's KeyboardInterrupt, ends


# ---------------------------------------------------------------------------------------
# Which worker am I (no torch)
# ---------------------------------------------------------------------------------------


def worker_rank() -> int:
    """This process's worker number, 0 for the first (``RANK``); 0 outside a run of several workers."""
    return _env_int(policy.WORKER_RANK_ENV, 0)


def local_rank() -> int:
    """This worker's card on this machine, ``cuda:<local_rank>`` (``LOCAL_RANK``); 0 outside a run of several workers."""
    return _env_int(policy.WORKER_LOCAL_RANK_ENV, 0)


def worker_count() -> int:
    """How many workers the run has (``WORLD_SIZE``); 1 outside a run of several workers."""
    return _env_int(policy.WORKER_COUNT_ENV, 1)


def is_first_worker() -> bool:
    """True in the worker that writes (the run directory, checkpoints, metrics, ``final/``), and in a run of one process."""
    return worker_rank() == 0


def _env_int(name: str, default: int) -> int:
    """A worker variable as a whole number; unset is ``default``, anything that is not a whole number is an error."""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    if not value.isdigit():
        raise ValueError(f"{name}={value!r} is not a whole number: this is not a worker run as ludus_core.workers starts one")
    return int(value)


# ---------------------------------------------------------------------------------------
# The environment a worker gets (pure)
# ---------------------------------------------------------------------------------------


def distributed_environment(rank: int, workers: int, port: int, visible_devices: str) -> dict[str, str]:
    """The variables worker ``rank`` of ``workers`` gets, as torchrun writes them, with the admitted cards visible in order."""
    return {
        policy.WORKER_RANK_ENV: str(rank),
        policy.WORKER_LOCAL_RANK_ENV: str(rank),
        policy.WORKER_COUNT_ENV: str(workers),
        policy.WORKER_LOCAL_COUNT_ENV: str(workers),
        policy.WORKER_MASTER_ADDR_ENV: policy.WORKER_MASTER_ADDR,
        policy.WORKER_MASTER_PORT_ENV: str(port),
        "CUDA_VISIBLE_DEVICES": visible_devices,
    }


def visible_devices(cards: Sequence) -> str:
    """``CUDA_VISIBLE_DEVICES`` for the workers: the admitted cards' UUIDs in order, or empty for the cpu (no card visible)."""
    kinds = {card.type for card in cards}
    if len(kinds) != 1:
        raise ValueError(f"the workers' cards must all be of one kind, got {sorted(kinds)}")
    if kinds == {"cpu"}:
        return ""
    return ",".join(card.uuid for card in cards)


def free_port() -> int:
    """A TCP port free on this machine now, released at once (``run_workers`` takes and holds one, ``take_port``)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((policy.WORKER_MASTER_ADDR, 0))
        return probe.getsockname()[1]


def take_port() -> socket.socket:
    """Take a TCP port for the workers' meeting (``MASTER_PORT``) and hold it while they run; the caller closes the socket once every worker has ended.

    The port is chosen by the kernel and bound with ``SO_REUSEADDR`` but not listened on. While it is held no other
    process can bind it (a bind without ``SO_REUSEADDR`` fails) or be given it as an ephemeral port, and the first
    worker's process-group store, which binds with ``SO_REUSEADDR`` and listens, still can: measured with torch 2.12
    (both ``TCPStore`` backends and gloo's ``env://`` rendezvous on a port held so). A process that binds it with
    ``SO_REUSEADDR`` and listens first still takes it; the first worker finds that out before anything is created
    (``meeting_port_taken``), and the command tries another port.
    """
    held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        held.bind((policy.WORKER_MASTER_ADDR, 0))
    except BaseException:
        held.close()
        raise
    return held


def meeting_port_taken() -> bool:
    """In the first worker of several, before its stage runs: True when it could not listen on the meeting port
    (another process listens there), as its process-group store would find later, after the run was created.

    Binds ``MASTER_ADDR``/``MASTER_PORT`` with ``SO_REUSEADDR`` as torch's store does, listens, and lets go at once.
    False in any other worker, in a run of one process, or without a port in the environment."""
    port = os.environ.get(policy.WORKER_MASTER_PORT_ENV, "")
    if worker_count() <= 1 or worker_rank() != 0 or not port.isdigit():
        return False
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((os.environ.get(policy.WORKER_MASTER_ADDR_ENV, policy.WORKER_MASTER_ADDR), int(port)))
        probe.listen(1)
        return False
    except OSError:
        return True
    finally:
        probe.close()


# ---------------------------------------------------------------------------------------
# How the workers ended (pure)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkersEnded:
    """How a stage's workers ended, and the command's exit code under the refusal contract.

    ``started`` is how many workers ran; 0 means one card, and the caller runs the stage in its
    own process (``in_process``; ``exit_code`` is then None). ``outcome`` is ``in_process``,
    ``done``, ``refused``, ``crashed``, ``interrupted`` or ``forced`` (SIGQUIT); ``worker`` the worker whose end decided
    it, and ``reason`` its refusal's line (the line it recorded) or what ended it, for the run's own
    record. ``exit_codes`` is each worker's exit code by rank, as it ended (a negative number is the
    signal that ended it); ``refusals`` the folder the workers recorded refusals in, removed by then.
    ``report`` is what the supervisor says about the end (a refusal's line, a crash's tracebacks; empty
    when nothing need be said), and ``said`` whether ``run_workers`` already wrote it: a command that
    called it with ``say=False`` writes it itself (``runs.record_workers_end``), after deciding whether
    the run was ever created. ``signal`` is the signal to the command
    that asked for the end, by name: ``SIGQUIT`` when it was forced, else the first SIGINT or SIGTERM
    the command received; None when none came. The line of a run never created names it.
    """

    started: int
    exit_code: int | None
    outcome: str
    worker: int | None = None
    reason: str | None = None
    exit_codes: tuple[int, ...] = ()
    refusals: str | None = None
    report: str = ""
    said: bool = True
    signal: str | None = None

    @property
    def in_process(self) -> bool:
        """True when no worker was started: one card, the stage runs in the calling process."""
        return self.started == 0


def decide(exits: Mapping[int, int], order: Sequence[int], interrupted: bool) -> tuple[str, int | None, int]:
    """What ended a run of several workers, from the exit codes seen so far (worker -> code, in the order seen).

    By priority, since one worker's failure is often followed by its consequences in the others (a
    lost connection to a worker that ended): a refusal (exit code 2) by any worker, the first
    worker's own when it refused, is a refusal; else the first worker's clean end (0) is the
    run's end, done or stopped; else an interrupt (the command's, or a worker ended by SIGINT); else
    a crash, the first seen. Returns the outcome, the deciding worker, and the exit code.
    """
    refusals = [w for w in order if exits[w] == REFUSED_EXIT]
    if refusals:
        return "refused", 0 if 0 in refusals else refusals[0], REFUSED_EXIT
    if exits.get(0) == 0:
        return "done", 0, 0
    sigint = [w for w in order if exits[w] in SIGINT_EXITS]
    if interrupted or sigint:
        return "interrupted", sigint[0] if sigint else None, policy.EXIT_INTERRUPTED
    crashes = [w for w in order if exits[w] != 0]
    return "crashed", crashes[0], 1


def classify(recorded: Mapping[int, str], by_exit_codes: tuple[str, int | None, int]) -> tuple[str, int | None, int]:
    """What ended a run once every worker has ended: a recorded refusal first, else the exit codes' outcome (``decide``).

    ``recorded`` is every worker's refusal line by rank (``read_refusals``); any record makes
    the run refused whatever the exit codes, the first worker's own record when it has one, else the
    lowest rank's. Without a record, ``by_exit_codes`` (the supervisor's ``decide`` over the exit codes it
    had when it ended the rest) stands, which keeps the old rule for a worker that exits 2 without a
    record (an entry point that does not record, or a worker killed while it wrote).
    """
    if recorded:
        return "refused", 0 if 0 in recorded else min(recorded), REFUSED_EXIT
    return by_exit_codes


# ---------------------------------------------------------------------------------------
# Where the workers record their refusals
# ---------------------------------------------------------------------------------------


def refusals_folder_name() -> Path:
    """A new, unguessable name for one run's refusal records under the system's temporary folder; nothing is created.

    The name comes first so that the folder can be made inside the block that removes it (``run_workers``): an
    interrupt between making the folder and entering that block can then not happen, so it cannot leave an empty
    folder behind. ``policy.WORKER_REFUSALS_NAME_BYTES`` random bytes
    after ``policy.WORKER_REFUSALS_PREFIX``.
    """
    token = secrets.token_hex(policy.WORKER_REFUSALS_NAME_BYTES)
    return Path(tempfile.gettempdir()) / f"{policy.WORKER_REFUSALS_PREFIX}{token}"


def make_refusals_folder(folder: Path) -> Path:
    """Make ``folder`` (a ``refusals_folder_name``) private, mode ``policy.WORKER_REFUSALS_MODE``; return it.

    ``os.mkdir`` fails when anything is at that name already, a link included, so the folder is always a new one of
    this process's; ``os.chmod`` then sets the mode exactly (the umask can only narrow what ``mkdir`` asked for).
    """
    os.mkdir(folder, policy.WORKER_REFUSALS_MODE)
    os.chmod(folder, policy.WORKER_REFUSALS_MODE)
    return Path(folder)


def refusals_folder() -> Path:
    """A new private folder for one run's refusal records (mode ``policy.WORKER_REFUSALS_MODE``), under the system's
    temporary folder: ``refusals_folder_name``, then ``make_refusals_folder``. ``run_workers`` takes the two steps
    apart, the second inside the block that removes the folder."""
    return make_refusals_folder(refusals_folder_name())


def remove_refusals_folder(folder: Path) -> None:
    """Remove ``folder`` and its records when it is a real folder of this user (what ``make_refusals_folder`` made).

    Nothing at the name (the folder was never made) is a no-op; anything else at the name, a link or another user's
    folder, is left alone: this removes only what this process can have made.
    """
    try:
        found = os.lstat(folder)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(found.st_mode) and found.st_uid == os.geteuid():
        shutil.rmtree(folder, ignore_errors=True)


def refusal_path(folder: Path, rank: int) -> Path:
    """Worker ``rank``'s refusal file in ``folder``: the one place its entry point writes its refusal's line."""
    return Path(folder) / policy.WORKER_REFUSAL_FILE.format(rank=rank)


def read_refusals(folder: Path, count: int) -> dict[int, str]:
    """Every worker's recorded refusal line by rank; a worker without a finished record (none, or only its temporary file) has none."""
    recorded = {}
    for rank in range(count):
        try:
            line = refusal_path(folder, rank).read_text(encoding="utf-8", errors="replace").rstrip("\n")
        except FileNotFoundError:
            continue
        if line:
            recorded[rank] = line
    return recorded


# ---------------------------------------------------------------------------------------
# Starting and supervising the workers
# ---------------------------------------------------------------------------------------


@dataclass
class _Workers:
    """The started workers, what each wrote on stderr (all but the first), and what the supervisor has seen."""

    procs: list[subprocess.Popen]
    errors: list[BinaryIO | None]
    exits: dict[int, int] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)
    signals: int = 0  # SIGINTs and SIGTERMs the command received (the first is the agreed stop)
    first_signal: str | None = None  # the name of the first of them (a run never created names it)
    stop_limit: float = policy.WORKER_STOP_LIMIT_SECONDS  # how long a stop asked by signal may take
    stop_at: float | None = None  # when the first of them came (time.monotonic)
    stop_progress: float = policy.WORKER_STOP_PROGRESS_SECONDS  # how often the wait for that stop says so
    progress_said: int = 0  # how many of those lines were due so far
    forced: bool = False  # SIGQUIT came: every worker killed at once
    limit_passed: bool = False  # the workers had not carried out the stop within the limit

    def alive(self) -> list[subprocess.Popen]:
        return [p for w, p in enumerate(self.procs) if w not in self.exits]

    def look(self) -> None:
        """Record every worker that has ended since the last look, in the order seen."""
        for w, p in enumerate(self.procs):
            if w not in self.exits and p.poll() is not None:
                self.exits[w] = p.returncode
                self.order.append(w)


def run_workers(
    cards: Sequence,
    module: str,
    args: Sequence[str] = (),
    *,
    env: Mapping[str, str] | None = None,
    settle_seconds: float = policy.WORKER_SETTLE_SECONDS,
    peers_grace_seconds: float = policy.WORKER_PEERS_GRACE_SECONDS,
    terminate_grace_seconds: float = policy.WORKER_TERMINATE_GRACE_SECONDS,
    stop_limit_seconds: float = policy.WORKER_STOP_LIMIT_SECONDS,
    stop_progress_seconds: float = policy.WORKER_STOP_PROGRESS_SECONDS,
    say: bool = True,
) -> WorkersEnded:
    """Run ``python -m <module> <args>`` as one worker per admitted card and supervise them (the module doc's contract).

    ``cards`` are the admitted cards (``guards.admit_cards``'s ``DeviceInfo``s, all of one kind;
    several cpu ones run that many workers on the cpu, as the tests do). ``module`` runs in each
    worker as ``python -m`` would, ``args`` its command line; it ends with the refusal contract's
    exit codes (it runs under ``phases.run_command``). ``env`` adds variables to every worker's
    environment. With one card nothing is started and no folder is made. Must be called from a thread
    that outlives the workers (it waits for them): a worker dies with the thread that started it.

    The refusals' folder is named first (``refusals_folder_name``, nothing made) and made inside the block
    that removes it (``make_refusals_folder``, ``remove_refusals_folder``), before the first worker starts, so
    it is removed on every path out, an interrupt and a crash of this code included, an interrupt that lands
    the moment it exists as well; what ended the run is classified (``classify``) only after ``_end_all``
    has ended and reaped every worker.

    ``stop_limit_seconds`` is how long a stop asked by a signal to the command may take before the workers are ended
    (``policy.WORKER_STOP_LIMIT_SECONDS`` by default): the clocks above it, ``peers_grace_seconds`` and
    ``terminate_grace_seconds``, keep their other jobs (the first worker's clean end, a failure's consequences).
    While the workers carry out such a stop, one line every ``stop_progress_seconds`` says so on stderr
    (``policy.WORKER_STOP_PROGRESS_SECONDS`` by default, the tests make it seconds): ``stop_progress_due``.

    ``say`` (default True) writes what ended the run (a refusal's line, a crash's tracebacks) on stderr. A
    command passes ``say=False`` and hands the result to ``runs.record_workers_end``, which says it, after
    deciding whether the run was ever created: the text is in
    ``WorkersEnded.report``.
    """
    if len(cards) <= 1:
        return WorkersEnded(0, None, "in_process")
    raise RuntimeError("runs over several cards are not part of this snapshot (its worker entry points are not "
                       "included); admission refuses such a profile before this point")
    visible = visible_devices(cards)
    clocks = dict(stop_limit=stop_limit_seconds, stop_progress=stop_progress_seconds)
    workers = _Workers([], [], **clocks)
    folder = refusals_folder_name()  # a name only: nothing exists yet, so nothing is left behind before the block
    taken = []  # the meeting ports the first worker found taken
    try:
        make_refusals_folder(folder)
        for _ in range(policy.WORKER_PORT_TRIES):
            _close(workers)
            workers = _Workers([], [], **clocks)
            held = take_port()
            port = held.getsockname()[1]
            try:
                for rank in range(len(cards)):
                    _start(workers, rank, len(cards), port, visible, module, args, env, refusal_path(folder, rank))
                by_exit_codes = _supervise(workers, settle_seconds, peers_grace_seconds, terminate_grace_seconds)
            finally:
                _end_all(workers, terminate_grace_seconds)
                held.close()
            if by_exit_codes[0] != "port_taken":
                break
            taken.append(port)
            for rank in range(len(cards)):  # a record of a try that never met is not this run's
                refusal_path(folder, rank).unlink(missing_ok=True)
        else:
            return _port_refused(taken, len(cards), workers, str(folder), say)
        recorded = read_refusals(folder, len(cards))
        outcome, worker, code = classify(recorded, by_exit_codes)
        report, reason = _why(workers, outcome, worker, len(cards), recorded)
        if say:
            _write(report)
        codes = tuple(workers.exits[w] for w in range(len(cards)))
        asked_by = "SIGQUIT" if outcome == "forced" else workers.first_signal
        return WorkersEnded(len(cards), code, outcome, worker, reason, codes, str(folder), report, say, asked_by)
    finally:
        _close(workers)
        remove_refusals_folder(folder)


def _port_refused(taken: Sequence[int], count: int, workers: _Workers, folder: str, say: bool) -> WorkersEnded:
    """The refusal after ``policy.WORKER_PORT_TRIES`` tries whose meeting port was taken: one line, in the
    refusal's shape after ``policy.WORKERS_WHERE``, so a command that says the run was never created keeps that shape."""
    ports = ", ".join(str(p) for p in taken)
    line = f"{policy.WORKERS_WHERE}{policy.REFUSED_MARKER}" + policy.WORKER_PORT_REFUSED.format(tries=len(taken), ports=ports)
    if say:
        _write(line + "\n")
    codes = tuple(workers.exits.get(w, policy.WORKER_PORT_TAKEN_EXIT) for w in range(count))
    return WorkersEnded(count, REFUSED_EXIT, "refused", 0, line, codes, folder, line + "\n", say)


def _start(workers: _Workers, rank: int, count: int, port: int, visible: str, module: str, args: Sequence[str],
           extra: Mapping[str, str] | None, refusal: Path) -> None:
    """Start worker ``rank``: in a session of its own (so a terminal's Ctrl-C reaches it once, through the supervisor).

    It is handed its refusal file's path (``policy.WORKER_REFUSAL_ENV``), which its entry point takes out of
    its environment and gives the refusal contract.
    """
    environment = {**os.environ, **(extra or {})}
    environment.setdefault(policy.WORKER_OMP_THREADS_ENV, str(policy.WORKER_OMP_THREADS))
    environment.update(distributed_environment(rank, count, port, visible))
    environment[policy.WORKER_SUPERVISOR_ENV] = str(os.getpid())
    environment[policy.WORKER_REFUSAL_ENV] = str(refusal)
    error = None if rank == 0 else tempfile.TemporaryFile()
    workers.errors.append(error)
    workers.procs.append(subprocess.Popen(
        [sys.executable, "-m", WORKER_ENTRY, module, *args], env=environment, stdin=subprocess.DEVNULL,
        stdout=None if rank == 0 else subprocess.DEVNULL, stderr=error, start_new_session=True))


def _supervise(workers: _Workers, settle: float, peers_grace: float, terminate_grace: float) -> tuple[str, int | None, int]:
    """Wait for every worker to end, ending the rest when the time comes; return the outcome by exit codes alone.

    The clocks here decide only WHEN the rest are ended: ``settle`` after a failure, ``peers_grace`` after the
    first worker's clean end, then ``terminate_grace`` before SIGKILL. A stop asked by a signal to the command has
    no clock but its limit (``workers.stop_limit``): the workers carry it out (the step, the save, the
    stamp) and end by themselves, and only past the limit are they ended (``limit_passed``); a worker that fails
    meanwhile is a failure as always, its ``settle`` clock and all. SIGQUIT (``forced``) kills every worker at once
    and returns ``forced``. The returned outcome is otherwise ``decide`` over the exit codes in hand when the rest
    were ended (or when all had ended), which ``classify`` uses only when no worker recorded a refusal: the old rule
    for a worker that exits 2 without a record.
    """
    previous = _forward_signals(workers)
    try:
        decision = None
        settle_at = peers_at = asked_at = None
        while True:
            workers.look()
            now = time.monotonic()
            if workers.forced:
                _signal_all(workers, signal.SIGKILL)
                if len(workers.exits) == len(workers.procs):
                    return "forced", None, policy.EXIT_FORCED
                time.sleep(policy.WORKER_POLL_SECONDS)
                continue
            if decision is None and workers.exits.get(0) == policy.WORKER_PORT_TAKEN_EXIT:
                decision = ("port_taken", 0, policy.WORKER_PORT_TAKEN_EXIT)  # nothing was created: try another
                _signal_all(workers, signal.SIGTERM)
                asked_at = now
            if decision is None:
                failed = [w for w in workers.order if workers.exits[w] != 0]
                if not failed and (workers.exits.get(0) == 0 or len(workers.exits) == len(workers.procs)):
                    decision = ("done", 0, 0)
                    peers_at = now + peers_grace
                elif failed:
                    if settle_at is None:
                        settle_at = now + settle
                    if now >= settle_at or len(workers.exits) == len(workers.procs):
                        decision = decide(workers.exits, workers.order, workers.signals > 0)
                        if decision[0] == "done":
                            peers_at = now + peers_grace
                        else:
                            _signal_all(workers, signal.SIGTERM)
                            asked_at = now
                elif workers.stop_at is not None and now >= workers.stop_at + workers.stop_limit:
                    workers.limit_passed = True  # the stop asked by signal was not carried out in time
                    decision = ("interrupted", None, policy.EXIT_INTERRUPTED)
                    _signal_all(workers, signal.SIGTERM)
                    asked_at = now
            elif asked_at is None and peers_at is not None and now >= peers_at and workers.alive():
                _signal_all(workers, signal.SIGTERM)
                asked_at = now
            if decision is None:  # still waiting; a stop asked by signal says so once a minute
                line = stop_progress_due(workers, now)
                if line is not None:
                    _write(line + "\n")
            if asked_at is not None and now >= asked_at + terminate_grace and workers.alive():
                _signal_all(workers, signal.SIGKILL)
            if len(workers.exits) == len(workers.procs):
                outcome, worker, code = decision if decision is not None else ("done", 0, 0)
                if outcome == "done" and workers.signals:  # stopped by the command's interrupt
                    return ("done", 0, 0) if workers.exits.get(0) == 0 else ("interrupted", None, policy.EXIT_INTERRUPTED)
                return outcome, worker, code
            time.sleep(policy.WORKER_POLL_SECONDS)
    finally:
        _restore_signals(previous)


def _forward_signals(workers: _Workers):
    """While the workers run, the command's signals: the first SIGINT or SIGTERM is passed to every worker
    once, as the agreed stop, and starts the stop's limit; every later one kills nothing and says a stop is in progress
    (``stop_in_progress``); SIGQUIT kills every worker at once (``forced``).

    Only where Python allows (the main thread); elsewhere ``_end_all`` still ends every worker.
    """
    if threading.current_thread() is not threading.main_thread():
        return None

    def forward(signum, frame):
        workers.signals += 1
        if workers.signals == 1:
            workers.stop_at = time.monotonic()
            workers.first_signal = signal.Signals(signum).name
            _signal_all(workers, signum)
        else:
            _write(stop_in_progress(workers) + "\n")

    def force(signum, frame):
        workers.forced = True
        _signal_all(workers, signal.SIGKILL)

    return (signal.signal(signal.SIGINT, forward), signal.signal(signal.SIGTERM, forward),
            signal.signal(signal.SIGQUIT, force))


def stop_in_progress(workers: _Workers) -> str:
    """The line a second SIGINT or SIGTERM gets (``policy.WORKER_STOP_IN_PROGRESS``): how long the stop may still take."""
    left = max(0.0, workers.stop_at + workers.stop_limit - time.monotonic()) if workers.stop_at is not None else workers.stop_limit
    return policy.WORKER_STOP_IN_PROGRESS.format(left=left, limit=workers.stop_limit)


def stop_progress_due(workers: _Workers, now: float) -> str | None:
    """The line due at ``now`` while the workers carry out a stop asked by signal, else None.

    One line every ``workers.stop_progress`` seconds counted from the moment the stop was asked
    (``policy.WORKER_STOP_PROGRESS``: how long since, how long the limit still allows), so that a save of many minutes
    does not read as a hang. None when no stop was asked, when the next line is not due yet, and for an interval that
    is not positive. A supervisor that looked late says one line, not the ones it missed: the count of lines due
    (``workers.progress_said``) jumps to the current one.
    """
    if workers.stop_at is None or workers.stop_progress <= 0:
        return None
    since = now - workers.stop_at
    due = int(since // workers.stop_progress)
    if due <= workers.progress_said:
        return None
    workers.progress_said = due
    left = max(0.0, workers.stop_limit - since)
    return policy.WORKER_STOP_PROGRESS.format(since=since, left=left, limit=workers.stop_limit)


def _restore_signals(previous) -> None:
    if previous is not None:
        signal.signal(signal.SIGINT, previous[0])
        signal.signal(signal.SIGTERM, previous[1])
        signal.signal(signal.SIGQUIT, previous[2])


def _signal_all(workers: _Workers, signum: int) -> None:
    """Send ``signum`` to every worker still running, to its whole process group (a worker's own children too)."""
    for p in workers.alive():
        _signal_group(p, signum)


def _signal_group(p: subprocess.Popen, signum: int) -> None:
    try:
        os.killpg(p.pid, signum)
    except (ProcessLookupError, PermissionError):  # it ended meanwhile
        pass


def _end_all(workers: _Workers, terminate_grace: float) -> None:
    """Leave no worker alive, on any path: ask those still running to end, kill those that do not, reap every one.

    Each worker's process group is killed at the end too, so a child a worker started (a data
    loader's) does not outlive it.
    """
    _signal_all(workers, signal.SIGTERM)
    deadline = time.monotonic() + terminate_grace
    while workers.alive() and time.monotonic() < deadline:
        workers.look()
        time.sleep(policy.WORKER_POLL_SECONDS)
    for p in workers.procs:
        _signal_group(p, signal.SIGKILL)
        p.wait()
    workers.look()


def _why(workers: _Workers, outcome: str, worker: int | None, count: int,
         recorded: Mapping[int, str]) -> tuple[str, str | None]:
    """What to show about the end of the run that the first worker did not already show, and the reason for its record.

    Returns the text to write (``run_workers`` writes it, or hands it to the command with ``say=False``)
    and the reason.

    The first worker's output reached the terminal as it came. A recorded refusal, of any worker, the first
    included, is the line it recorded, written here once (a worker that records its refusal does not
    print it, so the line cannot be lost when the worker dies between recording and printing); one without a
    record is the last line the worker wrote on stderr (the old rule), which the first worker printed itself. On a crash, the end
    of what each other worker that crashed wrote, its traceback, in the order they ended: the worker
    that failed first and the first worker's lost connection can end in the same moment, so the root
    cause is shown whichever was seen first.
    """
    if outcome == "forced":
        return policy.WORKER_FORCED + "\n", policy.WORKER_FORCED
    if outcome == "interrupted" and workers.limit_passed:
        line = policy.WORKER_STOP_LIMIT_PASSED.format(limit=workers.stop_limit)
        return line + "\n", line
    if worker is None or outcome in ("done", "interrupted"):
        return "", None
    if outcome == "refused" and worker in recorded:
        return recorded[worker] + "\n", recorded[worker]
    if outcome == "refused":
        if worker == 0:
            return "", f"worker 0 of {count} refused"
        text = _tail(workers.errors[worker])
        line = next((ln for ln in reversed(text.splitlines()) if ln.strip()), f"worker {worker} of {count} refused")
        return line + "\n", line
    crashed = [w for w in workers.order if w != 0 and workers.exits[w] not in (0, -signal.SIGTERM, -signal.SIGKILL)
               or w == worker != 0]
    parts = []
    for w in dict.fromkeys(crashed):
        text = _tail(workers.errors[w])
        parts.append(f"worker {w} of {count} ended with exit code {workers.exits.get(w)}; its standard error ends:\n")
        parts.append(text if not text or text.endswith("\n") else text + "\n")
    return "".join(parts), f"worker {worker} of {count} ended with exit code {workers.exits.get(worker)}"


def _tail(stream: BinaryIO | None) -> str:
    """The end of what a worker wrote on stderr (``policy.WORKER_OUTPUT_TAIL_BYTES``)."""
    if stream is None:
        return ""
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(max(0, size - policy.WORKER_OUTPUT_TAIL_BYTES))
    return stream.read().decode("utf-8", errors="replace")


def _write(text: str) -> None:
    sys.stderr.write(text)
    sys.stderr.flush()


def _close(workers: _Workers) -> None:
    for stream in workers.errors:
        if stream is not None:
            stream.close()
