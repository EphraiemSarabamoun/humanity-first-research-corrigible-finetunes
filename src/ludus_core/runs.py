"""Run directories: creation, provenance, status, metrics, the STOP file and results export.

A run lives in ``runs/<stage>-<UTC yyyymmddThhmmss>-<name>/``::

    config.yaml       the fully merged config the run was started with
    provenance.json   what produced it: code, packages, pinned inputs, device, seed, times
    metrics.jsonl     one JSON object per logged event
    STATUS            running | stopped | done | failed
    checkpoints/      step checkpoints (written by the stage)
    STOP              (optional) created by a person to ask the run to stop cleanly
    LOCK              flock held by the one process training here (pid inside)

On a clean exit (``done`` or ``stopped``) ``finish`` copies the small
evidence into ``results/<run id>/``, so every reported number can be traced
to its config and provenance without the checkpoints.

**One writer**. With several workers only the first writes a run
directory, and the rule has one home, ``is_writer``: every function here that writes (``new``,
``reopen``, ``finish``, ``set_status``, ``append_metrics``, ``clear_stop_request``, ``export_results``,
``add_provenance``, ``append_provenance``, ``lock``) does its work in the first worker and nothing in
the others, so a stage calls them on every worker as it does on one. The command names the run before
it starts its workers (``claim_run_id``, an atomic claim, so two commands started in the same second
never share a directory) and hands the name to them (``worker_environment``); the first worker creates
the directory and the others wait for it (``new``). When another worker decided how the run ended, or
the first was ended, the command records it in the run and leaves it failed (``record_workers_end``).
A name whose run was never created is given back (``release_run_id``): by ``record_workers_end`` with
several workers, and by the command itself after a stage that ran in its own process (one card).
A stage's own writes into its run directory follow the same rule by asking ``is_writer``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import fcntl
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ludus_core import policy, workers
from ludus_core.config import changed_config, config_fingerprint, dump_yaml, to_dict
from ludus_core.phases import Refusal

# Where this library would sit if it runs from its own git checkout (an editable install):
# the directory above the package. ``core_state`` reads its commit only when that directory
# is the top of a git work tree; installed from a wheel it is site-packages, which is not.
# Never a pipeline's root: a pipeline passes its own.
CORE_ROOT = Path(__file__).resolve().parents[1]


class RunError(Refusal, RuntimeError):
    """A run directory is missing, malformed or in a state that forbids the request: a refusal, still a RuntimeError."""


class RunLocked(RunError):
    """Another live process holds the run directory's lock."""


@dataclass(frozen=True)
class Run:
    """A handle on one run directory."""

    run_id: str
    path: Path

    @property
    def checkpoints(self) -> Path:
        """Where the stage writes step checkpoints."""
        return self.path / "checkpoints"

    @property
    def final(self) -> Path:
        """Where a finished stage writes the model the next stage loads."""
        return self.path / "final"


# ---------------------------------------------------------------------------------------
# One writer, and the run's name
# ---------------------------------------------------------------------------------------


def is_writer() -> bool:
    """True in the process that writes the run directory: the first worker, or the one process of a one-card run.

    The one rule every writer of a run directory follows (the module doc), so that with several workers the
    directory, its STATUS, metrics, provenance, the stamp, the prune and ``final/`` have one author.
    """
    return workers.is_first_worker()


def make_run_id(stage: str, name: str, now: dt.datetime) -> str:
    """Build ``<stage>-<UTC yyyymmddThhmmss>-<name>``."""
    stamp = now.astimezone(dt.timezone.utc).strftime(policy.RUN_ID_TIME_FORMAT)
    return f"{stage}-{stamp}-{name}"


def claim_run_id(stage: str, name: str, *, runs_root: str | Path = "runs", now: dt.datetime | None = None) -> str:
    """Name a run before it exists, so that no other command can take the name: the command reserves it here, and the
    first worker creates the directory (``new``).

    The name is ``make_run_id``'s, or, when that name is already a run or already claimed by another command
    started in the same second, the same with the first free suffix of ``policy.RUN_CLAIM_SUFFIX``. The claim
    is an empty file created atomically (``O_EXCL``) in ``policy.RUN_CLAIMS_DIR`` under the runs root; the first
    worker removes it once it has created the directory (``new``). Creates the runs root if it is missing.
    """
    base = make_run_id(stage, name, now or utc_now())
    claims = Path(runs_root) / policy.RUN_CLAIMS_DIR
    claims.mkdir(parents=True, exist_ok=True)
    for n in range(1, policy.RUN_CLAIM_ATTEMPTS + 1):
        run_id = base if n == 1 else base + policy.RUN_CLAIM_SUFFIX.format(n=n)
        if (Path(runs_root) / run_id).exists():
            continue
        try:
            os.close(os.open(claims / run_id, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            continue
        if (Path(runs_root) / run_id).exists():  # a run made between the look and the claim, without a claim
            (claims / run_id).unlink(missing_ok=True)
            continue
        return run_id
    raise RunError(f"no free run name for {base!r} in {runs_root} after {policy.RUN_CLAIM_ATTEMPTS} tries")


def worker_environment(run_id: str) -> dict[str, str]:
    """The variables a command adds to its workers' environment so that each knows the run it trains (``run_workers``'s ``env``)."""
    return {policy.WORKER_RUN_ID_ENV: run_id}


def handed_run_id() -> str | None:
    """The run's name the command handed this worker (``worker_environment``), or None outside such a worker."""
    return os.environ.get(policy.WORKER_RUN_ID_ENV) or None


def release_run_id(run_dir: str | Path) -> None:
    """Give back the name ``claim_run_id`` claimed for the run ``run_dir``: the command's call once its stage has ended.

    With several cards ``record_workers_end`` makes it for the command. With one card the stage runs in
    the command's own process and nothing else does: a stage that refuses, or ends any other way, before
    ``runs.new`` created the directory would leave the claim (``policy.RUN_CLAIMS_DIR``) behind for ever, the same
    leak ``record_workers_end`` closes for several workers. So a command that claimed a name calls this after the
    stage, on every way out (``finally``). It is safe on every path: once the directory exists it holds
    the name itself (``runs.new`` has released the claim already, and ``claim_run_id`` never takes a name a directory
    has), a name never claimed (a resume's own directory) has no claim to remove, and calling it twice changes nothing.
    It writes nothing but the claim's removal, in the command's process, which is the run's writer there.
    """
    path = Path(run_dir)
    _release_claim(path.parent, path.name)


def _release_claim(runs_root: Path, run_id: str) -> None:
    """Remove a run's claim (``release_run_id`` is the public call; ``runs.new`` calls this once the directory exists)."""
    (runs_root / policy.RUN_CLAIMS_DIR / run_id).unlink(missing_ok=True)


def _wait_for_run(path: Path) -> Run:
    """A worker other than the first: wait until the first has created the run (its STATUS exists), and return it."""
    deadline = time.monotonic() + policy.RUN_WAIT_SECONDS
    while not (path / "STATUS").is_file():
        if time.monotonic() > deadline:
            raise RunError(f"worker {workers.worker_rank()} waited {policy.RUN_WAIT_SECONDS:.0f} s for the first worker "
                           f"to create {path}; it did not")
        time.sleep(policy.RUN_WAIT_POLL_SECONDS)
    return Run(path.name, path)


# ---------------------------------------------------------------------------------------
# Creating, reopening and finishing a run
# ---------------------------------------------------------------------------------------


def new(
    stage: str,
    name: str,
    cfg: Any,
    *,
    runs_root: str | Path = "runs",
    provenance: dict | None = None,
    now: dt.datetime | None = None,
    run_id: str | None = None,
) -> Run:
    """Create a fresh run directory with its config, provenance, empty metrics and STATUS=running.

    ``provenance`` is what ``collect_provenance`` returned; it is passed in rather than
    collected here so that callers (and tests) decide what is read from the machine.
    Refuses to reuse an existing directory: a run id names exactly one run.

    The run's name is ``run_id`` when given, else the name the command handed this worker
    (``handed_run_id``), else ``make_run_id``'s. In a worker other than the first
    (``is_writer``) nothing is written: it waits for the first worker's directory,
    and it needs the handed name to know which directory that is.
    """
    now = now or utc_now()
    run_id = run_id or handed_run_id()
    if not is_writer():
        if run_id is None:
            raise RunError(f"worker {workers.worker_rank()} was not handed its run's name: the command names the run "
                           f"before it starts the workers (runs.claim_run_id, runs.worker_environment)")
        return _wait_for_run(Path(runs_root) / run_id)
    run_id = run_id or make_run_id(stage, name, now)
    path = Path(runs_root) / run_id
    if path.exists():
        raise RunError(f"run directory already exists: {path}")
    try:
        path.mkdir(parents=True)
    except FileExistsError:  # another process made it between the look and the mkdir
        raise RunError(f"run directory already exists: {path}") from None
    run = Run(run_id, path)
    run.checkpoints.mkdir()
    (path / "config.yaml").write_text(dump_yaml(cfg))
    record = dict(provenance or {})
    record.update(run_id=run_id, stage=stage, start_time=now.isoformat(), end_time=None, resumed_at=[])
    write_json(path / "provenance.json", record)
    (path / "metrics.jsonl").touch()
    set_status(run, "running")  # written last: a waiting worker takes the run as made once STATUS exists
    _release_claim(Path(runs_root), run_id)
    return run


def reopen(path: str | Path, *, now: dt.datetime | None = None) -> Run:
    """Reopen a stopped or failed run for ``--resume``: STATUS back to running, resume logged.

    In a worker other than the first nothing is written (``is_writer``): it reads the run's status, so a
    done run is refused alike in every worker, and returns the handle.
    """
    path = Path(path)
    run = Run(path.name, path)
    status = read_status(run)
    if not is_writer():
        if status == "done":
            raise RunError(f"{path} is done; there is nothing to resume")
        return run
    if status == "done":
        raise RunError(f"{path} is done; there is nothing to resume")
    record = read_json(path / "provenance.json")
    record.setdefault("resumed_at", []).append((now or utc_now()).isoformat())
    record["end_time"] = None
    write_json(path / "provenance.json", record)
    clear_stop_request(run)
    set_status(run, "running")
    return run


def check_resumable(run: Run) -> None:
    """Refuse, before anything is read or touched, to resume a run that is already done.

    ``reopen`` makes the same refusal; a stage that checks its inputs before reopening a
    run (the RL stage) calls this first, so a done run is refused as done, not for whatever
    its input check would trip on.
    """
    if read_status(run) == "done":
        raise RunError(f"{run.path} is done; there is nothing to resume")


def frozen_config_refusal(run: Run, merged: Any, recorded: Any) -> str | None:
    """Why a resume must be refused because the run's stored configuration moved since its start, or None.

    Every stage refuses such a resume. The start records
    ``config.config_fingerprint`` of every section the stage reads, with every effective
    value; ``merged`` is what the resume rebuilt from the run's config.yaml, and its
    fingerprint is compared key by key, so the refusal names each changed key with its
    recorded and its present value. The hardware profile is one of the sections: resuming on
    another card or batch shape is a new run for now, and the refusal says so. A record that
    is missing or not of that shape (a run started before its configuration was frozen) is
    a refusal too, never a crash. Each stage raises its own error with the message.
    """
    if not isinstance(recorded, dict) or not isinstance(recorded.get("values"), dict):
        return f"{run.path} has no record of its configuration (started before it was frozen); refusing"
    changed = changed_config(recorded, config_fingerprint(merged))
    if not changed:
        return None
    listed = "; ".join(f"{key}: recorded {old!r}, now {new!r}" for key, old, new in changed)
    note = (" (the hardware profile is frozen with the run: resuming on another card or batch shape is a new run "
            "for now)" if any(key.startswith("hardware.") for key, _, _ in changed) else "")
    return f"refusing to resume {run.path.name}: its configuration changed since it started: {listed}{note}"


def finish(
    run: Run,
    status: str,
    *,
    results_root: str | Path = "results",
    now: dt.datetime | None = None,
) -> Path | None:
    """Close a run: record the end time, set STATUS, and on a clean exit export its evidence.

    Returns the ``results/<run id>/`` directory for ``done`` and ``stopped`` runs, None for
    a ``failed`` one (its evidence stays in ``runs/`` for diagnosis). In a worker other than the
    first nothing is written and None is returned (``is_writer``).
    """
    if status == "running":
        raise RunError("finish() needs a terminal status, not 'running'")
    if not is_writer():
        return None
    record = read_json(run.path / "provenance.json")
    record["end_time"] = (now or utc_now()).isoformat()
    write_json(run.path / "provenance.json", record)
    set_status(run, status)
    if status in ("done", "stopped"):
        return export_results(run, results_root)
    return None


def record_workers_end(run_dir: str | Path, ended) -> bool:
    """The command's account of how its workers ended: said once, and recorded in the run when the first could not.

    ``ended`` is what ``workers.run_workers`` returned; ``run_dir`` the run the command named. With one card
    (no workers) nothing is done: the command releases the name itself after its in-process stage
    (``release_run_id``). Otherwise:

    * **The run was never created** (no STATUS: a worker ended before the first worker created it):
      nothing is made for it afterwards; the name's claim is released (``claim_run_id``), and the command says
      in one line that the run was never created and which worker ended how: for a refusal, the recorded line's
      own shape, ``<program> <command>: refused: the run <id> was never created: worker <w> of <n> refused:
      <its reason>`` (``policy.RUN_NEVER_CREATED_REFUSED``), the command's one line, exit code 2; for any other
      end, the supervisor's report (a crash's tracebacks) and then ``policy.RUN_NEVER_CREATED``. A folder a
      first worker ended mid-creation left (no STATUS) is left as it is.
    * **The run exists**: the supervisor's report is written when ``run_workers`` did not write it (``say=False``),
      so a refusal's line is printed once, from the record. When another worker decided the outcome,
      or the first was ended before it closed the run (STATUS still ``running``), one record of kind
      ``policy.RUN_WORKERS_ENDED_KIND`` (the outcome, the deciding worker, its reason, every exit code) and the
      run left ``failed``; nothing is recorded when the first worker closed the run itself.

    Returns whether it recorded in the run. Runs in the command's process, which is the run's writer there.
    """
    if ended.in_process:
        return False
    path = Path(run_dir)
    run = Run(path.name, path)
    if not (path / "STATUS").is_file():
        release_run_id(path)
        _say(never_created_line(path.name, ended), ended)
        return False
    if not getattr(ended, "said", True):
        sys.stderr.write(getattr(ended, "report", ""))
        sys.stderr.flush()
    status = read_status(run)
    if status != "running" and (ended.exit_code == 0 or ended.worker == 0):
        return False
    append_metrics(run, {"kind": policy.RUN_WORKERS_ENDED_KIND, "outcome": ended.outcome, "worker": ended.worker,
                         "reason": ended.reason, "exit_codes": list(getattr(ended, "exit_codes", None) or ())})
    if status != "failed":
        finish(run, "failed")
    return True


def never_created_line(run_id: str, ended) -> str:
    """The one line of a run that was never created: which worker ended how, in a refusal's shape for a refusal.

    A start that a signal to the command interrupted or forced says that instead, naming the signal and its effect
    (``ended.signal``, ``policy.RUN_NEVER_CREATED_BY_SIGNAL``): "worker 0 of 2 was interrupted" or "none
    decided it (forced)" did not say that a signal did it. A refusal keeps its own shape whatever signal came.
    """
    codes = tuple(getattr(ended, "exit_codes", None) or ())
    count, worker = getattr(ended, "started", None) or len(codes), ended.worker
    marker = policy.REFUSED_MARKER
    if ended.outcome == "refused" and ended.reason and marker in ended.reason:
        where, why = ended.reason.split(marker, 1)
        return policy.RUN_NEVER_CREATED_REFUSED.format(where=where, run_id=run_id, worker=worker, count=count, why=why)
    by_signal = getattr(ended, "signal", None)
    if by_signal and ended.outcome in policy.RUN_NEVER_CREATED_SIGNAL_EFFECTS:  # a signal ended the start
        how = policy.RUN_NEVER_CREATED_BY_SIGNAL.format(
            signal=by_signal, effect=policy.RUN_NEVER_CREATED_SIGNAL_EFFECTS[ended.outcome], count=count)
        return policy.RUN_NEVER_CREATED.format(run_id=run_id, who=how)
    if worker is None:
        how = f"of the {count} workers none decided it ({ended.outcome})"
        return policy.RUN_NEVER_CREATED.format(run_id=run_id, who=how)
    code = codes[worker] if worker < len(codes) else ended.exit_code
    how = {"refused": f"refused ({ended.reason})", "crashed": f"crashed (exit code {code})",
           "interrupted": "was interrupted"}.get(ended.outcome, f"ended ({ended.outcome}, exit code {code})")
    return policy.RUN_NEVER_CREATED.format(run_id=run_id, who=f"worker {worker} of {count} {how}")


def _say(line: str, ended) -> None:
    """Write the supervisor's report unless a refusal's line replaces it, then ``line``: the command's account of a run never created."""
    refusal_line = ended.outcome == "refused" and ended.reason and policy.REFUSED_MARKER in ended.reason
    if not getattr(ended, "said", True) and not refusal_line:
        sys.stderr.write(getattr(ended, "report", ""))
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------------------
# One process per run
# ---------------------------------------------------------------------------------------


class RunLock:
    """An exclusive kernel lock (flock) on a run directory's LOCK file, held while training.

    The kernel releases it when the process exits, however it exits, so a crashed run is
    never left locked; a STATUS of ``running`` with no lock holder means a dead process,
    and that run may be resumed. Use as a context manager, or call ``release``.
    """

    def __init__(self, path: Path, fd: int):
        self.path = path
        self._fd: int | None = fd

    def release(self) -> None:
        """Drop the lock (closing the descriptor releases the flock)."""
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "RunLock":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def lock(run_dir: str | Path) -> RunLock:
    """Take the run directory's lock, or refuse with RunLocked naming the holder's pid.

    The first worker holds it for the whole run; a worker other than the first takes nothing and gets a
    handle that holds nothing (``is_writer``), since the run's one process is its first worker.
    """
    path = Path(run_dir) / policy.RUN_LOCK_FILE
    if not is_writer():
        return RunLock(path, None)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = os.pread(fd, 64, 0).decode(errors="replace").strip() or "unknown"
        os.close(fd)
        raise RunLocked(f"{Path(run_dir)} is in use by another process (pid {holder}); one process per run") from None
    os.ftruncate(fd, 0)
    os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
    return RunLock(path, fd)


# ---------------------------------------------------------------------------------------
# Status, metrics and the STOP file
# ---------------------------------------------------------------------------------------


def set_status(run: Run, status: str) -> None:
    """Write STATUS atomically; refuses a value outside policy.RUN_STATUSES."""
    if status not in policy.RUN_STATUSES:
        raise RunError(f"status must be one of {policy.RUN_STATUSES}, got {status!r}")
    if not is_writer():
        return
    write_text_atomic(run.path / "STATUS", status + "\n")


def read_status(run: Run) -> str:
    """Read STATUS, refusing a missing or unrecognised one."""
    path = run.path / "STATUS"
    if not path.is_file():
        raise RunError(f"{run.path} has no STATUS file")
    status = path.read_text().strip()
    if status not in policy.RUN_STATUSES:
        raise RunError(f"{path} holds an unknown status {status!r}")
    return status


def append_metrics(run: Run, record: dict) -> None:
    """Append one JSON line to metrics.jsonl, stamped with the UTC time if it has none (first worker only)."""
    if not is_writer():
        return
    line = {"time": utc_now().isoformat(), **record}
    with open(run.path / "metrics.jsonl", "a") as fh:
        fh.write(json.dumps(line, sort_keys=False) + "\n")


def read_metrics(run: Run) -> Iterator[dict]:
    """Yield the records of metrics.jsonl in order."""
    with open(run.path / "metrics.jsonl") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def stop_requested(run: Run) -> bool:
    """True when someone has created the STOP file in the run directory."""
    return (run.path / policy.STOP_FILE_NAME).exists()


def clear_stop_request(run: Run) -> None:
    """Remove a STOP file left by the previous session, so a resumed run does not stop at once (first worker only)."""
    if not is_writer():
        return
    (run.path / policy.STOP_FILE_NAME).unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------
# Results export
# ---------------------------------------------------------------------------------------


def result_files(run: Run) -> list[Path]:
    """List the small evidence files of a run, relative to its directory."""
    found = {Path(name) for name in policy.RESULT_FILES if (run.path / name).is_file()}
    for pattern in policy.RESULT_GLOBS:
        for path in run.path.rglob(pattern):
            rel = path.relative_to(run.path)
            if path.is_file() and rel.parts[0] not in policy.RESULT_EXCLUDED_DIRS:
                found.add(rel)
    return sorted(found)


def export_results(run: Run, results_root: str | Path = "results") -> Path:
    """Copy a run's small evidence to ``results/<run id>/`` (overwriting an earlier export); first worker only."""
    dest = Path(results_root) / run.run_id
    if not is_writer():
        return dest
    for rel in result_files(run):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run.path / rel, target)
    return dest


# ---------------------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------------------


def collect_provenance(cfg: Any, *, device: Any, seed: int | None, repo_dir: str | Path) -> dict:
    """Gather what produced a run: code state, Python and packages, pinned inputs, device, seed.

    The code that runs a stage has two code states, both recorded: the pipeline's, under ``git``, read from ``repo_dir``, the directory the
    pipeline runs from, which is required and has no default, so forgetting it is an error and never
    a wrong commit; and the shared library's, under ``core`` (``core_state``). Reads git and
    installed package metadata (side effects confined here); ``hub_sources`` and the device
    record are plain data: one card's record as always, or the list of every card a run on
    several was admitted to, in order.
    """
    device_record = _device_record(device)
    return {
        "git": git_state(Path(repo_dir)),
        "core": core_state(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(policy.PROVENANCE_PACKAGES),
        "hub_sources": hub_sources(to_dict(cfg)),
        "device": device_record,
        "seed": seed,
    }


def _device_record(device: Any) -> Any:
    """The device a run was admitted to, as plain data: one record, or a list of them in order for several cards."""
    if dataclasses.is_dataclass(device) and not isinstance(device, type):
        return dataclasses.asdict(device)
    if isinstance(device, (list, tuple)) and device and all(dataclasses.is_dataclass(d) for d in device):
        return [dataclasses.asdict(d) for d in device]
    return device


def add_provenance(run: Run, record: dict) -> None:
    """Merge facts a stage learns only after loading (input hashes, effective library settings) into provenance.json.

    First worker only (``is_writer``)."""
    if not is_writer():
        return
    current = read_json(run.path / "provenance.json")
    current.update(record)
    write_json(run.path / "provenance.json", current)


def append_provenance(run: Run, key: str, record: dict) -> None:
    """Append one record to a list in provenance.json, leaving everything already there as it was.

    For facts that accumulate over a run's life (each resume of it), so that what the start
    recorded is never rewritten. First worker only (``is_writer``).
    """
    if not is_writer():
        return
    current = read_json(run.path / "provenance.json")
    if not isinstance(current.setdefault(key, []), list):
        raise RunError(f"provenance key {key!r} of {run.path} is not a list; refusing to append to it")
    current[key].append(record)
    write_json(run.path / "provenance.json", current)


def hub_sources(data: Any, at: str = "") -> list[dict]:
    """Find every pinned Hub input in a config: each mapping holding ``repo`` and ``revision`` (and, for a model that
    runs its own code, the sha256 of each of its files, ``remote_code_sha256``)."""
    found = []
    if isinstance(data, dict):
        if data.get("repo") is not None and "revision" in data:  # a mapping with no repo (a local path) pins nothing
            entry = {"at": at or ".", "repo": data["repo"], "revision": data["revision"]}
            if data.get("config") is not None:
                entry["config"] = data["config"]
            if data.get("remote_code_sha256") is not None:   # the model's own code it ran, by hash (else absent)
                entry["remote_code_sha256"] = dict(sorted(data["remote_code_sha256"].items()))
            found.append(entry)
        for key, value in data.items():
            found += hub_sources(value, f"{at}.{key}" if at else key)
    elif isinstance(data, list):
        for i, value in enumerate(data):
            found += hub_sources(value, f"{at}[{i}]")
    return found


def git_state(repo_dir: Path) -> dict:
    """Read the commit and dirty flag of the code; records the error instead of guessing."""
    try:
        commit = _git(repo_dir, "rev-parse", "HEAD")
        dirty = bool(_git(repo_dir, "status", "--porcelain", "--untracked-files=no"))
        branch = _git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    except (OSError, subprocess.CalledProcessError) as err:
        return {"commit": None, "dirty": None, "branch": None, "error": str(err)}
    return {"commit": commit, "dirty": dirty, "branch": branch}


def core_state(core_root: Path | None = None) -> dict:
    """The shared library that ran: its version, and its commit and dirty flag when it runs from its checkout.

    A checkout means ``core_root`` (default ``CORE_ROOT``, the directory above the package) is
    itself the top of a git work tree, as in an editable install from a git checkout of the
    library. Installed from a wheel, the package sits in site-packages, which may lie inside
    an enclosing git work tree (a virtual environment kept inside a checkout) but is never the
    top of one: then the commit and dirty flag are None, never the enclosing work tree's.
    """
    import ludus_core

    root = (core_root or CORE_ROOT).resolve()
    commit = dirty = None
    try:
        if Path(_git(root, "rev-parse", "--show-toplevel")).resolve() == root:
            state = git_state(root)
            commit, dirty = state["commit"], state["dirty"]
    except (OSError, subprocess.CalledProcessError):
        pass  # not inside any git work tree: not a checkout
    return {"version": ludus_core.__version__, "commit": commit, "dirty": dirty}


def package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    """Installed version of each package, None when it is not installed."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git(repo_dir: Path, *args: str) -> str:
    """Run one git command in the repo and return its stripped stdout."""
    out = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, text=True, check=True)
    return out.stdout.strip()


# ---------------------------------------------------------------------------------------
# Small file helpers
# ---------------------------------------------------------------------------------------


def utc_now() -> dt.datetime:
    """The current time, timezone-aware, in UTC."""
    return dt.datetime.now(dt.timezone.utc)


def write_text_atomic(path: Path, text: str) -> None:
    """Write a file so a reader never sees it half-written (write a sibling, then rename).

    If writing or publishing fails, the temporary sibling is removed before the error
    propagates, so a retry never finds a stale ``<name>.tmp`` beside the real file.
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json(path: Path, data: dict) -> None:
    """Write pretty JSON atomically."""
    write_text_atomic(path, json.dumps(data, indent=2, sort_keys=False) + "\n")


def read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    return json.loads(Path(path).read_text())
