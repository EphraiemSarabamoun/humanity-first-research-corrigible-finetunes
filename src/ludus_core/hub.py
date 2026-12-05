"""Load a Hugging Face dataset at a pinned revision, and prove that is what came back.

Why this module exists: in offline mode (``HF_HUB_OFFLINE=1``) the ``datasets`` library does
not fail when the requested revision is not cached; it logs "Using the latest cached version"
and serves whatever revision it has (datasets 5.2.0, ``CachedDatasetModuleFactory``). A run
would then record one revision in its config, cache key and provenance while training on
another. So every dataset load in this library goes through ``load_dataset_at``, which reads the
revision back from what was actually loaded and refuses unless it is exactly the pinned one.

Where the revision is recorded: ``datasets`` names each source file in
``info.download_checksums`` as ``hf://datasets/<repo>@<revision>/...`` and keeps its Arrow
cache under ``<org>___<name>/<config>/<version>/<revision>/``. Every reference to the
requested dataset is read, and each must name the pinned hash (letter case aside): one
matching reference beside a branch name, a short hash or another hash proves nothing.
A reference that names the requested dataset in any form
the check cannot read a revision from (an https URL, a percent-encoded ``@``, a hub-cache
``refs/`` path, a second mention of the dataset beside the one read) refuses the load: it
might name another revision, and an unread reference proves nothing either way. References
that do not name the dataset at all (other datasets, other sites) are not evidence, and no
evidence at all is a refusal (a guard allows only on positive proof).

**A source that cannot be had is a refusal**. A
command reads three kinds of source from the Hub or its local cache: a model's tokenizer, a
model's weights, and dataset splits. One that cannot be had (a repository that does not exist or
cannot be accessed, a revision it does not have, or one not in the cache when the Hub cannot be
reached, as when the run is offline) ends the command with one line naming the source, its
revision and why (``SourceUnavailable``), not with the library's traceback. ``fetching`` is the
one place that decides it, around every such load; ``load_dataset_at`` goes through it. The
libraries say it in their own exception types somewhere in the chain of causes (measured with
huggingface_hub 2.4.0, datasets 5.2.0 and transformers 5.23.0): transformers wraps the Hub's
``LocalEntryNotFoundError`` (offline, or the Hub unreachable) or ``RepositoryNotFoundError``
(online) in an ``OSError``; datasets raises ``ConnectionError`` offline and
``DatasetNotFoundError`` online. Any other exception of a load is not a refusal and propagates.

**Weights that cannot be loaded are a refusal**. Loading a model's weights is the
first use of a source, so a file that is corrupt, or that the model library cannot map onto the
architecture, ends the command through the same refusal, naming the file and the library's
reason. ``load_weights`` is the one way to load them: inside ``fetching``, where a file the
library cannot read (safetensors' ``SafetensorError``, measured with a truncated file and with
garbage) is a kind of "cannot be had", and then ``check_weights_mapped`` reads transformers' own
load report: model tensors the file does not provide (transformers fills them with random
values and only warns, measured with a file of another model's key names) and tensors of another
shape (it raises a bare ``RuntimeError`` unless told to report them instead) are the refusal.

**A model type the model library cannot load is refused at validation**. Validation reads a
model's ``config.json`` as JSON (a JSON object) and builds nothing; transformers learns the architecture
from its ``model_type`` only when the weights load, and a type it does not know (or one it knows with no causal
language model, which is what ``stage.load_model`` builds) ends that load with its own ``ValueError``, a crash after
``--check`` had passed. ``check_model_type`` reads the same answer at validation from the library's own tables of
names (``CONFIG_MAPPING``, ``MODEL_FOR_CAUSAL_LM_MAPPING``; nothing is built) and refuses in one line, through the
refusal of a source that cannot be had, naming the file and the type. A ``config.json`` that names no type at all is
left to the library (not stricter than it), which may still find one from the folder's name.

**Looking in the cache without asking the Hub**: validation never downloads,
so where it must look at a source it uses ``cached_snapshot``, which reads the file system only
and refuses when the snapshot is not there. ``local_files_only`` is not enough for that:
huggingface_hub 2.4 builds a user-agent header on every call of its download path, local-only
ones included, and building it fetches an "agent harness" registry from the Hub (at most once a
day, unless telemetry is off; measured: ``GET /api/agent-harnesses`` from a local-only tokenizer
load with an empty cache).
"""

from __future__ import annotations

import contextlib
import contextvars
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from urllib.parse import unquote

from ludus_core import policy
from ludus_core.config import ConfigError, DatasetSource
from ludus_core.phases import Refusal

class RevisionMismatch(Refusal, RuntimeError):
    """The data that was loaded does not provably come from the pinned revision: a refusal, still a RuntimeError."""


class SourceUnavailable(Refusal, RuntimeError):
    """A dataset or model repository a configuration names cannot be had: it does not exist or cannot be accessed, has
    no such revision, or is not in the cache when the Hub cannot be reached; or weights the model library cannot load,
    a file that is corrupt or that it cannot map onto the architecture. The
    message names the source and why."""


def dataset_spellings(repo: str) -> tuple[str, ...]:
    """The ways a reference can name the dataset ``repo``, in lower case.

    ``<org>/<name>`` as a URL writes it, ``<org>___<name>`` as the datasets cache names its
    directory, and ``datasets--<org>--<name>`` as the hub cache does.
    """
    low = repo.lower()
    return low, low.replace("/", "___"), "datasets--" + low.replace("/", "--")


def mentions(reference: str, repo: str) -> int:
    """How many places in ``reference`` name the dataset ``repo``, in any of its spellings.

    Letter case, percent-encoding (decoded until nothing changes) and Unicode compatibility
    forms are set aside, so ``%40`` or a full-width letter cannot hide a mention. Spellings
    that overlap at one place count once. A substring is enough: a dataset whose name merely
    contains this one's is counted too, which can only refuse, never admit, a load.
    """
    text = reference
    while (decoded := unquote(text)) != text:  # each pass that changes the text shortens it
        text = decoded
    text = unicodedata.normalize("NFKC", text).lower()
    spans = []
    for spelling in dataset_spellings(repo):
        start = text.find(spelling)
        while start != -1:
            spans.append((start, start + len(spelling)))
            start = text.find(spelling, start + 1)
    count, end = 0, -1
    for start, stop in sorted(spans):
        if start >= end:
            count += 1
        end = max(end, stop)
    return count


def url_revisions(urls: Iterable, repo: str) -> list[str]:
    """Every revision named by the requested dataset's source URLs (``hf://datasets/<repo>@<rev>/...``).

    A URL that does not name the dataset is not evidence and is skipped. A URL of the dataset
    that names no revision (``hf://datasets/<repo>/...``) is recorded as an empty revision,
    which refuses the load. A URL that names the dataset in any other form, or names it again
    after the revision that was read, is refused here: its revision cannot be read.
    """
    at_prefix = f"hf://datasets/{repo}@".lower()
    plain_prefix = f"hf://datasets/{repo}/".lower()
    found = []
    for url in urls:
        if not isinstance(url, str):
            raise RevisionMismatch(f"{repo}: a source URL in the metadata is {type(url).__name__}, not text")
        named = mentions(url, repo)
        if not named:
            continue
        low = url.lower()
        if low.startswith(at_prefix):
            revision = url[len(at_prefix) :].split("/", 1)[0]
        elif low.startswith(plain_prefix):
            revision = ""
        else:
            revision = None  # it names the dataset, but in no form whose revision can be read
        if revision is None or named > 1:
            raise RevisionMismatch(f"{repo}: source URL {url!r} names the dataset in a form whose revision "
                                   f"cannot be read, so it cannot be shown to be the pinned one")
        found.append(revision)
    return found


def path_revisions(paths: Iterable, repo: str) -> list[str]:
    """Every revision named by the requested dataset's cache paths.

    A path belongs to the dataset when one of its directories is the dataset's own cache
    directory: ``<org>___<name>/<config>/<version>/<revision>/...`` (datasets cache) or
    ``datasets--<org>--<name>/snapshots/<revision>/...`` (hub cache). The revision is read
    from its fixed place in that layout; a path of the dataset that is too short to hold
    one refuses. A path that names the dataset anywhere else (a hub-cache ``refs/`` or
    ``blobs/`` path, a second mention beside the one read) refuses too: every mention must
    be one whose revision is read. Paths that do not name the dataset are not evidence.
    """
    datasets_dir = repo.replace("/", "___").lower()
    hub_dir = "datasets--" + repo.replace("/", "--").lower()
    found = []
    for path in paths:
        if not isinstance(path, str):
            raise RevisionMismatch(f"{repo}: a cache file path in the metadata is {type(path).__name__}, not text")
        named = mentions(path, repo)
        if not named:
            continue
        parts = [part for part in path.split("/") if part]
        read = []
        for i, part in enumerate(parts):
            low = part.lower()
            if low == datasets_dir or (low == hub_dir and parts[i + 1 : i + 2] == ["snapshots"]):
                offset = 3 if low == datasets_dir else 2
                if len(parts) <= i + offset + 1:
                    raise RevisionMismatch(f"{repo}: cache path {path!r} does not hold a revision where one belongs")
                read.append(parts[i + offset])
        if len(read) != named:
            raise RevisionMismatch(f"{repo}: cache path {path!r} names the dataset in a form whose revision "
                                   f"cannot be read, so it cannot be shown to be the pinned one")
        found += read
    return found


def check_revision(found: list[str], pinned: str, what: str) -> None:
    """Refuse unless there is evidence and every revision named is the pinned one (any letter case)."""
    if not found:
        raise RevisionMismatch(f"{what}: the loaded data names no revision, so {pinned} cannot be confirmed")
    others = sorted({rev for rev in found if rev.lower() != pinned.lower()})
    if others:
        raise RevisionMismatch(f"{what}: asked for revision {pinned}, the loaded data also names {others}")


def loaded_revisions(dataset, repo: str) -> list[str]:
    """Every revision a loaded ``datasets.Dataset`` names for ``repo``, from URLs and cache paths.

    Metadata of an unexpected shape is a RevisionMismatch, never a TypeError or KeyError.
    """
    info = getattr(dataset, "info", None)
    checksums = getattr(info, "download_checksums", None) or {}
    if not isinstance(checksums, Mapping):
        raise RevisionMismatch(f"{repo}: download_checksums is {type(checksums).__name__}, not a mapping")
    cache_files = getattr(dataset, "cache_files", None) or []
    if not isinstance(cache_files, (list, tuple)):
        raise RevisionMismatch(f"{repo}: cache_files is {type(cache_files).__name__}, not a list")
    paths = []
    for entry in cache_files:
        if not isinstance(entry, Mapping) or "filename" not in entry:
            raise RevisionMismatch(f"{repo}: a cache_files entry has no filename: {entry!r}")
        paths.append(entry["filename"])
    return url_revisions(checksums.keys(), repo) + path_revisions(paths, repo)


def load_dataset_at(source: DatasetSource, loader: Callable | None = None):
    """Load ``source`` (repo, config, split) at its pinned revision, verified after loading.

    ``loader`` defaults to ``datasets.load_dataset``; tests pass a fake that returns a
    dataset recording some other revision. A split that cannot be had is ``SourceUnavailable``
    (``fetching``), naming it as ``dataset_source`` does.
    """
    if loader is None:
        from datasets import load_dataset as loader
    with fetching(dataset_source(source)):  # a split that cannot be had refuses, naming it
        dataset = loader(source.repo, source.config, revision=source.revision, split=source.split)
    what = f"{source.repo} ({source.config or 'default'}, {source.split})"
    check_revision(loaded_revisions(dataset, source.repo), source.revision, what)
    return dataset


# ---------------------------------------------------------------------------------------
# A source that cannot be had
# ---------------------------------------------------------------------------------------


def _unavailable_kinds() -> tuple:
    """Each kind of "cannot be had", strongest first, as (the libraries' exception types, why).

    The last is a weights file the model library cannot read, as the libraries say
    it (safetensors' ``SafetensorError`` for a truncated or garbled ``.safetensors`` file, measured
    with safetensors 0.7 and transformers 5.23; pickle's ``UnpicklingError`` for a ``.bin``).
    """
    import pickle

    from datasets.exceptions import DatasetNotFoundError
    from huggingface_hub import errors as hub_errors
    from safetensors import SafetensorError

    return (
        ((hub_errors.RevisionNotFoundError,), "the repository has no such revision"),
        ((hub_errors.RepositoryNotFoundError, hub_errors.DisabledRepoError, DatasetNotFoundError),
         "the Hub has no such repository, or it cannot be accessed"),
        ((hub_errors.RemoteEntryNotFoundError,), "a file it needs is not in the repository at that revision"),
        ((hub_errors.LocalEntryNotFoundError, hub_errors.OfflineModeIsEnabled, ConnectionError),
         "it is not in the local Hugging Face cache, and the Hub cannot be reached"),
        ((SafetensorError, pickle.UnpicklingError), "the weights file is corrupt: the model library cannot read it"),
    )


def causes(error: BaseException) -> list[BaseException]:
    """``error`` and the chain of exceptions behind it (``__cause__``, else an unsuppressed ``__context__``), each once."""
    chain, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(error)
        error = error.__cause__ if error.__cause__ is not None else (
            None if error.__suppress_context__ else error.__context__)
    return chain


def why_unavailable(error: BaseException) -> str | None:
    """Why the source a load failed on cannot be had, from the libraries' own exception types; None when it is not that.

    The reason is the strongest kind found anywhere in the chain of causes, followed by the
    library's own first line, so the user sees both the cause and the library's words.
    """
    chain = causes(error)
    for kinds, why in _unavailable_kinds():
        if any(isinstance(link, kinds) for link in chain):
            first = next((line.strip() for line in str(error).splitlines() if line.strip()), type(error).__name__)
            return f"{why} ({first})"
    return None


@contextlib.contextmanager
def fetching(source: str) -> Iterator[None]:
    """Load ``source`` (its description, as the refusal names it) inside; one that cannot be had is ``SourceUnavailable``.

    Wrap every load of a tokenizer, weights or a dataset split with it. A refusal raised inside
    (a revision that does not match its pin) passes through unchanged, as does any other
    exception (a crash): only the libraries' "cannot be had" becomes this refusal, raised from
    the library's error, with the message ``<source> cannot be had: <why> (<the library's first
    line>)``. ``tokenizer_source``, ``weights_source`` and ``dataset_source`` name the sources.
    """
    token = _FETCHING.set(source)
    try:
        yield
    except Refusal:
        raise
    except Exception as err:
        why = why_unavailable(err)
        if why is None:
            raise
        raise SourceUnavailable(f"{source} cannot be had: {why}") from err
    finally:
        _FETCHING.reset(token)


# The source the innermost ``fetching`` around this point names, for a loader that is not told one:
# ``stage.load_model`` refuses in its caller's words, so a pipeline's message is unchanged.
_FETCHING: contextvars.ContextVar[str | None] = contextvars.ContextVar("ludus_core_hub_fetching", default=None)


def _enclosing_source() -> str | None:
    """The description the innermost ``fetching`` around the caller names its source by; None outside any."""
    return _FETCHING.get()


def check_weights_mapped(source: str, loading_info: dict) -> None:
    """Refuse weights the model library could not map onto the architecture, from its own load report.

    ``loading_info`` is transformers' report of a load (``from_pretrained(...,
    output_loading_info=True, ignore_mismatched_sizes=True)``): ``missing_keys``, the model's
    tensors the file did not provide, which the library would fill with random values and only
    warn about; ``mismatched_keys``, (name, shape in the file, shape in the model), which it
    refuses unless told to ignore them; and ``error_msgs``. Any of them is ``SourceUnavailable``
    naming ``source`` and how many of each, with the first. Tensors the file holds that the model
    does not use (``unexpected_keys``) are the library's to ignore, as it does.
    """
    missing = sorted(loading_info.get("missing_keys") or ())
    mismatched = sorted(loading_info.get("mismatched_keys") or (), key=lambda item: str(item[0]))
    errors = list(loading_info.get("error_msgs") or ())
    parts = []
    if missing:
        parts.append(f"{len(missing)} of the model's tensors are not in it (first {missing[0]})")
    if mismatched:
        name, stored, wanted = mismatched[0]
        parts.append(f"{len(mismatched)} have another shape than the model's (first {name}: {tuple(stored)} in the file, "
                     f"{tuple(wanted)} by the configuration)")
    if errors:
        parts.append(f"{len(errors)} load error(s) (first: {str(errors[0]).splitlines()[0] if str(errors[0]) else ''})")
    if parts:
        raise SourceUnavailable(f"{source} cannot be had: the model library cannot map it onto the architecture: "
                                f"{'; '.join(parts)}")


def load_weights(source: str, load: Callable[[], tuple]):
    """A model's weights by ``load()``, refused when they cannot be loaded; return the model.

    ``load`` returns ``(model, loading_info)``, transformers' ``from_pretrained`` with
    ``output_loading_info=True`` and ``ignore_mismatched_sizes=True`` (so that a shape the file
    does not hold is reported, not raised as a bare ``RuntimeError``). It runs inside ``fetching``:
    a source that cannot be had, or a file the library cannot read, is ``SourceUnavailable``; and
    its report is read by ``check_weights_mapped``. Loading weights is the first use of a source,
    so this is the one way every pipeline loads a model's weights, and the library's own loader,
    ``stage.load_model``, comes through here too.
    """
    with fetching(source):
        model, loading_info = load()
    check_weights_mapped(source, loading_info)
    return model


def check_model_type(config: Mapping, source: str, *, directory: Path | None = None) -> None:
    """Refuse at validation a model whose ``config.json`` names a model type the model library cannot load.

    ``config`` is the model's ``config.json`` as the caller read it, as JSON (a JSON object, checked first);
    ``source`` names the model as a refusal does (``weights_source(model)``, or the folder). The type is looked up in
    transformers' own tables of names, as ``stage.load_model``'s ``AutoModelForCausalLM`` would look it up when the
    weights load: a type it does not know, one it knows with no causal language model, or a value that is not a type's
    name is ``SourceUnavailable``, one line naming ``config.json`` and the type, with the library's version. No model,
    configuration object or module of the model is built. The one exception: a type the library does not
    know whose own code this library accepts (``policy.REMOTE_CODE``) passes only when every entry of its auto_map is exactly an
    accepted one (``remote_code.accepted_config``: no other module, repository or class, AutoConfig included), and, when
    the caller gives the model's ``directory``, every pinned file there with its pinned hash (``remote_code.check_directory``);
    the load proves all of it again on the files it reads, before importing any. A ``config.json`` with no
    ``model_type`` passes (the library's to decide), as does anything that is not a mapping (the
    JSON-object check refuses it before this).
    """
    if not isinstance(config, Mapping) or policy.MODEL_TYPE_KEY not in config:
        return
    import transformers
    from transformers import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    from transformers.utils import CONFIG_NAME

    model_type = config[policy.MODEL_TYPE_KEY]
    library = f"the model library (transformers {transformers.__version__})"
    if not isinstance(model_type, str):
        why = "which is not the name of a model type"
    elif model_type not in CONFIG_MAPPING:
        from ludus_core import remote_code  # a type whose own code is accepted, its whole auto_map exact

        if remote_code.accepted_config(config, source):   # refuses an accepted type whose auto_map differs at all
            if directory is not None:  # the folder at hand: every pinned file's presence and hash too
                remote_code.check_directory(config, directory, source)
            return
        why = f"which {library} does not know"
    elif CONFIG_MAPPING[model_type] not in MODEL_FOR_CAUSAL_LM_MAPPING:
        why = f"which {library} has no causal language model for"
    else:
        return
    raise SourceUnavailable(f"{source} cannot be had: its {CONFIG_NAME} names the model type {model_type!r}, {why}")


def is_local_model(model) -> bool:
    """Whether a model config names a local full-model directory (``model.path``) rather than a pinned Hub repository."""
    return getattr(model, "path", None) is not None


def model_label(model) -> str:
    """A model config as a refusal names it: its name, repository and revision (the first 12 characters).

    A local directory (``model.path``) reads ``model <name> (the local directory <path>)``; a Hub
    model's words are the ones they always were.
    """
    if is_local_model(model):
        return f"model {model.name} (the local directory {model.path})"
    return f"model {model.name} ({model.repo} at revision {model.revision[:12]})"


def model_location(model) -> str:
    """What the model library is given for a model config: its local directory, or its Hub repository's id."""
    return model.path if is_local_model(model) else model.repo


def model_source_record(model) -> dict:
    """A model's source as plain data: ``{"path": ...}`` for a local directory, ``{"repo": ..., "revision": ...}`` for the Hub.

    The Hub's record is the mapping every manifest and cache key always held, so it keeps its bytes.
    """
    if is_local_model(model):
        return {"path": model.path}
    return {"repo": model.repo, "revision": model.revision}


def local_model_directory(model) -> Path:
    """A local model's directory, once it is proved to be one: it exists, is a directory, and is its own resolved path.

    Read from the file system alone, never the Hub. A directory that is not there, or a path that
    names a file, is a source that cannot be had (``SourceUnavailable``, naming the model); a path
    that resolves elsewhere (a link, say) is refused naming the path to write instead, so a run
    records, and later compares, the directory it really read.
    """
    path = Path(model.path)
    if not path.exists():
        raise SourceUnavailable(f"{model_label(model)} cannot be had: {path} does not exist")
    if not path.is_dir():
        raise SourceUnavailable(f"{model_label(model)} cannot be had: {path} is not a directory (a model is a directory "
                                f"of its weights, tokenizer and configuration files)")
    resolved = path.resolve()
    if resolved != path:
        raise ConfigError(f"model.path {path} is not resolved: it resolves to {resolved}; name that directory instead")
    refuse_uncovered_files(model, path)
    return path


class LocalSourceRefused(Refusal, ValueError):
    """A local model directory whose weights are not all its own files: a run could not freeze the bytes it would load."""


def weights_names() -> tuple[str, str, str, str]:
    """The weights files the model library reads a model from, in its own order and by its own names (transformers'
    constants): safetensors in one file, then its index of shards, then PyTorch's pickle in one file, then its index.

    The one home of that precedence for every reader of a model directory: this module's containment check and the SFT
    pipeline's header reader (``ludus_sft.model_check.weights_files``) pick the same file the loader does.
    """
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME

    return SAFE_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME, WEIGHTS_NAME, WEIGHTS_INDEX_NAME


def refuse_uncovered_files(model, directory: Path) -> None:
    """Refuse a local model directory any of whose weights the run's fingerprint would not cover (``LocalSourceRefused``).

    A local source is a directory holding all its full weights, and a run freezes it by hashing every file it lists
    (``stage.local_model_fingerprint``: ``Path.rglob``, which never descends into a link to a directory). So, before
    any header is read or any weights load, this refuses:

    * a link to a directory anywhere under it: the files behind it would load but never be hashed;
    * in the index of shards the model library would read (``weights_names``' order: an index is read only when no
      single weights file comes before it), an index that is not a JSON object with a non-empty ``weight_map`` of
      file names, and any shard name that is empty, absolute, holds ``..`` or ``.`` parts or is not written plainly,
      or that names no file in the directory.

    A leaf link to a file (a Hugging Face snapshot's link to its blob) is allowed: the fingerprint hashes the bytes it
    reaches. Reads file names and the index only; a pinned Hub model is never checked here.
    """
    import json
    from pathlib import PurePosixPath

    label = model_label(model)
    for entry in sorted(directory.rglob("*")):
        if entry.is_symlink() and entry.is_dir():
            raise LocalSourceRefused(f"{label}: {entry} is a link to a directory, whose files a run's fingerprint of the "
                                     f"source would not cover; copy them into the directory instead")
    names = weights_names()
    chosen = next((name for name in names if (directory / name).exists()), None)
    if chosen not in (names[1], names[3]):  # a single weights file, or none: no index to read
        return
    index = directory / chosen
    try:
        record = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise LocalSourceRefused(f"{label}: its {chosen} cannot be read as JSON ({type(err).__name__})") from None
    weight_map = record.get("weight_map") if isinstance(record, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise LocalSourceRefused(f"{label}: its {chosen} has no weight_map of tensor names to shard files")
    misnamed = next((value for value in weight_map.values() if not isinstance(value, str)), None)
    if misnamed is not None or None in weight_map.values():  # its type first: a list or an object cannot be a file name
        raise LocalSourceRefused(f"{label}: its {chosen} names a shard by {misnamed!r}, which is not a file name; every "
                                 f"shard must be one of the directory's own files")
    for shard in sorted(set(weight_map.values())):
        plain = isinstance(shard, str) and shard and not PurePosixPath(shard).is_absolute() \
            and PurePosixPath(shard).as_posix() == shard and not {"..", "."} & set(PurePosixPath(shard).parts) \
            and "\\" not in shard
        if not plain:
            raise LocalSourceRefused(f"{label}: its {chosen} names the shard {shard!r}, which is not a plain file name "
                                     f"inside the directory; every shard must be one of the directory's own files")
        if not (directory / shard).is_file():
            raise LocalSourceRefused(f"{label}: its {chosen} names the shard {shard!r}, which is not in the directory")


def model_directory(source: str, model, *, filename: str = policy.TOKENIZER_PROBE_FILE) -> Path:
    """The directory a model's files are read from at validation, from the file system alone; refused when absent.

    The one way validation finds a model's files: a local model's own directory
    (``local_model_directory``), or a Hub model's pinned snapshot in the local cache
    (``cached_snapshot``, holding ``filename``, refused naming ``source`` when it is not there), so the
    header readers and caches that read a snapshot read a local directory unchanged. A local
    directory is checked as local bytes: it never pretends to be a Hub commit.
    """
    if is_local_model(model):
        return local_model_directory(model)
    return cached_snapshot(source, model.repo, model.revision, filename=filename)


def tokenizer_source(model) -> str:
    """The description ``fetching`` names a model's tokenizer by."""
    return f"the tokenizer of {model_label(model)}"


def weights_source(model) -> str:
    """The description ``fetching`` names a model's weights by."""
    return f"the weights of {model_label(model)}"


def dataset_source(source: DatasetSource) -> str:
    """The description ``fetching`` names a dataset split by: its repository, configuration, split and revision."""
    return f"the dataset {source.repo} ({source.config or 'default'}, {source.split}) at revision {source.revision[:12]}"


# ---------------------------------------------------------------------------------------
# Looking in the cache without asking the Hub
# ---------------------------------------------------------------------------------------


def cached_snapshot(source: str, repo: str, revision: str, *, filename: str = policy.TOKENIZER_PROBE_FILE,
                    repo_type: str = "model") -> Path:
    """The local cache's directory of ``repo`` at ``revision``, found from the file system alone; refused when absent.

    For validation, which never downloads: it reads only the local Hugging Face cache (through
    ``huggingface_hub.try_to_load_from_cache``, which makes no network call) and returns the
    pinned snapshot holding ``filename`` (``policy.TOKENIZER_PROBE_FILE`` by default, the file a
    tokenizer's loading starts from), a directory to load from as a local folder. When the cache
    does not hold it, whether the source would load cannot be told without asking the Hub, so it
    refuses (``SourceUnavailable``, naming ``source``: ``tokenizer_source(model)``, say).
    """
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo, filename, revision=revision, repo_type=repo_type)
    if not isinstance(found, str):  # None (not cached) or the cache's marker of a file the revision lacks
        raise SourceUnavailable(f"{source} cannot be had: it is not in the local Hugging Face cache (looked at "
                                f"locally only: validation never downloads)")
    return Path(found).parent
