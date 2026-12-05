"""What validation reads and checks of a model.

Every command that takes a model (``data``, ``probe``, and ``train`` on a fresh start) names it
by a model config, a file or a name the library ships, which pins a Hub repository at a commit and
either loads that repository's weights or builds a seeded random model of a known family on its
tokenizer. The model config itself is checked when it loads (``config.load`` builds
``ModelConfig`` and ``RandomInit``, which check their ranges, the seed and that transformers knows
the family), before this module runs.

**Validation never builds a model**. It does not construct an architecture, run a
forward pass, extrapolate a size, weigh memory or bound a layer count: doing so would be stricter than
the model library (it could refuse a valid mixture-of-experts model), it could itself
exhaust memory, and it would model the architecture itself. Of a model, validation checks
these and no more:

1. **The pinned snapshot is found in the local Hugging Face cache**, from the file system alone
   (``hub.cached_snapshot``: validation never downloads). Not there while the Hub cannot
   be reached (``HF_HUB_OFFLINE``): the run could not get it either, so validation refuses now
   (a source that cannot be had). Not there while the Hub can be reached: the run
   downloads it; validation says so (``ModelMetadata.deferred``) and asks nothing of the network.
2. **Each metadata file matches its recorded hash** (``policy.MODEL_METADATA_FILES``):
   huggingface_hub stores each file of a snapshot as a blob named by its git object id (a file kept
   with Git LFS, by its SHA-256), so a file damaged after it was downloaded is told from its own
   bytes, whatever a loader would make of it.
3. **``config.json`` is a JSON object**, read as JSON by this module (``json.loads`` of its text),
   never through the model library's configuration class, which
   can itself expand a hostile file without bound. A model type that runs its
   own code (ludus_core's ``policy.REMOTE_CODE``, K2 Horizon) passes only
   with its whole accepted auto_map and every pinned code file of the snapshot present with its
   pinned sha256 (``check_remote_code``), before the tokenizer loads and before anything is
   imported; the run's load proves it all again, at the folder and at the import.
4. **The tokenizer loads**, from the snapshot as the run loads it, with the chat format the model
   config names installed (one of ``ludus_core.policy.CHAT_FORMATS``), and the generation config the run builds from it (``stage.generation_config``): the
   two things the stage needs of a model itself, a chat template and an end-of-turn
   token inside the vocabulary.
5. **The weights file's header can be read** (the tensors' names and shapes, no tensor is read:
   a safetensors file's JSON header, or a ``pytorch_model.bin``'s pickled index loaded onto the
   meta device, as the model library would load the file), for a model whose weights are
   loaded, and the index of a sharded file. Its
   input embedding's row count is read from it (``ModelMetadata.embedding_rows``) for the one
   exact check of the vocabulary (``ludus_sft/vocabulary.py``); when the header shows no input
   embedding under a name the check knows, the count is ``vocab_size`` in ``config.json``, read
   as JSON. Not in the cache: as in 1.

**The trust boundary**: a model's files are trusted as far as their recorded
hashes, and a model repository written to exhaust memory is not defended against. A file whose
bytes match the name the cache keeps it by is taken as the repository published it: a whole
``config.json`` of ``{}``, a ``generation_config.json`` the library cannot parse (its weights'
loader then makes one of its own), or a configuration only a forward pass shows to be nonsense,
passes validation, and the run refuses it where the library does (the weights' load)
or crashes with its traceback. The model library reads files of the snapshot itself,
too: transformers' ``AutoTokenizer`` builds the model's configuration while it loads the
tokenizer, so a ``config.json`` written to expand without bound (a
GPT-Neo configuration whose ``attention_types`` repeat 2**32 times) exhausts memory inside the
library in validation and in the run alike. That is outside the boundary and is not chased.

Anything found wrong is a ``ModelRefused`` (one line naming the model, the file and why), or the
library's ``hub.SourceUnavailable`` for a source the run could not get. Checks are remembered
while the snapshot's files are unchanged (each one's size and modification time), so a process
that validates many commands, a test run, loads each snapshot's tokenizer once.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from ludus_core import chat, hub
from ludus_core import policy as core_policy
from ludus_core.phases import Refusal
from ludus_sft import policy

# How the library says a source is not in the local cache while the Hub cannot be reached (hub._unavailable_kinds).
NOT_CACHED_OFFLINE = "it is not in the local Hugging Face cache, and the Hub cannot be reached (HF_HUB_OFFLINE is set)"
# Where a refusal says a model's files are: a Hub model's pinned snapshot (the words every refusal always used), or a
# local full-model directory's own files (``files_place``).
CACHE_PLACE = "in the local Hugging Face cache"
LOCAL_PLACE = "in its local directory"


class ModelRefused(Refusal, ValueError):
    """A model's files in the local cache are damaged, or are not what a model's files must at least be."""


@dataclass(frozen=True, eq=False)
class ModelMetadata:
    """What validation read of a model: the snapshot it checked, or why the run reads it instead.

    ``snapshot`` is the pinned snapshot's directory in the local cache; it is None when the cache
    does not hold it and the Hub can be reached, and ``deferred`` then says what the run will
    download. ``deferred`` is also set when only the weights are missing. ``tokenizer`` is the
    tokenizer validation loaded (None when the snapshot is not there), which locates the data
    cache for the vocabulary check; ``embedding_rows`` the model's input embedding rows
    (``embedding_rows``), None when they cannot be told before the run.
    """

    snapshot: Path | None
    deferred: str | None = None
    tokenizer: object = None
    embedding_rows: int | None = None
    parameters: object = None  # the weights' header as the disk plan counts it (ludus_core.disk.ParameterCount), or None

    def note(self) -> str:
        """The ``--check`` line's word on the model's files: what the run downloads, or nothing when all was checked."""
        return f"; {self.deferred}" if self.deferred else ""


@dataclass(frozen=True)
class SnapshotCheck:
    """What one snapshot gave the checks of its files: the tokenizer it loads, and its ``config.json`` as a mapping."""

    tokenizer: object
    config: dict


def check_model(model) -> ModelMetadata:
    """Read and check what validation reads of ``model`` (a ``ModelConfig``); the module docstring says what, and no more.

    Refuses (``ModelRefused``, ``hub.SourceUnavailable``) what the run could not use; never
    downloads, never asks the Hub, never builds a model. A local full-model directory
    (``model.path``) is checked the same way, from its own files (``hub.local_model_directory``:
    it exists, is a directory, is resolved), and has nothing to download, so its weights are
    never left to the run: a directory without full weights is refused now, as is one holding an
    adapter or a quantized model (``refuse_unless_full_weights``, for a Hub snapshot too).
    """
    snapshot = find_snapshot(model)
    if snapshot is None:
        return ModelMetadata(None, f"its files are not in the local Hugging Face cache yet: the run downloads them "
                                   f"({hub.tokenizer_source(model)})")
    label, place = hub.model_label(model), files_place(model)
    if hub.is_local_model(model):  # the adapter preflight, before the tokenizer or config.json is read
        refuse_adapter_files(label, snapshot, place)
    checked = _snapshot_checked(label, snapshot, snapshot_state(snapshot), model.chat_format, place)
    if model.random_init is not None:  # reads no weights: its embedding is built on the tokenizer
        return ModelMetadata(snapshot, None, checked.tokenizer, random_embedding_rows(checked.tokenizer))
    refuse_unless_full_weights(label, snapshot, checked.config, place)
    shapes = _weights_checked(label, snapshot, snapshot_state(snapshot), place)
    if shapes is None:
        if hub.is_local_model(model):  # nothing to download: a directory without full weights cannot be trained
            raise ModelRefused(f"{label}: {place} there are no complete full weights (one of "
                               f"{', '.join(weights_names())}, an index with every shard it names); "
                               f"full-parameter fine-tuning needs a directory holding the full model's weights")
        if hub_unreachable():
            raise hub.SourceUnavailable(f"{hub.weights_source(model)} cannot be had: {NOT_CACHED_OFFLINE}")
        return ModelMetadata(snapshot, f"its weights are not in the local Hugging Face cache yet: the run downloads "
                                       f"them ({hub.weights_source(model)})", checked.tokenizer)
    return ModelMetadata(snapshot, None, checked.tokenizer, input_embedding_rows(checked.config, shapes),
                         parameter_count(checked.config, shapes))


def parameter_count(config: dict, shapes: dict[str, tuple]):
    """The model's parameters as the disk plan counts them, from its weights' header: every tensor's
    shape, with the input embedding the model library names (``embedding_tensor_name``) counted as one whose 8-bit
    optimizer state stays in 32 bits. Read, never built."""
    from ludus_core import disk

    name = embedding_tensor_name(config.get("model_type"))
    return disk.ParameterCount.from_shapes(shapes, embeddings=[name] if name else [])


def local_parameter_count(model):
    """``parameter_count`` of ``model``'s weights in the local cache, for the run's disk plan; None when they are not there.

    Reads, never downloads: the run calls it before its weights load, so a model whose weights the run downloads has
    no count (and no plan) in that session. A seeded random model reads no weights (its repository's are another
    model's): None, and the run counts the model it builds (``disk_plan.run_count``).
    """
    if model.random_init is not None:
        return None
    try:
        snapshot = source_directory(model)
    except hub.SourceUnavailable:
        return None
    label, place = hub.model_label(model), files_place(model)
    shapes = _weights_checked(label, snapshot, snapshot_state(snapshot), place)
    return None if shapes is None else parameter_count(config_mapping(label, snapshot, place), shapes)


def rope_types(config) -> list[str]:
    """The rotary-embedding types ``config.json`` names, as transformers 5.23 reads them, nothing built.

    Read in ``modeling_rope_utils`` (as ludus-rl's ``model_metadata.rope_types`` reads them): ``rope_scaling`` when it is
    given, else ``rope_parameters``; each one's ``rope_type``, else its older ``type``, else ``"default"``; one set of
    parameters for the whole model or one per layer type (a mapping of mappings). A value that is not a mapping names
    none here: the model library refuses it when it builds the model. For ``check_buffers_on_cards``.
    """
    from collections.abc import Mapping

    rope = config.get("rope_scaling") or config.get("rope_parameters")
    if not isinstance(rope, Mapping):
        return []
    nested = [value for value in rope.values() if isinstance(value, Mapping)]
    kinds = (params.get("rope_type", params.get("type", "default")) for params in (nested or [rope]))
    return [kind for kind in kinds if isinstance(kind, str)]


def check_buffers_on_cards(model, workers: int) -> None:
    """Refuse, before any run exists, a run on several cards of a model whose ``config.json`` names a rotary embedding
    that recomputes its frequencies from the length it sees.

    With several workers buffers are not broadcast (``trainer.several_workers_arguments``), so each worker would keep
    its own copy of such an embedding's frequencies, changed by what it alone saw. The run refuses that once the model is
    built (the library's ``stage.refuse_changing_buffers``, after its run folder exists); what ``config.json`` shows
    (``rope_types``, judged by the library's ``stage.changes_with_length``) is refused here instead, in the library's
    class (``ChangingBuffersRefused``) and in ludus_rl's words, at validation and again for the cards a run is admitted
    to. What it cannot show stays the run's refusal: a layer that keeps running statistics is part of a model's code, a
    model whose files the run downloads has no local ``config.json`` yet, and a seeded random model's configuration is
    its ``random_init`` (its repository's ``config.json`` is another model's). One card is never refused.
    """
    if workers <= 1 or model.random_init is not None:
        return
    from ludus_core import stage

    try:
        snapshot = source_directory(model)
    except hub.SourceUnavailable:
        return
    label = hub.model_label(model)
    changing = [kind for kind in rope_types(config_mapping(label, snapshot, files_place(model)))
                if stage.changes_with_length(kind)]
    if changing:
        raise stage.ChangingBuffersRefused(
            f"a run on {workers} workers needs a model whose buffers training does not change: "
            f"{label}'s config.json names a rotary embedding of type {changing[0]!r}, which recomputes its frequencies "
            f"from the length it sees; the workers do not share buffers, so each would keep its own and the steps would "
            f"differ with the number of cards: train it on one card")


def embedding_rows(model, tokenizer) -> int | None:
    """The input embedding rows of the model ``model`` names, as far as the local cache tells them; None when it cannot.

    For the vocabulary check at the start of a run (``ludus_sft/vocabulary.py``), where the plan's
    metadata may not be at hand (the Python API) or the weights have been downloaded since: a
    random model's rows come from ``tokenizer`` (``random_embedding_rows``), loaded weights' from
    their header in the local snapshot (``input_embedding_rows``). Reads, never downloads.
    """
    if model.random_init is not None:
        return random_embedding_rows(tokenizer)
    try:
        snapshot = source_directory(model)
    except hub.SourceUnavailable:
        return None
    label, place = hub.model_label(model), files_place(model)
    shapes = _weights_checked(label, snapshot, snapshot_state(snapshot), place)
    if shapes is None:
        return None
    return input_embedding_rows(config_mapping(label, snapshot, place), shapes)


def files_place(model) -> str:
    """Where a refusal says a model's files are: ``in the local Hugging Face cache`` for a Hub model (as always), or
    ``in its local directory`` for a local full-model directory."""
    return LOCAL_PLACE if hub.is_local_model(model) else CACHE_PLACE


def source_directory(model) -> Path:
    """The directory a model's files are read from, from the file system alone: the one way this module finds them.

    A local model's own directory, or a Hub model's pinned snapshot in the local cache, through the library's
    ``hub.model_directory``; refused (``hub.SourceUnavailable``) when it is not there. The header readers and the
    remembered checks below read either alike.
    """
    return hub.model_directory(hub.tokenizer_source(model), model)


def refuse_unless_full_weights(label: str, directory: Path, config: dict, place: str = CACHE_PLACE) -> None:
    """Refuse, from its files alone, a model directory that holds an adapter or a quantized model, not full weights.

    Full-parameter fine-tuning starts from the full model's own weights, so nothing is substituted, merged or
    quantized here: an adapter's files (``policy.ADAPTER_FILES``: a PEFT adapter, which needs its base model), a
    ``config.json`` that records a quantization (``quantization_config``), or weights only in a quantized single-file
    format (``policy.QUANTIZED_ONLY_SUFFIXES``, GGUF) are each a ``ModelRefused`` saying what is needed instead. Reads
    file names and the configuration already read as JSON; builds and loads nothing. The loaded policy is checked
    again in the run (``ludus_core.stage.full_parameter_record``).
    """
    refuse_adapter_files(label, directory, place)
    if core_policy.QUANTIZATION_CONFIG_KEY in config:
        raise ModelRefused(f"{label}: its config.json {place} records a {core_policy.QUANTIZATION_CONFIG_KEY}, so its "
                           f"weights are quantized; full-parameter fine-tuning needs the unquantized full weights")
    quantized = sorted(p.name for p in directory.iterdir() if p.suffix in policy.QUANTIZED_ONLY_SUFFIXES)
    if quantized and weights_files(label, directory, place) is None:
        raise ModelRefused(f"{label}: {place} there are only quantized weights ({', '.join(quantized)}); "
                           f"full-parameter fine-tuning needs the unquantized full weights")


def refuse_adapter_files(label: str, directory: Path, place: str = CACHE_PLACE) -> None:
    """Refuse a model directory holding a PEFT adapter's files (``policy.ADAPTER_FILES``), from their names alone.

    The adapter preflight. An adapter means nothing without its base model, and full-parameter fine-tuning starts from
    the full weights alone, so the refusal (``ModelRefused``) says what to do instead: merge the adapter into its base
    and start from the merged model's own directory. It reads only whether those files exist: no tokenizer,
    configuration or model is loaded and no base model is looked up or inferred. So every route to a local directory
    calls it before anything else reads the directory's files (``local_source.init_model`` and
    ``local_source.check_local_model``, which a local YAML and ``sources.load_tokenizer`` pass through, and
    ``check_model``), and a bare adapter export, with no tokenizer or ``config.json``, gets this refusal rather than a
    tokenizer's error. ``refuse_unless_full_weights`` calls it too, for a Hub snapshot as for a local directory.
    """
    adapter = sorted(name for name in policy.ADAPTER_FILES if (directory / name).exists())
    if adapter:
        raise ModelRefused(f"{label}: {place} there is a PEFT adapter ({', '.join(adapter)}), not only a full model; "
                           f"full-parameter fine-tuning needs the full weights alone: merge the adapter into its base "
                           f"model and save the merged model to a directory of its own, then start from that")


def find_snapshot(model) -> Path | None:
    """The pinned snapshot of ``model`` in the local cache; None when it is not there and the Hub can be reached.

    Not there while the Hub cannot be reached is a refusal: the run could not get it either. A
    repository name huggingface_hub rejects (``HFValidationError``) is refused whatever the network.
    A local model's directory is its own (``hub.local_model_directory``), never None: a directory
    that is not there is refused, since nothing could download it.
    """
    from huggingface_hub.errors import HFValidationError

    if hub.is_local_model(model):
        return hub.local_model_directory(model)

    source = hub.tokenizer_source(model)
    try:
        return hub.cached_snapshot(source, model.repo, model.revision)
    except HFValidationError as err:  # no cache entry, and no download, can be named by it
        raise ModelRefused(f"{hub.model_label(model)}: its repository is not a name the Hugging Face Hub accepts, so "
                           f"it can neither be in the local cache nor be downloaded ({said(err)})") from err
    except hub.SourceUnavailable:
        if not hub_unreachable():
            return None
        raise hub.SourceUnavailable(f"{source} cannot be had: {NOT_CACHED_OFFLINE}") from None


def hub_unreachable() -> bool:
    """Whether this process may not reach the Hub (``HF_HUB_OFFLINE``, as huggingface_hub reads it)."""
    from huggingface_hub import is_offline_mode

    return bool(is_offline_mode())


def snapshot_state(snapshot: Path) -> tuple:
    """Each entry of the snapshot with the file it resolves to, its size and modification time: what a remembered check keys on."""
    state = []
    for path in sorted(snapshot.iterdir()):
        try:
            info = path.stat()
        except OSError:  # a link to a blob that is gone: part of the state, so a check sees it
            state.append((path.name, None, None, None))
            continue
        state.append((path.name, os.path.realpath(path), info.st_size, info.st_mtime_ns))
    return tuple(state)


@functools.lru_cache(maxsize=policy.TOKENIZERS_REMEMBERED)
def _snapshot_checked(label: str, snapshot: Path, state: tuple, chat_format: str,
                      place: str = CACHE_PLACE) -> SnapshotCheck:
    """Checks 2 to 4 of the module docstring, remembered per snapshot, its files' state (``state``, the key only) and format.

    Loading the tokenizer is most of a check's time, and many models share a
    snapshot: every random model of the shipped repository. A check that refuses is not
    remembered (``lru_cache`` keeps only returned values), so a damaged snapshot is examined
    again each time.
    """
    del state  # the key only: a changed file makes another key
    check_files(label, snapshot, place)
    config = config_mapping(label, snapshot, place)
    # a model type the model library cannot load is refused here, in one line,
    # not when its weights load; the type is looked up in transformers' tables, nothing is built.
    hub.check_model_type(config, label)
    check_remote_code(config, snapshot, label)   # the code files' hashes too, before the tokenizer loads
    if place == CACHE_PLACE:  # a Hub snapshot's call, as it always was (a test wraps the loader with positions only)
        return SnapshotCheck(load_tokenizer(label, snapshot, chat_format), config)
    return SnapshotCheck(load_tokenizer(label, snapshot, chat_format, place), config)


def check_remote_code(config: dict, snapshot: Path, label: str) -> None:
    """A model whose ``config.json`` names a type that runs its own code (ludus_core's ``policy.REMOTE_CODE``, K2
    Horizon) is validated with the snapshot it will be loaded from: every auto_map entry exactly an accepted one and
    every pinned code file present there with its pinned sha256 (``remote_code.check_directory``), else
    ``RemoteCodeRefused``, one line. Any other model: nothing. Nothing is imported. A ludus_core without remote code
    (no ``ludus_core.remote_code``) knows no such type, and its own ``hub.check_model_type`` has refused it already."""
    try:
        from ludus_core import remote_code
    except ImportError:
        return
    remote_code.check_directory(config, snapshot, label)


@functools.lru_cache(maxsize=policy.TOKENIZERS_REMEMBERED)
def _weights_checked(label: str, snapshot: Path, state: tuple, place: str = CACHE_PLACE) -> dict[str, tuple] | None:
    """Check 5, remembered as checks 2 to 4 are: every tensor's name and shape in the weights' header; None when the snapshot holds no weights."""
    del state  # the key only, as in _snapshot_checked
    files = weights_files(label, snapshot, place)
    if files is None:
        return None
    found: dict[str, tuple] = {}
    for path in files:
        found.update(header_shapes(label, path, place))
    return found


# ---------------------------------------------------------------------------------------
# Check 2: every metadata file against the name the cache keeps it by
# ---------------------------------------------------------------------------------------


def check_files(label: str, snapshot: Path, place: str = CACHE_PLACE) -> None:
    """Refuse a metadata file of the snapshot whose bytes are not those the cache names it by (``content_id``).

    Only files kept as links to blobs can be checked so; a file copied into the snapshot (a cache
    made without symbolic links) is left to the loads that follow.
    """
    for name in policy.MODEL_METADATA_FILES:
        path = snapshot / name
        if not path.is_symlink() or not path.exists():
            continue
        named = Path(os.readlink(path)).name.lower()
        found = content_id(path, len(named))
        if found is not None and found != named:
            raise ModelRefused(f"{label}: its {name} {place} is damaged (its bytes hash to "
                               f"{found[:core_policy.HASH_DISPLAY_LENGTH]}, the cache names it "
                               f"{named[:core_policy.HASH_DISPLAY_LENGTH]}); delete it from the cache so the run "
                               f"downloads it again")


def content_id(path: Path, length: int) -> str | None:
    """The id a blob of ``length`` hex characters is named by, computed from ``path``'s bytes; None for another naming.

    40 characters: the git object id of a blob, SHA-1 over ``blob <size>\\0`` and the bytes (a file
    the repository keeps in git). 64: the SHA-256 of the bytes (a file kept with Git LFS).
    """
    if length == policy.GIT_OBJECT_ID_HEX_LENGTH:
        digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    elif length == core_policy.SHA256_HEX_LENGTH:
        digest = hashlib.sha256()
    else:
        return None
    with open(path, "rb") as stream:
        while chunk := stream.read(core_policy.HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------
# Check 3: config.json is a JSON object, read as JSON here
# ---------------------------------------------------------------------------------------


def config_mapping(label: str, snapshot: Path, place: str = CACHE_PLACE) -> dict:
    """The snapshot's ``config.json`` as a mapping, read as JSON by this module; refused when it is there and not a JSON object.

    Never through transformers' configuration class. A snapshot without a
    ``config.json`` gives an empty mapping: whether the model's loads need one is theirs to say,
    not this check's.
    """
    from transformers.utils import CONFIG_NAME

    path = snapshot / CONFIG_NAME
    if not path.exists():
        return {}
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:  # unreadable, not UTF-8 text, or not JSON
        raise ModelRefused(f"{label}: its {CONFIG_NAME} {place} is not a JSON object ({said(err)})") from err
    if not isinstance(found, dict):
        raise ModelRefused(f"{label}: its {CONFIG_NAME} {place} is not a JSON object "
                           f"(it holds a JSON {type(found).__name__})")
    return found


# ---------------------------------------------------------------------------------------
# Check 4: the tokenizer, as the run loads it
# ---------------------------------------------------------------------------------------


def load_tokenizer(label: str, snapshot: Path, chat_format: str, place: str = CACHE_PLACE):
    """The tokenizer from the snapshot, with ``chat_format`` installed, and the generation config the run builds from it; refused when either fails.

    A tokenizer whose control tokens the format cannot find (``tulu`` on Qwen's vocabulary, which
    has no ``<|pad|>``) is refused here, as is one that loads as another class than its file
    describes (``chat.TokenizerFileMismatch``).
    """
    from ludus_core import stage

    try:
        tokenizer = chat.load_tokenizer(str(snapshot), None, local_files_only=True, chat_format=chat_format)
        stage.generation_config(tokenizer)
    except Refusal:
        raise
    except Exception as err:  # noqa: BLE001 - whatever the libraries raise on a file they cannot use
        raise ModelRefused(f"the tokenizer of {label} {place} cannot be loaded ({said(err)})") from err
    return tokenizer


# ---------------------------------------------------------------------------------------
# Check 5: the weights file's header can be read, and the input embedding's rows from it
# ---------------------------------------------------------------------------------------


def weights_files(label: str, snapshot: Path, place: str = CACHE_PLACE) -> list[Path] | None:
    """The weights files the model library's loader would read from the snapshot; None when the snapshot holds none.

    In transformers 5.23's own order (``modeling_utils``, for a pinned revision): ``model.safetensors``,
    else its index of shards; else, the repository having no safetensors file of any kind,
    ``pytorch_model.bin``, else its index. The Allen Institute's SFT and DPO stages of OLMo 2 1B ship
    ``pytorch_model.bin`` only, and the library loads it, so it is weights like any other.
    """
    names = weights_names()
    for single, index in (names[0:2], names[2:4]):
        if (snapshot / single).exists():
            return [snapshot / single]
        if (snapshot / index).exists():
            return sharded_files(label, snapshot, index, place)
    return None


def weights_names() -> tuple[str, str, str, str]:
    """The weights files the model library reads, in its own order and by its own names: the shared library's one home
    of that precedence (``hub.weights_names``), so this reader and the local source's containment check pick alike."""
    return hub.weights_names()


def sharded_files(label: str, snapshot: Path, index: str, place: str = CACHE_PLACE) -> list[Path] | None:
    """The shards a weights index names (its ``weight_map``); None when any is not in the snapshot; refused when the index cannot be read."""
    try:
        shards = sorted(set(json.loads((snapshot / index).read_text())["weight_map"].values()))
    except Exception as err:  # noqa: BLE001 - an index that is not the loader's format
        raise ModelRefused(f"{label}: its {index} {place} cannot be read ({said(err)})") from err
    paths = [snapshot / shard for shard in shards]
    return paths if all(path.exists() for path in paths) else None


def header_shapes(label: str, path: Path, place: str = CACHE_PLACE) -> dict[str, tuple]:
    """Each tensor's name and shape from a weights file's header, no tensor read; refused when the header cannot be read.

    A safetensors file's header is its JSON prefix (``safetensors.safe_open``). A PyTorch file
    (``pytorch_model.bin``) has its index of tensors in its pickle: it is read as the model
    library reads it, ``torch.load`` with ``weights_only=True``, onto PyTorch's meta device and
    memory-mapped (``mmap``, for the zip format every recent file has), so no tensor's bytes are
    read, however large the file.
    """
    try:
        if path.name.endswith(".safetensors"):
            return safetensors_shapes(path)
        return pickled_shapes(path)
    except Exception as err:  # noqa: BLE001 - a truncated or foreign file: the reading library's own error
        raise ModelRefused(f"{label}: its weights {place} ({path.name}) cannot be read ({said(err)})") from err


def safetensors_shapes(path: Path) -> dict[str, tuple]:
    """Each tensor's name and shape from a safetensors file's JSON header."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as opened:
        return {name: tuple(opened.get_slice(name).get_shape()) for name in opened.keys()}


def pickled_shapes(path: Path) -> dict[str, tuple]:
    """Each tensor's name and shape from a PyTorch weights file, loaded onto the meta device (no tensor's bytes read)."""
    import zipfile

    import torch

    state = torch.load(str(path), map_location="meta", weights_only=True, mmap=zipfile.is_zipfile(path))
    if not isinstance(state, dict):
        raise TypeError(f"it holds a {type(state).__name__}, not a mapping of tensors")
    return {name: tuple(tensor.shape) for name, tensor in state.items() if isinstance(tensor, torch.Tensor)}


def random_embedding_rows(tokenizer) -> int:
    """A random model's input embedding rows: one per token of its tokenizer, as ``stage.build_random_model`` builds it (``vocab_size=len(tokenizer)``)."""
    return len(tokenizer)


def input_embedding_rows(config: dict, shapes: dict[str, tuple]) -> int | None:
    """The model's number of input embedding rows: from the weights' header, else ``vocab_size`` in ``config.json``.

    The header first (``header_embedding_rows``); when it shows no input embedding under a name the
    check knows, the rows are ``config.json``'s ``vocab_size``, read as JSON (``config_vocab_size``), which is what the library sizes the embedding by when it
    builds the model. None when neither tells.
    """
    found = header_embedding_rows(config, shapes)
    return found if found is not None else config_vocab_size(config)


def header_embedding_rows(config: dict, shapes: dict[str, tuple]) -> int | None:
    """The rows of the input embedding in a weights header, named by the model library; None when it names none the header holds.

    Which tensor is the input embedding is the model library's to say, not a list of ours: each
    causal-LM class transformers maps ``config.json``'s ``model_type`` to declares, in
    ``_tied_weights_keys``, the input embedding its output head ties to (Qwen3's and OLMo 2's
    ``model.embed_tokens.weight``, GPT-2's ``transformer.wte.weight``). The class is looked up by
    name and never instantiated, and the configuration is the mapping read as JSON (check 3). A
    header keeping the tensor without the class's ``base_model_prefix`` (a checkpoint saved from
    the base model, which the loader maps) is read under that name too.
    """
    name = embedding_tensor_name(config.get("model_type"))
    if name is None:
        return None
    prefix = (getattr(causal_lm_class(config.get("model_type")), "base_model_prefix", "") or "") + "."
    for candidate in (name, name.removeprefix(prefix)):
        shape = shapes.get(candidate)
        if shape is not None and len(shape) == 2:
            return int(shape[0])
    return None


def config_vocab_size(config: dict) -> int | None:
    """``vocab_size`` of a ``config.json`` read as JSON, when it is a positive whole number (not a boolean); else None.

    The fallback for the embedding rows. A value that is not one is no number to compare
    with, so the check makes no comparison rather than refuse what the model library may load.
    """
    value = config.get("vocab_size")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def causal_lm_class(model_type):
    """The causal-LM class transformers maps a ``model_type`` to, looked up by name (not built); None for one it does not know."""
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if not isinstance(model_type, str):
        return None
    name = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(model_type)
    return getattr(transformers, name, None) if name else None


def embedding_tensor_name(model_type) -> str | None:
    """The state-dict name of the input embedding the class of ``model_type`` declares its output head tied to; None when it declares none.

    In transformers 5.23 ``_tied_weights_keys`` maps each tied tensor to its source (``{"lm_head.weight":
    "model.embed_tokens.weight"}``); a weight tied to a weight is the output head's to the input
    embedding (a bias tied to a bias is not). Most causal-LM classes declare exactly one.
    """
    tied = getattr(causal_lm_class(model_type), "_tied_weights_keys", None)
    if not isinstance(tied, dict):
        return None
    sources = {source for target, source in tied.items()
               if isinstance(target, str) and isinstance(source, str) and target.endswith(".weight")
               and source.endswith(".weight")}
    return sources.pop() if len(sources) == 1 else None


def said(err: BaseException) -> str:
    """An exception as a refusal quotes it: its type and its message's first line."""
    first = next((line.strip() for line in str(err).splitlines() if line.strip()), "")
    return f"{type(err).__name__}: {first}" if first else type(err).__name__
