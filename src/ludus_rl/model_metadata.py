"""What validation reads and checks of a model: what the model library cannot read, and what the stage itself needs.

Every command that takes a model (``train``
and ``probe`` through ``train.read_policy``, ``train --resume`` through ``train.validate_resume``,
``eval`` through ``eval.run.plan_from_folder``) checks the model's metadata files against the hashes
the local cache records, reads its configuration as JSON, its generation configuration and its
tokenizer while it is validated, and the header of its weights file, so a model directory whose
configuration is malformed is refused before anything is created.

**Validation never builds a model**. It does not construct the architecture, not even
on PyTorch's meta device, and runs no forward pass: a build can be stricter than the model library
is (one refused a valid mixture-of-experts model), it can
itself exhaust memory, and it would make validation model the architecture. What validation needs
of the model itself is one number, its input embedding's rows, for the end-of-turn check below. It
is read from the weights file's header (``embedding_rows``: the tensors' names and shapes; no
tensor is read), and when the header shows no input embedding under the name the model library
gives it, or there is no header to read, from ``vocab_size`` in ``config.json``, read as JSON.
A ``pytorch_model.bin`` (AI2's SFT and DPO stages of OLMo 2 1B ship only that) is a
pickle with no header: validation does not open it, takes the rows from ``config.json``, and does
not refuse it, since the model library loads it. When neither tells (no weights in the
local cache yet, and no usable ``vocab_size``), the end-of-turn check makes no comparison rather
than refuse what the library may load.

**What validation checks**. Of a model, validation checks these and no more: each metadata
file (``policy.MODEL_METADATA_FILES``) matches its recorded hash where the snapshot records one
(``check_files``: huggingface_hub keeps each file of a cached snapshot as a link to a blob named by
its git object id, or by its SHA-256 for a file kept with Git LFS, so a file damaged after it was
downloaded is told from its own bytes; a file that is not such a link, as in a model directory a
stage wrote, records no hash and is left to the loads that follow); ``config.json`` is a JSON object,
read as JSON by this module (``read_config``: ``json.loads``, never through the model library's
configuration class, which can expand a hostile file
without bound); the tokenizer loads; the weights file's header can be read.

**The trust boundary**: a model's files are trusted as far as their recorded
hashes, and a model repository written to exhaust memory is not defended against. Validation reads
the files as they are: a header that the safetensors library cannot read is refused here (a
truncated file among them, which the run could not load either), and a configuration that is a
JSON object but not one the model library can use (an empty one, a model type it does not know),
or whose values only the build or a forward pass shows to be nonsense (a rope type the library has
no rotary embedding for, a negative vocabulary, a dropout of -1), passes validation, and the run
refuses it where the library does (the weights' load) or crashes with its traceback.
transformers' tokenizer loader reads ``config.json`` too, so what it cannot use there
it refuses in the tokenizer's words (``read_tokenizer``).

**Not stricter than the model library**. Checking exists to refuse what cannot be read
or prompted, not to add rules of our own, or "takes any chat model" would quietly stop being true.
What transformers accepts, even with a warning (a padding token id of -1, as some published models
store; rope parameters with a key it does not know; a token id outside the vocabulary), is
accepted. What is refused, each a ``MetadataRefused`` naming the file:

* a metadata file whose bytes are not those the local cache names it by (``check_files``);
* a ``config.json`` that is not a JSON object (``read_config``, read as JSON by this module);
* a tokenizer or a ``generation_config.json`` transformers cannot read (``read_tokenizer``,
  ``read_generation_config``; the generation config is read as transformers reads it, its own
  validation warning rather than refusing);
* a weights header the safetensors library cannot read, or an index of shards that is not one
  (``embedding_rows``);
* and what the stage itself needs: a tokenizer with a chat template where the run prompts through
  the model's own (``has_chat_template``; the callers word the refusal), and at least one of the
  run's end-of-turn token ids inside the model's vocabulary (``check_end_of_turn``), the
  vocabulary being the input embedding's rows.

The callers check the files first (``check_files``), then read the configuration
(``read_config``), then the tokenizer (``read_tokenizer``: transformers' tokenizer loader reads
``config.json`` too, and would otherwise speak first) and the generation config
(``read_generation_config``), then the embedding's rows (``read_metadata``), then the stage's needs.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ludus_core import policy as core_policy
from ludus_core.phases import Refusal
from ludus_rl import policy


class MetadataRefused(Refusal, ValueError):
    """A model's configuration, generation configuration or tokenizer a run cannot use: one line, exit code 2."""


@dataclass(frozen=True)
class ModelMetadata:
    """What validation read of a model: its configuration (``config.json`` as JSON), and its vocabulary (the input
    embedding's rows) and where from.

    ``vocabulary`` is None when neither the weights' header nor ``config.json`` tells it;
    ``vocabulary_from`` says which did (``VOCABULARY_FROM_HEADER``, ``VOCABULARY_FROM_CONFIG``).
    """

    config: dict
    vocabulary: int | None
    vocabulary_from: str | None = None


# Where a model's vocabulary was read from (``ModelMetadata.vocabulary_from``).
VOCABULARY_FROM_HEADER = "the weights' header"
VOCABULARY_FROM_CONFIG = "config.json's vocab_size"


def read_metadata(folder: Path, config: dict, location: str) -> ModelMetadata:
    """``config`` (``config.json`` read by ``read_config``) with the vocabulary of the model in ``folder``; no model is built.

    The vocabulary is the input embedding's rows: from the weights' header, else ``config.json``'s
    ``vocab_size`` read as JSON, else unknown (``embedding_rows``).
    """
    rows, found_in = embedding_rows(folder, location)
    return ModelMetadata(config, rows, found_in)


def embedding_rows(folder: Path, location: str) -> tuple[int | None, str | None]:
    """The input embedding's rows of the model in ``folder``, and where they were read: the header, else ``config.json``.

    The weights' header first (``weights_header_files``, ``header_shapes``, ``header_embedding_rows``),
    which refuses a header that cannot be read; then ``vocab_size`` in ``config.json``, read as JSON
    (``config_vocab_size``), when the header names no input embedding the check knows, the weights
    are a ``pytorch_model.bin`` (no header), or the weights are not in the folder yet (a Hub
    snapshot validation found without them: the run downloads them). ``(None, None)`` when neither
    tells.
    """
    mapping = config_mapping(folder)
    files = weights_header_files(folder, location)
    if files:
        shapes: dict[str, tuple] = {}
        for path in files:
            shapes.update(header_shapes(path, location))
        rows = header_embedding_rows(mapping, shapes)
        if rows is not None:
            return rows, VOCABULARY_FROM_HEADER
    rows = config_vocab_size(mapping)
    return (rows, VOCABULARY_FROM_CONFIG) if rows is not None else (None, None)


def weights_header_files(folder: Path, location: str) -> list[Path]:
    """The safetensors files whose headers tell the model's tensors, in the model library's order; empty when there are none to read.

    In transformers 5.23's order of weights files: ``model.safetensors``, else its index of shards
    (every shard it names; refused when the index is not one). A ``pytorch_model.bin`` or its index
    has no header (the file is a pickle), and a folder without weights (a Hub snapshot whose
    weights the run downloads) has nothing to read: both give an empty list, and the rows come
    from ``config.json``. A shard the index names that is not in the folder gives an empty list
    too: the run's load refuses it.
    """
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

    single = folder / SAFE_WEIGHTS_NAME
    if single.is_file():
        return [single]
    index = folder / SAFE_WEIGHTS_INDEX_NAME
    if not index.is_file():
        return []
    try:
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
        paths = [folder / shard for shard in shards]
    except Exception as err:  # noqa: BLE001 - an index that is not the loader's format is a refusal naming it
        raise MetadataRefused(f"{location}: {SAFE_WEIGHTS_INDEX_NAME} is not an index of weights shards "
                              f"({_first_line(err)})") from None
    return paths if all(path.is_file() for path in paths) else []


def header_shapes(path: Path, location: str) -> dict[str, tuple]:
    """Each tensor's name and shape from a safetensors file's header (``safe_open``: no tensor is read); refused when unreadable.

    The safetensors library reads the JSON header and checks that it covers the file; a file it
    cannot read so (truncated, or not safetensors at all) is a ``MetadataRefused`` in the library's
    first line. The run could not load it either; validation says so first.
    """
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt") as opened:
            return {name: tuple(opened.get_slice(name).get_shape()) for name in opened.keys()}
    except Exception as err:  # noqa: BLE001 - a header the library cannot read is a refusal naming the file
        raise MetadataRefused(f"{location}: the header of the weights file {path.name} cannot be read "
                              f"({_first_line(err)})") from None


def header_embedding_rows(config: dict, shapes: dict[str, tuple]) -> int | None:
    """The rows of the input embedding in a weights header, under the name the model library gives it; None when it is not there.

    Which tensor is the input embedding is the model library's to say, not a list of ours: each
    causal-LM class transformers maps ``config.json``'s ``model_type`` to declares, in
    ``_tied_weights_keys``, the input embedding its output head may tie to (Qwen3's, OLMo 2's and
    the mixture-of-experts classes' ``model.embed_tokens.weight``, GPT-2's ``transformer.wte.weight``),
    whether or not this model ties them. The class is looked up by name and never built. A header
    keeping the tensor without the class's ``base_model_prefix`` (a checkpoint saved from the base
    model, which the loader maps) is read under that name too.
    """
    model_type = config.get("model_type")
    name = embedding_tensor_name(model_type)
    if name is None:
        return None
    prefix = (getattr(causal_lm_class(model_type), "base_model_prefix", "") or "") + "."
    for candidate in (name, name.removeprefix(prefix)):
        shape = shapes.get(candidate)
        if shape is not None and len(shape) == 2:
            return int(shape[0])
    return None


def causal_lm_class(model_type):
    """The causal-LM class transformers maps a ``model_type`` to, looked up by name (not built); None for one it does not know."""
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if not isinstance(model_type, str):
        return None
    name = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(model_type)
    return getattr(transformers, name, None) if name else None


def embedding_tensor_name(model_type) -> str | None:
    """The state-dict name of the input embedding the class of ``model_type`` declares its output head tied to; None for none.

    In transformers 5.23 ``_tied_weights_keys`` maps each tied tensor to its source
    (``{"lm_head.weight": "model.embed_tokens.weight"}``); a weight tied to a weight is the output
    head's to the input embedding.
    """
    tied = getattr(causal_lm_class(model_type), "_tied_weights_keys", None)
    if not isinstance(tied, dict):
        return None
    sources = {source for target, source in tied.items()
               if isinstance(target, str) and isinstance(source, str) and target.endswith(".weight")
               and source.endswith(".weight")}
    return sources.pop() if len(sources) == 1 else None


def config_mapping(folder: Path) -> dict:
    """``config.json`` of ``folder`` read as JSON (never through the model library's configuration class); {} when it is not a JSON object.

    Only the fallback reads it: whether the file is a JSON object is ``read_config``'s
    refusal, made before this runs.
    """
    try:
        found = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def config_vocab_size(config: dict) -> int | None:
    """``vocab_size`` of a ``config.json`` read as JSON, when it is a positive whole number (not a boolean); else None.

    A value that is not one is no number to compare with, so the check makes no comparison rather
    than refuse what the model library may load.
    """
    value = config.get("vocab_size")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def check_files(folder: Path, location: str) -> None:
    """Refuse a metadata file of ``folder`` whose bytes are not those the local cache names it by (``content_id``).

    Each metadata file (``policy.MODEL_METADATA_FILES``) matches its recorded hash where
    the snapshot records one. A cached snapshot keeps each file as a link to a blob named by its
    hash; only such a link records one. A file that is not a link (a model directory a stage
    wrote, a cache made without symbolic links) or whose blob's name is no hash this knows is left
    to the loads that follow, and so is a link whose blob is gone (the loads say so).
    """
    for name in policy.MODEL_METADATA_FILES:
        path = folder / name
        if not path.is_symlink() or not path.exists():
            continue
        named = Path(os.readlink(path)).name.lower()
        found = content_id(path, len(named))
        if found is not None and found != named:
            raise MetadataRefused(f"{location}: its {name} in the local Hugging Face cache is damaged (its bytes hash to "
                                  f"{found[:core_policy.HASH_DISPLAY_LENGTH]}, the cache names it "
                                  f"{named[:core_policy.HASH_DISPLAY_LENGTH]}); delete it from the cache so the run "
                                  f"downloads it again")


def content_id(path: Path, length: int) -> str | None:
    """The id a blob named by ``length`` hex characters has, computed from ``path``'s bytes; None for another naming.

    40 characters: the git object id of a blob, SHA-1 over ``blob <size>\0`` and the bytes (a file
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


def read_config(folder: Path, location: str) -> dict:
    """``folder``'s ``config.json`` read as JSON by this module; refused when it is there and not a JSON object, or
    when it names a model type the model library cannot load.

    Never through the model library's configuration class. A folder without a
    ``config.json`` gives an empty mapping: whether the model's loads need one is theirs to say,
    not this check's (a model directory's own files are checked present by the
    callers, ``train.missing_model_files``). The model type is the library's check
    (``ludus_core.hub.check_model_type``): a type transformers does not know, one with
    no causal language model, or a value that is not a type's name is one ``SourceUnavailable`` line naming
    ``location``, where the run would have crashed at the weights' load; a ``config.json`` naming no type passes.
    """
    from transformers.utils import CONFIG_NAME

    path = folder / CONFIG_NAME
    if not path.exists():
        return {}
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:  # unreadable, not UTF-8 text, or not JSON
        raise MetadataRefused(f"{location}: {CONFIG_NAME} is not a JSON object ({_first_line(err)})") from None
    if not isinstance(found, dict):
        raise MetadataRefused(f"{location}: {CONFIG_NAME} is not a JSON object (it holds a JSON {json_type(found)})")
    from ludus_core import hub

    hub.check_model_type(found, location)
    return found


def rope_types(config: Mapping) -> list[str]:
    """The rotary-embedding types the installed transformers builds from ``config.json``, by its own rule; no model built.

    transformers 5.23.0 standardizes the rope parameters in the model type's configuration class, when it is made
    (``modeling_rope_utils``: ``convert_rope_params_to_dict`` takes ``rope_scaling`` when given, else ``rope_parameters``;
    ``standardize_rope_params`` reads each set's ``rope_type``, else its older ``type``, else the class's default), and
    it takes the parameters as one set per layer type only under the layer types the configuration declares
    (``nested_rope_parameter_keys``: the class's ``_rope_type_labels``, else its ``layer_types``, which the class may
    compute itself when ``config.json`` names none). So this makes that class from ``config.json`` (``from_dict``: the
    configuration only, no model, no weights) and reads the types back as it standardized them: a flat set that also
    holds a mapping-valued key is one set, as transformers builds it (a reader taking every mapping for a per-layer
    set would miss that case). A ``config.json`` the configuration class cannot
    make names none here: the run's load decides it, and on several cards the run's own refusal of a part
    whose buffers change stands. Only ``train.check_buffers_on_cards`` reads it, on several cards.
    """
    from transformers import CONFIG_MAPPING

    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in CONFIG_MAPPING:
        return []
    try:
        made = CONFIG_MAPPING[model_type].from_dict(dict(config))
    except Exception:  # noqa: BLE001 - not this check's to refuse: the run's load decides
        return []
    rope = getattr(made, "rope_parameters", None)
    if not isinstance(rope, Mapping):
        return []
    nested = made.nested_rope_parameter_keys(rope) if hasattr(made, "nested_rope_parameter_keys") else []
    sets = [rope[key] for key in nested if isinstance(rope.get(key), Mapping)] or [rope]
    kinds = (params.get("rope_type", params.get("type", getattr(made, "default_rope_type", "default"))) for params in sets)
    return [kind for kind in kinds if isinstance(kind, str)]


def json_type(value) -> str:
    """The JSON name of a parsed JSON value's type: array, string, number, boolean or null."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "array" if isinstance(value, list) else "string"


def read_tokenizer(folder: Path, location: str):
    """``folder``'s tokenizer (local files only); one transformers cannot read is the refusal, naming it.

    Then checked against the folder's own ``tokenizer.json``
    (``chat.check_tokenizer_file``): a tokenizer transformers built as another class, which encodes
    otherwise than its file, is the library's one-line refusal (``chat.TokenizerFileMismatch``).
    """
    from transformers import AutoTokenizer

    from ludus_core import chat

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True,
                                                  trust_remote_code=False)  # a tokenizer never runs model code
    except Exception as err:  # noqa: BLE001 - a tokenizer that cannot be read is a refusal naming it
        raise MetadataRefused(f"{location}: the tokenizer cannot be read ({_first_line(err)})") from None
    chat.check_tokenizer_file(tokenizer, chat.tokenizer_file(str(folder), None))
    return tokenizer


def read_generation_config(folder: Path, location: str):
    """``folder``'s ``generation_config.json`` as transformers reads it (local files only); one it cannot read is the refusal.

    transformers validates it as it reads it and only warns about what it finds (a pad token id of
    -1, flags that do not fit together); those are accepted, as it accepts them.
    """
    from transformers import GenerationConfig

    try:
        return GenerationConfig.from_pretrained(str(folder), local_files_only=True)
    except Exception as err:  # noqa: BLE001 - a file transformers cannot read is a refusal naming it
        raise MetadataRefused(f"{location}: generation_config.json cannot be read ({_first_line(err)})") from None


def has_chat_template(tokenizer) -> bool:
    """Whether ``tokenizer`` carries one chat template (text, not empty): what a run prompting through it needs."""
    template = getattr(tokenizer, "chat_template", None)
    return isinstance(template, str) and bool(template.strip())


def check_end_of_turn(end_ids: Callable[[], Sequence[int]], vocabulary: int | None, location: str) -> list[int]:
    """The run's end-of-turn token ids (``end_ids()``, the stage's own resolution); refused unless one lies in the vocabulary.

    The stage needs it: a completion ends at one of these ids, so when none of them is
    a row of the model's embedding, no completion can end. The ids themselves are the stage's: a
    model that declares none is refused in the resolver's words. Ids outside the vocabulary beside
    one inside are accepted, as transformers accepts them. A vocabulary of None (neither the
    weights' header nor ``config.json`` tells it: ``embedding_rows``) makes no comparison.
    """
    try:
        ids = list(end_ids())
    except ValueError as err:  # the resolver refuses a model that declares no end token
        raise MetadataRefused(f"{location}: {err}") from None
    if vocabulary is None:
        return ids
    if not any(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < vocabulary for i in ids):
        raise MetadataRefused(f"{location}: none of the end-of-turn token ids {ids} is in the model's vocabulary "
                              f"(0 to {vocabulary - 1}), so no completion could end")
    return ids


def _first_line(err: BaseException) -> str:
    """``<type>: <first line of the message>``, or the type alone, as the refusal contract words what it did not raise."""
    first = next((line.strip() for line in str(err).splitlines() if line.strip()), "")
    return f"{type(err).__name__}: {first}" if first else type(err).__name__
