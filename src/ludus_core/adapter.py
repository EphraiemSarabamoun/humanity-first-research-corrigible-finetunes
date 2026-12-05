"""Base-bound LoRA artifacts: the adapter a LoRA run writes, and the strict reading of one before anything uses it.

A LoRA run's ``final/`` (``write_adapter_final``) is a standard PEFT adapter that outside tools load as
usual (``adapter_model.safetensors`` and ``adapter_config.json``, with ``base_model_name_or_path`` and
``revision`` naming the base truthfully), plus what this project needs to use it safely: the tokenizer
and generation config the run trained and prompts with, the base's ``config.json`` (metadata only: no
weights of the base are ever written here), the origin record for a project chat format, and the
base-binding manifest ``ludus_adapter.json`` (``policy.ADAPTER_MANIFEST_FILE``, versioned).

The manifest binds the adapter to one base: the base's source (a pinned Hub repository and its 40-hex
revision, or the canonical absolute path of a local full-model directory, which may not pass through a
link) and the digests of the base files the model library loads (``config.json`` and every weights file
in the loader's precedence, every shard of an index), the adapter's LoRA hyperparameters and resolved
targets, every file of the directory with its digest, the chat format, tokenizer fingerprint and template
hash it was trained with, and the pipeline, run and code that wrote it. It is data, never authorization:
``read_adapter`` validates it strictly (types, the known version, the exact file set of regular files,
every digest, no full-model weights whatever the manifest says, agreement with the standard adapter
config, a safetensors header whose spans tile its data exactly), and ``check_tokenizer_claims`` compares
its semantic claims with the tokenizer actually saved there. A consumer then checks it against what it
was asked to do (``check_hyperparameters``, ``check_base_binding``, ``check_shapes``) and freezes its
bytes (``AdapterRecord.fingerprint``), comparing them again around every load (``refuse_unless_fingerprint``).

``check_shapes`` proves, from the base's safetensors headers alone (``base_shapes``, the literal on-disk names), that
each resolved target is one 2-D weight of the base and that the adapter's A and B matrices fit it exactly. A target is
named as the loaded model names its module, which is the name on disk for most bases. A checkpoint that wraps its text
decoder (Qwen/Qwen3.8-27B: ``model.language_model.*`` beside its vision tower and ``mtp.*`` head) is loaded as a causal
LM whose modules are ``model.layers.N.*``, so its weights are found under the on-disk prefix
``policy.BASE_WRAPPED_DECODER_PREFIXES`` declares (``base_weight_name``: the exact name wins, two candidates are
ambiguous and refused). Every target of one adapter is found by one route, which ``check_shapes`` returns; the merge
refuses any route but the exact one.

Writing is all or nothing (``write_adapter_final``): the whole ``final/`` is built in a staging directory
this call creates uniquely beside it, checked, its manifest written last, and renamed into place; an
existing ``final/`` (even an empty one) is refused and left exactly as it was, and on any failure only the
call's own staging directory is removed. Nothing here is a lock: an edit made and undone between two
readings is not seen.

Reading needs no tensor library for the weights: the safetensors header is parsed directly (``safetensors_header``),
though the files' digests come from ``stage.file_digest`` (``_digest``), and importing ``stage`` imports torch and
transformers. The tensors are read by ``read_adapter_tensors``, which hashes the very bytes it loads, so the check and the
use cannot see different files.

A QLoRA adapter is the same artifact: the same PEFT files, the same binding to
the ORIGINAL full-precision base's digests, the same publication. Its manifest's ``lora`` adds exactly one key,
``quantization``, the contract it was trained over (``config.QLoraConfig.record``), which ``read_adapter`` reads back
strictly (``QLoraConfig.from_record``: only this contract, never a wider one), and its provenance records the
backend's release and what was proved of the packed base. An ordinary adapter's manifest has its four keys and no
``quantization``. The quantization is the base's, not a PEFT variant: ``adapter_config.json`` stays
ordinary LoRA, checked by the same strict validator. A consumer continues or evaluates a QLoRA adapter only over the
same quantization (``check_hyperparameters``), and never merges it into the full-precision base.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ludus_core import chat, config, hub, policy, publish
from ludus_core.config import LoraConfig, ModelConfig
from ludus_core.phases import Refusal


class AdapterRefused(Refusal, ValueError):
    """An adapter directory cannot be used: not this project's base-bound adapter, damaged, or not for this base."""


# ---------------------------------------------------------------------------------------
# Files: what may be read, and how they are hashed
# ---------------------------------------------------------------------------------------


def classify_entry(lstat_mode: int, target_mode: int | None) -> str | None:
    """Why a directory entry may not be read as a file, from its ``lstat`` mode and (for a link) its target's mode.

    None for a regular file or a link that reaches one (a Hub snapshot's files are links into its blobs). A pure
    function of the two modes, so every kind of entry is covered without creating special files.
    """
    if stat.S_ISLNK(lstat_mode):
        if target_mode is None:
            return "a broken link"
        return None if stat.S_ISREG(target_mode) else "a link to something that is not a regular file"
    if stat.S_ISDIR(lstat_mode):
        return "a directory"
    if not stat.S_ISREG(lstat_mode):
        return "not a regular file (a pipe, socket or device)"
    return None


def entry_problem(path: Path) -> str | None:
    """Why ``path`` may not be read as a file, checked before anything opens it (so a pipe can never block a read)."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return "missing"
    except OSError as err:
        return f"unreadable ({err.strerror or err})"
    target = None
    if stat.S_ISLNK(mode):
        try:
            target = os.stat(path).st_mode
        except OSError:
            target = None
    return classify_entry(mode, target)


def _readable(path: Path, what: str) -> Path:
    """``path`` when it is a regular file (or a link to one); otherwise a one-line refusal naming it."""
    problem = entry_problem(path)
    if problem is not None:
        raise AdapterRefused(f"{what} {path} is {problem}; refusing to read it")
    return path


def _digest(path: Path) -> dict:
    """``{"size", "sha256"}`` of the bytes a (checked) path reaches: the library's one hashing helper."""
    from ludus_core import stage

    return stage.file_digest(_readable(path, "the file"), fsync=False)


def is_full_weight_file(name: str) -> bool:
    """Whether a file name marks full-model weights or their index (anything but the adapter's own weights file)."""
    if name == policy.ADAPTER_WEIGHTS_FILE:
        return False
    return name.endswith(policy.FULL_WEIGHT_SUFFIXES) or name.endswith(policy.FULL_WEIGHT_INDEX_SUFFIX)


# ---------------------------------------------------------------------------------------
# The base an adapter is bound to
# ---------------------------------------------------------------------------------------


def base_source(model: ModelConfig) -> dict:
    """The source record of a full base: ``{"kind": "hub", "repo", "revision"}`` or ``{"kind": "local", "path"}``.

    A local base is named by its canonical path: one that passes through a link (or is not its own resolved path) is
    refused rather than bound under a second name. A seeded random model is refused: LoRA adapts saved full weights
    (a test saves a tiny base and names its directory). Names and chat-format labels are not part of a source.
    """
    if model.random_init is not None:
        raise AdapterRefused(f"LoRA adapts a saved full base, and model {model.name} is a seeded random model "
                             f"(random_init): save it to a directory and name that directory as the base")
    if hub.is_local_model(model):
        resolved = str(Path(model.path).resolve())
        if resolved != model.path:
            raise AdapterRefused(f"the base directory {model.path} passes through a link (it resolves to {resolved}); "
                                 f"name it by its resolved path, which is the one an adapter is bound to")
        return {"kind": "local", "path": resolved}
    return {"kind": "hub", "repo": model.repo, "revision": model.revision}


def base_model_config(source: dict, *, name: str = "base", chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> ModelConfig:
    """The model section that names a recorded base source (to load it again: a merge, an evaluation)."""
    if source["kind"] == "local":
        return ModelConfig(name=name, path=source["path"], chat_format=chat_format)
    return ModelConfig(name=name, repo=source["repo"], revision=source["revision"], chat_format=chat_format)


def base_directory(model: ModelConfig) -> Path | None:
    """Where a base's files are on this machine: a local directory, or a Hub base's pinned cached snapshot; None if not cached."""
    if hub.is_local_model(model):
        return hub.local_model_directory(model)
    try:
        return hub.cached_snapshot(hub.weights_source(model), model.repo, model.revision,
                                   filename=policy.BASE_CONFIG_FILE)
    except hub.SourceUnavailable:
        return None


def base_weight_files(directory: Path) -> list[Path] | None:
    """The weights files the model library would load from a base directory, in its precedence; None when there are none.

    ``hub.weights_names`` gives the precedence (one safetensors file, its index, one PyTorch file, its index). An
    index's shards must be plain file names in the directory itself (no path outside it); a missing shard means the
    weights are not complete here (None). The index file itself is part of the list. Every file is a regular file or
    a link to one.
    """
    names = hub.weights_names()
    for single, index in (names[0:2], names[2:4]):
        if entry_problem(directory / single) is None:
            return [directory / single]
        if entry_problem(directory / index) is None:
            try:
                shards = sorted(set(json.loads((directory / index).read_text())["weight_map"].values()))
            except Exception as err:  # noqa: BLE001 - an index that is not the loader's format
                raise AdapterRefused(f"{directory / index} cannot be read as a weights index ({type(err).__name__})") from None
            for shard in shards:
                if not isinstance(shard, str) or Path(shard).name != shard or shard in ("", ".", ".."):
                    raise AdapterRefused(f"{directory / index} names a shard {shard!r} that is not a plain file name in "
                                         f"the base's own directory")
            if not all(entry_problem(directory / shard) is None for shard in shards):
                return None
            return [directory / index, *(directory / shard for shard in shards)]
    return None


def base_files_record(directory: Path) -> dict | None:
    """The digests of a base's ``config.json`` and complete weights, by file name; None when the weights are not all here.

    Refuses a base directory that is itself a link, or holds a linked directory: no path of a source may lead outside it.
    """
    _refuse_linked_directories(directory, "the base directory")
    weights = base_weight_files(directory)
    if weights is None or entry_problem(directory / policy.BASE_CONFIG_FILE) is not None:
        return None
    return {path.name: _digest(path) for path in sorted({directory / policy.BASE_CONFIG_FILE, *weights})}


def base_weight_bytes(directory: Path) -> int:
    """The bytes of a base's weights files as resolved (``base_weight_files``); refused when they are not all here."""
    weights = base_weight_files(directory)
    if weights is None:
        raise AdapterRefused(f"{directory}: the base's complete weights are not here")
    return sum(path.stat().st_size for path in weights)


def base_shapes(directory: Path) -> dict[str, tuple] | None:
    """Every tensor's name and shape from the base's weights headers (no tensor read); None when the weights are not here.

    safetensors headers are parsed strictly (``safetensors_header``: a dtype it does not know is refused, a
    conservative limit of the header count); a PyTorch file is read onto the meta device, memory-mapped, as the model
    library reads it (no tensor's bytes are read).
    """
    weights = base_weight_files(directory)
    if weights is None:
        return None
    shapes: dict[str, tuple] = {}
    for path in weights:
        if path.name.endswith(".json"):
            continue
        if path.name.endswith(".safetensors"):
            shapes.update({name: tuple(entry["shape"]) for name, entry in safetensors_header(path).items()})
        else:
            import zipfile

            import torch

            state = torch.load(str(path), map_location="meta", weights_only=True, mmap=zipfile.is_zipfile(path))
            shapes.update({name: tuple(t.shape) for name, t in state.items() if isinstance(t, torch.Tensor)})
    return shapes


def _refuse_linked_directories(directory: Path, what: str) -> None:
    """Refuse a directory that is a link or holds a linked or nested directory leading elsewhere."""
    if directory.is_symlink():
        raise AdapterRefused(f"{what} {directory} is a symbolic link; name the directory itself")
    for child in directory.iterdir():
        if child.is_symlink() and child.is_dir():
            raise AdapterRefused(f"{what} {directory} holds a linked directory {child.name}, which could lead outside it")


# ---------------------------------------------------------------------------------------
# safetensors headers, read without torch
# ---------------------------------------------------------------------------------------


def _is_count(value) -> bool:
    """A non-negative whole number that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def safetensors_header(path: Path) -> dict:
    """A safetensors file's tensor entries (name -> ``{"dtype", "shape", "data_offsets"}``), checked strictly from its header.

    The format is an 8-byte little-endian header length, then that many bytes of a JSON object, then the data. Refused:
    a length beyond ``policy.SAFETENSORS_MAX_HEADER_BYTES`` or the file; a header that is not an object of entries
    (an optional ``__metadata__`` object of strings aside); a dtype that is not a string (checked first: a list or an
    object is unhashable) or is outside ``policy.SAFETENSORS_DTYPE_BYTES``; a shape
    or offsets that are not non-negative whole numbers; an entry whose byte span is not its shape's elements times its
    dtype's size; and spans that do not tile the data exactly from 0 to its end (a gap, an overlap or trailing bytes).
    A file that passes holds exactly the bytes its header describes, so ``--check`` cannot bless an unreadable adapter.
    """
    _readable(path, "the safetensors file")
    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError("shorter than a header length")
            (length,) = struct.unpack("<Q", prefix)
            size = os.fstat(handle.fileno()).st_size
            if length > policy.SAFETENSORS_MAX_HEADER_BYTES or 8 + length > size:
                raise ValueError(f"a header length of {length} bytes in a file of {size}")
            header = json.loads(handle.read(length))
    except (OSError, ValueError, UnicodeDecodeError) as err:
        raise AdapterRefused(f"{path} is not a readable safetensors file ({type(err).__name__}: {err})") from None
    if not isinstance(header, dict):
        raise AdapterRefused(f"{path}: its safetensors header is not an object")
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise AdapterRefused(f"{path}: its safetensors __metadata__ is not an object of strings")
    body = size - 8 - length
    out, spans = {}, []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        ok = (isinstance(entry, dict) and set(entry) == {"dtype", "shape", "data_offsets"}
              and isinstance(entry["dtype"], str)  # before the lookup: a list or object dtype is unhashable
              and entry["dtype"] in policy.SAFETENSORS_DTYPE_BYTES
              and isinstance(entry["shape"], list) and all(_is_count(n) for n in entry["shape"])
              and isinstance(entry["data_offsets"], list) and len(entry["data_offsets"]) == 2
              and all(_is_count(n) for n in entry["data_offsets"]))
        if not ok:
            raise AdapterRefused(f"{path}: its safetensors header entry for {name!r} is malformed (a known dtype, a "
                                 f"shape and two offsets of whole numbers are required)")
        begin, end = entry["data_offsets"]
        elements = 1
        for n in entry["shape"]:
            elements *= n
        if end < begin or end - begin != elements * policy.SAFETENSORS_DTYPE_BYTES[entry["dtype"]]:
            raise AdapterRefused(f"{path}: {name!r} spans {end - begin} bytes, not the {elements} {entry['dtype']} "
                                 f"elements its shape {entry['shape']} holds")
        spans.append((begin, end, name))
        out[name] = entry
    position = 0
    for begin, end, name in sorted(spans):
        if begin != position:
            raise AdapterRefused(f"{path}: the tensors' data does not tile its buffer ({name!r} starts at {begin}, "
                                 f"the previous one ends at {position}): a gap or an overlap")
        position = end
    if position != body:
        raise AdapterRefused(f"{path}: the tensors' data ends at {position} of a {body}-byte buffer")
    return out


# ---------------------------------------------------------------------------------------
# Writing a LoRA final/
# ---------------------------------------------------------------------------------------


def bind_base(model, source: dict) -> None:
    """Name the base truthfully in the policy's PEFT configuration, so every adapter it saves says which base it needs."""
    cfg = model.peft_config[policy.LORA_ADAPTER_NAME]
    if source["kind"] == "hub":
        cfg.base_model_name_or_path, cfg.revision = source["repo"], source["revision"]
    else:
        cfg.base_model_name_or_path, cfg.revision = source["path"], None


def adapter_only_saves(model) -> None:
    """Make every save of a LoRA policy adapter-only: PEFT's ``save_pretrained`` with ``save_embedding_layers=False``.

    The Trainer saves its checkpoints through ``model.save_pretrained`` without that argument, and PEFT's default
    ("auto") may ask the Hub about the base and then write embedding layers too; a LoRA checkpoint or ``final/`` must
    never hold a base tensor. Wraps the one policy object's method; the class and every other model are untouched.
    """
    import functools

    original = model.save_pretrained

    @functools.wraps(original)
    def save_pretrained(*args, **kwargs):
        kwargs["save_embedding_layers"] = False
        return original(*args, **kwargs)

    model.save_pretrained = save_pretrained


def owned_staging(target: Path) -> Path:
    """A staging directory this call creates uniquely beside ``target`` (``tempfile.mkdtemp``): only it is ever removed."""
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=str(target.parent)))
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(staging, 0o777 & ~umask)  # what a plain mkdir would have made, so the renamed directory is ordinary
    return staging


def _final_exists(final_dir: Path) -> AdapterRefused:
    """The refusal for a ``final/`` that is already there, before the write or when it would be published."""
    return AdapterRefused(f"{final_dir} already exists; a LoRA final/ is written once, whole, and never over another "
                          f"(move an interrupted attempt aside and retry): nothing was changed")


def write_adapter_final(model, tokenizer, generation, final_dir: Path, *, lora: LoraConfig, resolved, base: ModelConfig,
                        base_files: dict, pipeline: str, run, chat_format: str | None,
                        input_adapter: Path | None = None, proof: dict | None = None) -> dict:
    """Write a LoRA run's ``final/`` all at once and return its manifest; the first worker's job.

    Before anything is created: ``final_dir`` must not lie inside the base or the input adapter (``input_adapter``),
    and must not exist (an existing one, even empty, is refused and left as it was: an interrupted earlier attempt is
    moved aside by whoever owns it, never deleted here), and this platform must have a no-replace rename
    (``publish.require_platform``). The whole directory is then built in a staging directory this call creates
    uniquely beside it (``owned_staging``), where the no-replace rename is proved first
    (``publish.check_no_replace_support``): PEFT's standard two files (its model card is not kept), the base's
    ``config.json`` with the tokenizer's end and pad ids, the generation config, the tokenizer, the origin record for
    a chat format of this library (``chat_format``; None for a native template, which has none), and last the manifest over
    every other file's digest. Its contents are checked (adapter-only, every required file) and it is published with
    ``publish.publish_new_directory``, which never replaces anything: a ``final_dir`` that appeared while the final
    was being written (an empty directory, a file, a link) is refused at that moment and stays as it was. On any
    failure only this call's staging directory is removed.

    ``proof`` is the run's proof of what trains (``lora.lora_record``). A QLoRA section requires it, typed by the shared
    schema (``qlora_provenance``) and exactly equal to a fresh proof of the live base (``bind_live_qlora_proof``), both
    before anything is created; the manifest's provenance then records the backend's release and that proof. An
    ordinary section's manifest is written exactly as before, with or without it.
    """
    from ludus_core import lora as lora_module
    from ludus_core import runs, stage

    if not runs.is_writer():
        return {}
    quantized = qlora_provenance(lora, proof)  # before anything is created: a QLoRA final records what was proved
    if lora.quantization is not None:
        # Still before anything is created: the live base is proved again and the supplied proof must BE that
        # fresh record, so neither a later mutation nor another base's statistics reaches the manifest.
        bind_live_qlora_proof(model, lora.quantization, quantized["quantization_proof"])
    final_dir = Path(final_dir)
    source = base_source(base)
    refuse_outputs_inside({"the base": base_directory(base), "the input adapter": input_adapter}, final=final_dir)
    if final_dir.exists() or final_dir.is_symlink():
        raise _final_exists(final_dir)
    if not final_dir.parent.is_dir():
        raise AdapterRefused(f"{final_dir.parent} is not an existing directory to write {final_dir.name} in")
    publish.require_platform()
    staging = owned_staging(final_dir)
    try:
        publish.check_no_replace_support(staging)  # before the long save, on the filesystem the final goes to
        bind_base(model, source)
        peft_out = staging / ".peft"
        model.save_pretrained(str(peft_out), save_embedding_layers=False, safe_serialization=True)
        for name in (policy.ADAPTER_WEIGHTS_FILE, policy.ADAPTER_CONFIG_FILE):
            os.replace(peft_out / name, staging / name)
        shutil.rmtree(peft_out)  # inside this call's own staging: PEFT's model card and nothing else
        base_config = _base_config_for_final(model, lora)
        base_config.eos_token_id = tokenizer.eos_token_id
        base_config.pad_token_id = tokenizer.pad_token_id
        base_config.save_pretrained(str(staging))
        generation.save_pretrained(str(staging))
        tokenizer.save_pretrained(str(staging))
        if chat_format is not None:
            stage.write_model_origin(staging, stage.model_origin(pipeline, run, chat_format))
        names = sorted(p.name for p in staging.iterdir())
        weights = [n for n in names if is_full_weight_file(n)]
        missing = [n for n in policy.ADAPTER_REQUIRED_FILES if n not in names]
        if weights or missing or any(entry_problem(staging / n) for n in names):
            raise AdapterRefused(f"the adapter final/ being written is not adapter-only and complete (full weights "
                                 f"{weights[:2]}, missing {missing[:2]}): refusing to publish it")
        files = {name: _digest(staging / name) for name in names}
        origin = stage.model_origin(pipeline, run, chat_format or policy.DEFAULT_CHAT_FORMAT)
        manifest = {
            "format": policy.ADAPTER_MANIFEST_FORMAT,
            "version": policy.ADAPTER_MANIFEST_VERSION,
            "base": {"source": source, "files": base_files},
            "lora": lora.hyperparameters(),
            "resolved_targets": list(resolved),
            "files": files,
            "chat_format": chat_format,
            "origin": policy.ADAPTER_ORIGIN_PROJECT if chat_format is not None else policy.ADAPTER_ORIGIN_NATIVE,
            "tokenizer_sha256": chat.tokenizer_fingerprint(tokenizer, chat_format or policy.DEFAULT_CHAT_FORMAT),
            "template_sha256": template_sha256(tokenizer.chat_template),
            "provenance": {"pipeline": pipeline, "run_id": run.run_id, "repo_commit": origin.get("repo_commit"),
                           "repo_dirty": origin.get("repo_dirty"), "peft_version": lora_module.peft_version(),
                           **quantized},
        }
        (staging / policy.ADAPTER_MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        try:
            publish.publish_new_directory(staging, final_dir)  # one no-replace rename publishes the whole directory
        except FileExistsError:
            raise _final_exists(final_dir) from None
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)  # this call's own staging only
        raise


def _base_config_for_final(model, lora: LoraConfig):
    """The base configuration a final copies (metadata only): the policy's own for ordinary LoRA, as it always was.

    For QLoRA it is a copy without what the 4-bit load added (its ``quantization_config`` and the pre-quantization
    dtype), so the final's ``config.json`` describes the ORIGINAL unquantized base it is bound to; the quantization is
    the manifest's ``lora.quantization``, never the base's.
    """
    config_now = model.get_base_model().config
    if lora.quantization is None:
        return config_now
    import copy

    copied = copy.deepcopy(config_now)
    for name in (policy.QUANTIZATION_CONFIG_KEY, "_pre_quantization_dtype"):
        if hasattr(copied, name):
            delattr(copied, name)
    return copied


def qlora_provenance(lora: LoraConfig, proof: dict | None) -> dict:
    """The provenance keys a QLoRA final adds (the backend's release, the packed base's proof); none for ordinary LoRA.

    The proof must be a QLoRA one (``training_mode`` qlora, carrying ``quantization`` of the section's own contract):
    a final is never written as QLoRA from a proof of something else.
    """
    if lora.quantization is None:
        return {}
    from ludus_core import qlora_proof

    found = proof.get("quantization") if isinstance(proof, dict) else None
    problem = qlora_proof.proof_problem(found, lora.quantization)
    if not isinstance(proof, dict) or proof.get("training_mode") != policy.TRAINING_MODE_QLORA or problem is not None:
        raise AdapterRefused("a QLoRA final/ needs a matching typed QLoRA proof before writing: "
                             + (problem or "wrong training_mode"))
    return {"bitsandbytes_version": found["backend_version"], "quantization_proof": found}


def bind_live_qlora_proof(model, q, proved: dict) -> dict:
    """Prove ``model``'s live packed base again and require ``proved`` to be exactly that fresh record; return it.

    Called by ``write_adapter_final`` after ``qlora_provenance`` has typed the run's supplied proof and before anything
    is created. Three refusals, in order, all before any output:

    * the live state no longer passes ``qlora.prove_loaded`` (``QLoraRefused``): a saved earlier proof cannot hide a
      later mutation, notably a packed NaN offset, which serializes as uint8 metadata and so evades the generic
      floating finite scan;
    * the fresh record does not pass the shared metadata schema ``qlora_proof.proof_problem`` (``AdapterRefused``):
      on a real run it names the admitted ``cuda:0``; a cpu placement's record does not;
    * the supplied proof is not the fresh record as JSON values of the same JSON types, every field included, the
      device too (``_json_same``) (``AdapterRefused``, naming the fields that differ): a stale proof, or one that
      describes another base, however self-consistent its counts.

    Nothing is overwritten: the manifest records the supplied proof, now known to be the live base's own.
    """
    from ludus_core import qlora, qlora_proof

    fresh = qlora.prove_loaded(model, q)
    problem = qlora_proof.proof_problem(fresh, q)
    if problem is not None:
        raise AdapterRefused(f"a QLoRA final/ proves its live base again before writing, and that fresh proof "
                             f"{problem}: refusing to write it")
    if not _json_same(proved, fresh):
        differing = sorted(key for key in set(fresh) | set(proved)
                           if key not in fresh or key not in proved or not _json_same(proved[key], fresh[key]))
        raise AdapterRefused(f"the supplied QLoRA proof is stale or describes a different live base: it differs from "
                             f"the fresh proof of the live base in {differing}; refusing to write it")
    return fresh


def template_sha256(template) -> str:
    """The SHA-256 of a chat template's text (an absent template hashes as the empty text)."""
    return hashlib.sha256((template if isinstance(template, str) else "").encode()).hexdigest()


# ---------------------------------------------------------------------------------------
# Reading one
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdapterRecord:
    """A base-bound adapter directory ``read_adapter`` proved: its manifest and what a consumer compares."""

    directory: Path
    manifest: dict
    lora: LoraConfig
    resolved_targets: tuple[str, ...]
    base: dict
    base_files: dict
    chat_format: str | None

    def fingerprint(self) -> dict:
        """The directory's bytes as a run freezes them: every file, the manifest included, with its digest."""
        return directory_fingerprint(self.directory)


def directory_fingerprint(directory: Path) -> dict:
    """Every entry of an adapter directory with its digest; an entry that is not a readable regular file refuses."""
    return {path.name: _digest(path) for path in sorted(Path(directory).iterdir())}


def refuse_unless_fingerprint(directory: Path, frozen: dict, when: str) -> None:
    """Refuse (``AdapterRefused``) unless an adapter directory is, file for file, the bytes frozen earlier.

    The one comparison of an input or evaluated adapter with what was validated: before a run or an evaluation is
    created, and right around the load of its tensors. ``when`` names the moment in the refusal.
    """
    now = directory_fingerprint(directory)
    if now != frozen:
        moved = sorted(name for name in set(now) | set(frozen) if now.get(name) != frozen.get(name))
        raise AdapterRefused(f"the adapter at {directory} changed {when} ({', '.join(moved[:4])}): it is used only as "
                             f"the bytes that were validated")


def refuse_bare_peft(directory: Path) -> None:
    """Refuse a PEFT adapter directory this project did not bind to a base: its base cannot be proved, so it is not guessed."""
    if (directory / policy.ADAPTER_CONFIG_FILE).exists() and not (directory / policy.ADAPTER_MANIFEST_FILE).exists():
        raise AdapterRefused(f"{directory} is a PEFT adapter without this project's base-binding record "
                             f"({policy.ADAPTER_MANIFEST_FILE}), so the base it needs cannot be proved; this mechanism "
                             f"starts from and evaluates adapters a LoRA run of this library wrote (a third-party adapter can be "
                             f"merged into its base outside this library and the merged model used as a full model)")


def resolve_adapter_directory(value: str | Path) -> Path:
    """An adapter directory as named on a command line: made absolute and normalized (``--adapter`` resolves a relative one)."""
    return Path(os.path.normpath(os.path.abspath(str(value))))


def read_adapter(value: str | Path) -> AdapterRecord:
    """Validate a base-bound adapter directory strictly and return what it proves; refuses anything else in one line.

    Reads files only (the file digests come through ``stage``, whose import loads torch): the directory is an absolute, existing directory that is its own resolved path; every
    entry is a regular file (or a link to one), checked before anything is opened; the manifest is this project's, of
    the known version, every field of the right type; the files are exactly the manifest's (plus the manifest), none
    of them full-model weights or an index of them (whatever the manifest lists), each with its recorded digest; the
    standard adapter configuration is ordinary LoRA, typed strictly, and agrees with the manifest; and the weights'
    header tiles its data exactly and holds exactly the resolved targets' A and B matrices of rank ``r``.
    """
    directory = Path(value)
    if not directory.is_absolute() or os.path.normpath(str(directory)) != str(directory):
        raise AdapterRefused(f"an adapter directory is named by an absolute, normalized path, got {str(directory)!r}")
    if not directory.is_dir():
        raise AdapterRefused(f"the adapter directory {directory} does not exist or is not a directory")
    if directory.is_symlink() or directory.resolve() != directory:
        raise AdapterRefused(f"the adapter directory {directory} is or passes through a symbolic link; name its "
                             f"resolved path ({directory.resolve()})")
    refuse_bare_peft(directory)
    entries = sorted(directory.iterdir())
    for entry in entries:
        problem = entry_problem(entry)
        if problem is not None:
            raise AdapterRefused(f"{directory} holds {entry.name}, which is {problem}; an adapter directory holds "
                                 f"regular files only")
    weights = [p.name for p in entries if is_full_weight_file(p.name)]
    if weights:
        raise AdapterRefused(f"{directory} holds full-model weights ({weights[0]}); an adapter final/ is adapter-only, "
                             f"whatever its manifest lists")
    manifest_path = directory / policy.ADAPTER_MANIFEST_FILE
    if not manifest_path.exists():
        raise AdapterRefused(f"{directory} holds no {policy.ADAPTER_MANIFEST_FILE}: it is not an adapter this library's LoRA "
                             f"run wrote (give the run's final/)")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError, UnicodeDecodeError) as err:
        raise AdapterRefused(f"{manifest_path} cannot be read as JSON ({type(err).__name__})") from None
    lora, base, base_files, resolved, chat_format = _checked_manifest(manifest, manifest_path)
    present = {p.name for p in entries} - {policy.ADAPTER_MANIFEST_FILE}
    listed = set(manifest["files"])
    if present != listed:
        extra, missing = sorted(present - listed), sorted(listed - present)
        raise AdapterRefused(f"{directory} does not hold exactly the files its manifest lists (extra: {extra[:3]}, "
                             f"missing: {missing[:3]})")
    absent = [name for name in policy.ADAPTER_REQUIRED_FILES if name not in listed]
    if absent:
        raise AdapterRefused(f"{manifest_path} lists no {absent[0]}, which a LoRA final/ holds")
    for name, want in manifest["files"].items():
        if _digest(directory / name) != want:
            raise AdapterRefused(f"{directory / name} is not the file its manifest recorded (size or SHA-256 differ): "
                                 f"the adapter changed since it was written")
    origin_file = (directory / policy.MODEL_ORIGIN_FILE).exists()
    if origin_file != (chat_format is not None):
        raise AdapterRefused(f"{directory}: its manifest says chat format {chat_format!r} but the directory "
                             f"{'holds' if origin_file else 'lacks'} an origin file ({policy.MODEL_ORIGIN_FILE})")
    _check_adapter_config(directory / policy.ADAPTER_CONFIG_FILE, lora, base, resolved)
    _check_header(directory, lora, resolved)
    return AdapterRecord(directory, manifest, lora, resolved, base, base_files, chat_format)


def _is_number(value) -> bool:
    """An int or a float that is not a bool (Python's ``True == 1`` must never pass for a rank or a scale)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _checked_manifest(manifest, where: Path):
    """The manifest's fields, each of the right type and range; anything else refuses naming the field."""
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise AdapterRefused(f"{where}: {what}")

    need(isinstance(manifest, dict), "the manifest is not a JSON object")
    keys = {"format", "version", "base", "lora", "resolved_targets", "files", "chat_format", "origin",
            "tokenizer_sha256", "template_sha256", "provenance"}
    need(set(manifest) == keys, f"its keys are {sorted(manifest)}, not this format's {sorted(keys)}")
    need(manifest["format"] == policy.ADAPTER_MANIFEST_FORMAT,
         f"format {manifest['format']!r} is not {policy.ADAPTER_MANIFEST_FORMAT!r}")
    version = manifest["version"]
    need(isinstance(version, int) and not isinstance(version, bool) and version == policy.ADAPTER_MANIFEST_VERSION,
         f"version {version!r} is not the known version {policy.ADAPTER_MANIFEST_VERSION}")
    base = manifest["base"]
    need(isinstance(base, dict) and set(base) == {"source", "files"}, "base must hold exactly source and files")
    source = base["source"]
    need(isinstance(source, dict), "base.source is not an object")
    if source.get("kind") == "hub":
        need(set(source) == {"kind", "repo", "revision"} and isinstance(source["repo"], str) and bool(source["repo"])
             and isinstance(source["revision"], str)
             and re.fullmatch(rf"[0-9a-f]{{{policy.REVISION_HEX_LENGTH}}}", source["revision"]) is not None,
             "a Hub base.source holds kind, repo and a full 40-hex revision")
    elif source.get("kind") == "local":
        path = source.get("path")
        need(set(source) == {"kind", "path"} and isinstance(path, str) and os.path.isabs(path)
             and os.path.normpath(path) == path, "a local base.source holds kind and an absolute, normalized path")
    else:
        need(False, f"base.source.kind {source.get('kind')!r} is neither hub nor local")
    _need_digests(base["files"], where, "base.files")
    need(policy.BASE_CONFIG_FILE in base["files"] and len(base["files"]) >= 2,
         "base.files must cover config.json and weights")
    raw = manifest["lora"]
    need(isinstance(raw, dict) and set(raw) in ({"r", "alpha", "dropout", "target_modules"},
                                                {"r", "alpha", "dropout", "target_modules", "quantization"}),
         "lora must hold exactly r, alpha, dropout and target_modules, and quantization for a QLoRA adapter")
    need(isinstance(raw["r"], int) and not isinstance(raw["r"], bool) and _is_number(raw["alpha"])
         and _is_number(raw["dropout"]), "lora.r must be a whole number and alpha and dropout numbers (never bools)")
    targets = raw["target_modules"]
    need(isinstance(targets, str) or (isinstance(targets, list) and all(isinstance(t, str) for t in targets)),
         "lora.target_modules must be a string or a list of strings")
    try:
        quantization = config.QLoraConfig.from_record(raw["quantization"]) if "quantization" in raw else None
    except config.ConfigError as err:
        raise AdapterRefused(f"{where}: its lora.quantization is not this mechanism's QLoRA contract ({err})") from None
    try:
        lora = LoraConfig(r=raw["r"], alpha=raw["alpha"], dropout=raw["dropout"],
                          target_modules=tuple(targets) if isinstance(targets, list) else targets,
                          quantization=quantization)
    except config.ConfigError as err:
        raise AdapterRefused(f"{where}: its lora section is not a valid LoRA ({err})") from None
    resolved = manifest["resolved_targets"]
    need(isinstance(resolved, list) and bool(resolved)
         and all(isinstance(t, str) and re.fullmatch(policy.LORA_TARGET_PATTERN, t) for t in resolved)
         and len(set(resolved)) == len(resolved), "resolved_targets must be a nonempty list of unique module names")
    _need_digests(manifest["files"], where, "files")
    fmt = manifest["chat_format"]
    need(fmt is None or (isinstance(fmt, str) and fmt in policy.CHAT_FORMATS),
         f"chat_format {fmt!r} is not one of {list(policy.CHAT_FORMATS)} or null")
    need(manifest["origin"] == (policy.ADAPTER_ORIGIN_PROJECT if fmt is not None else policy.ADAPTER_ORIGIN_NATIVE),
         f"origin {manifest['origin']!r} disagrees with chat_format {fmt!r}")
    for key in ("tokenizer_sha256", "template_sha256"):
        need(isinstance(manifest[key], str) and re.fullmatch(r"[0-9a-f]{64}", manifest[key]) is not None,
             f"{key} is not a SHA-256")
    need(isinstance(manifest["provenance"], dict), "provenance is not an object")
    # A QLoRA final records its packed base's proof in provenance (qlora_provenance); one without its lora.quantization
    # beside that proof (or with it but no proof) contradicts itself and is refused, never read as ordinary LoRA.
    proved = manifest["provenance"].get("quantization_proof")
    if quantization is None:
        need(proved is None and "bitsandbytes_version" not in manifest["provenance"],
             "its provenance records a QLoRA proof, but its lora has no quantization: refusing to read it as ordinary LoRA")
    else:
        from ludus_core import qlora_proof

        provenance = manifest["provenance"]
        need("bitsandbytes_version" in provenance, "its QLoRA provenance has no bitsandbytes_version")
        problem = qlora_proof.proof_problem(proved, quantization)
        need(problem is None, f"its QLoRA quantization proof {problem}")
        need(_json_same(provenance["bitsandbytes_version"], proved["backend_version"]),
             "its QLoRA provenance bitsandbytes_version disagrees with its proof")

    return lora, source, base["files"], tuple(resolved), fmt


def _need_digests(files, where: Path, what: str) -> None:
    """A mapping of plain file names to ``{"size": int, "sha256": 64-hex}``; anything else refuses."""
    if not isinstance(files, dict) or not files:
        raise AdapterRefused(f"{where}: {what} must be a nonempty object of file digests")
    for name, digest in files.items():
        if (not isinstance(name, str) or Path(name).name != name or name in ("", ".", "..")
                or not isinstance(digest, dict) or set(digest) != {"size", "sha256"}
                or not _is_count(digest["size"])
                or not isinstance(digest["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", digest["sha256"]) is None):
            raise AdapterRefused(f"{where}: {what} entry {name!r} is not a plain file name with its size and SHA-256")


def _json_same(value, default) -> bool:
    """Equal as JSON values of the same JSON type, all the way down (false is not 0, 16 is not 16.0, {} is not null)."""
    if type(value) is not type(default):
        return False
    if isinstance(default, dict):
        return value.keys() == default.keys() and all(_json_same(value[k], default[k]) for k in default)
    if isinstance(default, list):
        return len(value) == len(default) and all(_json_same(a, b) for a, b in zip(value, default))
    return value == default


def check_ordinary_config(cfg, where) -> dict:
    """An ``adapter_config.json``'s mapping is the ordinary LoRA this mechanism makes, field by field; else a refusal.

    The one validator behind every final read (``read_adapter``) and every checkpoint resume
    (``check_checkpoint_config``), before any tensor loads. The policy has one home, ``policy.LORA_CONFIG_*``: the
    pinned PEFT release's own field set. A field outside it is refused (this release is pinned, so an unknown field is
    not a harmless extra); the per-adapter values and the fixed ones (``peft_type`` LORA, ``task_type`` CAUSAL_LM,
    ``bias`` none) are required; every other option is absent or exactly its ordinary default with its JSON type, so
    a variant (Activated LoRA's invocation tokens, DoRA, a pattern, extra trainable modules, ...) is refused, never
    read as ordinary LoRA; ``inference_mode`` may be either real boolean; a ``peft_version`` must be the pinned one.
    Returns the per-adapter values (``policy.LORA_CONFIG_PER_ADAPTER_FIELDS``), which the callers compare with the
    manifest or the run's policy. Nothing here is handed to PEFT.
    """
    if not isinstance(cfg, dict):
        raise AdapterRefused(f"{where} is not a JSON object")
    per_adapter, fixed = policy.LORA_CONFIG_PER_ADAPTER_FIELDS, policy.LORA_CONFIG_REQUIRED_VALUES
    known = {*per_adapter, *fixed, *policy.LORA_CONFIG_ORDINARY_DEFAULTS, *policy.LORA_CONFIG_FREE_BOOLEANS,
             policy.LORA_CONFIG_VERSION_FIELD}
    unknown = sorted(k for k in cfg if k not in known)
    if unknown:
        raise AdapterRefused(f"{where}: {unknown[0]!r}{f' (and {len(unknown) - 1} more)' if len(unknown) > 1 else ''} "
                             f"is not a field of the pinned peft {policy.PEFT_VERSION} LoRA configuration; refusing a "
                             f"configuration this mechanism cannot read as ordinary LoRA")
    missing = [k for k in (*per_adapter, *fixed) if k not in cfg]
    if missing:
        raise AdapterRefused(f"{where}: it has no {', '.join(missing)}, which an ordinary LoRA configuration must state")
    problems = []
    if not (isinstance(cfg["r"], int) and not isinstance(cfg["r"], bool)):
        problems.append("r")
    for key in ("lora_alpha", "lora_dropout"):
        if not _is_number(cfg[key]):
            problems.append(key)
    targets = cfg["target_modules"]
    if not (isinstance(targets, list) and targets and all(isinstance(t, str) for t in targets)
            and len(set(targets)) == len(targets)):
        problems.append("target_modules")
    if not (isinstance(cfg["base_model_name_or_path"], str) and cfg["base_model_name_or_path"]):
        problems.append("base_model_name_or_path")
    if not (cfg["revision"] is None or isinstance(cfg["revision"], str)):
        problems.append("revision")
    if problems:
        raise AdapterRefused(f"{where}: {', '.join(problems)} {'is' if len(problems) == 1 else 'are'} not of the type "
                             f"ordinary LoRA's configuration has (a rank is a whole number, a scale or dropout a number, "
                             f"never a bool; targets a list of distinct names; the base a name)")
    for key, value in fixed.items():
        if not _json_same(cfg[key], value):
            raise AdapterRefused(f"{where}: {key} is {cfg[key]!r}, where ordinary LoRA needs {value!r}")
    for key, default in policy.LORA_CONFIG_ORDINARY_DEFAULTS.items():
        if key in cfg and not _json_same(cfg[key], default):
            raise AdapterRefused(f"{where}: {key} is {cfg[key]!r}, not its ordinary default {default!r}: that selects a "
                                 f"LoRA variant this mechanism does not run, so the adapter is refused, not converted")
    for key in policy.LORA_CONFIG_FREE_BOOLEANS:
        if key in cfg and not isinstance(cfg[key], bool):
            raise AdapterRefused(f"{where}: {key} is {cfg[key]!r}, not a boolean")
    version = policy.LORA_CONFIG_VERSION_FIELD
    if version in cfg and not _json_same(cfg[version], policy.PEFT_VERSION):
        raise AdapterRefused(f"{where}: it was saved by peft {cfg[version]!r}, not the pinned {policy.PEFT_VERSION}")
    return {key: cfg[key] for key in per_adapter}


def read_adapter_config(path: Path) -> dict:
    """A standard ``adapter_config.json`` as a mapping, checked to be ordinary LoRA (``check_ordinary_config``)."""
    _readable(path, "the adapter configuration")
    try:
        cfg = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeDecodeError) as err:
        raise AdapterRefused(f"{path} cannot be read as JSON ({type(err).__name__})") from None
    check_ordinary_config(cfg, path)
    return cfg


def _check_adapter_config(path: Path, lora: LoraConfig, source: dict, resolved) -> None:
    """The standard ``adapter_config.json`` is ordinary LoRA, agrees with the manifest, and names the bound base."""
    cfg = read_adapter_config(path)
    for key, value in {"r": lora.r, "lora_alpha": lora.alpha, "lora_dropout": lora.dropout}.items():
        if cfg[key] != value:
            raise AdapterRefused(f"{path}: {key} is {cfg[key]!r}, where this adapter's manifest needs {value!r}")
    want = sorted(resolved) if lora.target_modules == policy.LORA_ALL_LINEAR else sorted(lora.target_modules)
    if sorted(cfg["target_modules"]) != want:
        raise AdapterRefused(f"{path}: its target_modules do not agree with its manifest's targets")
    name = source["path"] if source["kind"] == "local" else source["repo"]
    revision = None if source["kind"] == "local" else source["revision"]
    if cfg["base_model_name_or_path"] != name or cfg["revision"] != revision:
        raise AdapterRefused(f"{path}: it names the base {cfg['base_model_name_or_path']!r} at {cfg['revision']!r}, "
                             f"not the manifest's {name!r} at {revision!r}")


def check_checkpoint_config(checkpoint: Path, model) -> None:
    """A LoRA checkpoint's standard ``adapter_config.json`` is the prepared policy's own, before its tensors go in.

    A checkpoint is the same run's state. Its configuration must first be ordinary LoRA for a causal LM
    (``check_ordinary_config``, the same validator as a final's: no variant option, no unknown field), and then the
    policy's own: rank, scale, dropout, the same target modules, the same bound base and revision. The generic stamp
    proved its bytes; this proves what they say. Its tensors are then put in strictly (``lora.load_adapter_state``).
    """
    cfg = read_adapter_config(Path(checkpoint) / policy.ADAPTER_CONFIG_FILE)
    own = model.peft_config[policy.LORA_ADAPTER_NAME]
    own_targets = own.target_modules if isinstance(own.target_modules, (list, set, tuple)) else [own.target_modules]
    expected = {"r": own.r, "lora_alpha": own.lora_alpha, "lora_dropout": own.lora_dropout,
                "base_model_name_or_path": own.base_model_name_or_path, "revision": own.revision}
    for key, value in expected.items():
        if cfg[key] != value:
            raise AdapterRefused(f"{checkpoint}: its adapter configuration's {key} is {cfg[key]!r}, not the run "
                                 f"policy's {value!r}: refusing to resume from it")
    if sorted(cfg["target_modules"]) != sorted(own_targets):
        raise AdapterRefused(f"{checkpoint}: its adapter targets other modules than the run's policy: refusing to resume")


def expected_keys(resolved) -> list[str]:
    """The tensor names PEFT saves for a default adapter on ``resolved`` modules: each module's A and B weights."""
    return sorted(f"base_model.model.{target}.lora_{part}.weight" for target in resolved for part in ("A", "B"))


def _check_header(directory: Path, lora: LoraConfig, resolved) -> None:
    """The adapter weights' header holds exactly the resolved targets' A and B matrices, of rank ``r``, floating point."""
    path = directory / policy.ADAPTER_WEIGHTS_FILE
    header = safetensors_header(path)
    want = expected_keys(resolved)
    if sorted(header) != want:
        missing, extra = sorted(set(want) - set(header)), sorted(set(header) - set(want))
        raise AdapterRefused(f"{path}: its tensors are not the manifest's targets' LoRA matrices ({len(missing)} "
                             f"missing, the first {missing[0] if missing else '-'}; {len(extra)} extra, the first "
                             f"{extra[0] if extra else '-'})")
    for name, entry in header.items():
        shape = entry["shape"]
        rank_ok = (len(shape) == 2 and ((name.endswith("lora_A.weight") and shape[0] == lora.r)
                                        or (name.endswith("lora_B.weight") and shape[1] == lora.r)))
        if not rank_ok or entry["dtype"] not in policy.ADAPTER_TENSOR_DTYPES:
            raise AdapterRefused(f"{path}: {name} is a {entry['dtype']} tensor of shape {shape}, not a floating-point "
                                 f"rank-{lora.r} LoRA matrix")


# ---------------------------------------------------------------------------------------
# What an adapter claims of its tokenizer, template, origin and token settings
# ---------------------------------------------------------------------------------------


def saved_tokenizer(record: AdapterRecord):
    """The tokenizer saved in an adapter directory, loaded locally with no model (its own chat format when it has one).

    The library's loader checks it against the directory's own ``tokenizer.json`` (``chat.check_tokenizer_file``).
    """
    from transformers import AutoTokenizer

    directory = str(record.directory)
    if record.chat_format is not None:
        return chat.load_tokenizer(directory, None, local_files_only=True, chat_format=record.chat_format)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True,
                                              trust_remote_code=False)  # never a model's own code
    chat.check_tokenizer_file(tokenizer, chat.tokenizer_file(directory, None))
    return tokenizer


def check_tokenizer_claims(record: AdapterRecord, tokenizer) -> None:
    """Refuse an adapter whose manifest's semantic claims are not true of ``tokenizer`` (its saved one, or the one used).

    The tokenizer fingerprint (``chat.tokenizer_fingerprint`` in the adapter's format, the library's default for a
    native template) and the template hash must be the manifest's, so a manifest whose files map was updated
    consistently but whose claims are stale cannot pass. The origin file of an adapter in one of this library's formats must record that format
    and the template the tokenizer carries (``stage.classify_model_origin`` must call it this project's current model);
    a native one has none (``read_adapter`` checks its absence).
    """
    from ludus_core import stage

    fmt = record.chat_format or policy.DEFAULT_CHAT_FORMAT
    if chat.tokenizer_fingerprint(tokenizer, fmt) != record.manifest["tokenizer_sha256"]:
        raise AdapterRefused(f"the adapter at {record.directory} claims another tokenizer than the one it holds (its "
                             f"tokenizer fingerprint differs from the manifest's): refusing it")
    template = template_sha256(tokenizer.chat_template)
    if template != record.manifest["template_sha256"]:
        raise AdapterRefused(f"the adapter at {record.directory} claims another chat template than its tokenizer "
                             f"carries: refusing it")
    if record.chat_format is None:
        return
    try:
        origin = stage.read_model_origin(record.directory)
        # own: the template the directory's tokenizer carries; installed: this code's template of the format
        verdict = stage.classify_model_origin(origin, own_template_sha256=template,
                                              installed_template_sha256=chat.template_hash(record.chat_format))
        recorded = stage.model_chat_format(origin)
    except Exception as err:  # noqa: BLE001 - a malformed origin record is the adapter's own contradiction
        raise AdapterRefused(f"the adapter at {record.directory}: its origin file cannot be read as this project's "
                             f"({type(err).__name__}: {str(err).splitlines()[0] if str(err) else ''})") from None
    outcome = verdict[0] if isinstance(verdict, tuple) else getattr(verdict, "outcome", verdict)
    if recorded != record.chat_format or outcome != policy.MODEL_ORIGIN_CURRENT:
        raise AdapterRefused(f"the adapter at {record.directory}: its origin file says {recorded!r} ({outcome}), not "
                             f"the {record.chat_format!r} its manifest and tokenizer carry: refusing it")


def token_settings(record: AdapterRecord, tokenizer) -> dict:
    """The adapter's effective end, pad and begin token ids, proved consistent across its config, tokenizer and generation.

    Its copy of the base's ``config.json`` (written with the tokenizer's ids, ``write_adapter_final``) must agree with
    the saved tokenizer's ids, and its generation config's pad id with the tokenizer's and its end ids must include the
    tokenizer's end token. Returns the ``policy.EFFECTIVE_TOKEN_KEYS`` values a merged model carries.
    """
    try:
        cfg = json.loads((record.directory / policy.BASE_CONFIG_FILE).read_text())
        generation = json.loads((record.directory / "generation_config.json").read_text())
    except (OSError, ValueError, UnicodeDecodeError) as err:
        raise AdapterRefused(f"the adapter at {record.directory}: its config or generation config cannot be read "
                             f"({type(err).__name__})") from None
    if not isinstance(cfg, dict) or not isinstance(generation, dict):
        raise AdapterRefused(f"the adapter at {record.directory}: its config or generation config is not an object")
    if cfg.get("eos_token_id") != tokenizer.eos_token_id or cfg.get("pad_token_id") != tokenizer.pad_token_id:
        raise AdapterRefused(f"the adapter at {record.directory}: its config.json's end and pad ids "
                             f"({cfg.get('eos_token_id')}, {cfg.get('pad_token_id')}) are not its tokenizer's "
                             f"({tokenizer.eos_token_id}, {tokenizer.pad_token_id})")
    ends = generation.get("eos_token_id")
    ends = ends if isinstance(ends, list) else [ends]
    if generation.get("pad_token_id") != tokenizer.pad_token_id or tokenizer.eos_token_id not in ends:
        raise AdapterRefused(f"the adapter at {record.directory}: its generation config's pad and end ids do not "
                             f"agree with its tokenizer's")
    return {key: cfg.get(key) for key in policy.EFFECTIVE_TOKEN_KEYS}


# ---------------------------------------------------------------------------------------
# What a consumer checks against what it was asked to do
# ---------------------------------------------------------------------------------------


def check_hyperparameters(record: AdapterRecord, lora: LoraConfig) -> None:
    """An input adapter's LoRA is the recipe's (rank, scale, dropout, targets; ``init_adapter`` aside): never resized.

    The base's quantization is compared first and named on its own: a QLoRA adapter continues only over the same
    quantization contract (its compute dtype and double quantization included), an ordinary adapter only over an
    unquantized base, so neither is ever reinterpreted as the other.
    """
    if record.lora.quantization != lora.quantization:
        def described(q):
            return "an unquantized base (ordinary LoRA)" if q is None else f"a {q.describe()} base (QLoRA)"

        raise AdapterRefused(f"the adapter at {record.directory} was trained over {described(record.lora.quantization)}, "
                             f"and the recipe asks for {described(lora.quantization)}: an adapter continues over the base "
                             f"quantization it was trained with (set the recipe's lora.quantization to match)")
    if record.lora.hyperparameters() != lora.hyperparameters():
        raise AdapterRefused(f"the adapter at {record.directory} was trained with LoRA {record.lora.hyperparameters()}, "
                             f"but the recipe asks for {lora.hyperparameters()}: a run continues an adapter with its own "
                             f"rank, scale, dropout and targets (merge it and start a new run to change them)")


def same_source(recorded: dict, current: dict) -> bool:
    """Whether two base sources name one base: the same pinned repository and revision, or the same canonical local path."""
    if recorded.get("kind") != current.get("kind"):
        return False
    if recorded["kind"] == "hub":
        return recorded["repo"] == current["repo"] and recorded["revision"] == current["revision"]
    return recorded["path"] == current["path"]


def check_base_binding(record: AdapterRecord, base: ModelConfig, *, require_files: bool = False) -> bool:
    """Refuse an adapter bound to another base; return True when the base's bytes were compared, False when not cached yet.

    The source is compared first (labels and chat formats aside; a local base by its canonical path). Then the base
    files the model library loads: when they are on this machine their digests must equal the manifest's; when a Hub
    base is not cached yet the bytes are compared once the run has fetched it, before any optimizer, and
    ``require_files`` (a merge or an evaluation, which never download the base) refuses instead.
    """
    current = base_source(base)
    if not same_source(record.base, current):
        raise AdapterRefused(f"the adapter at {record.directory} is bound to the base {describe_source(record.base)}, "
                             f"not {describe_source(current)}: an adapter is used on its own base only")
    directory = base_directory(base)
    files = None if directory is None else base_files_record(directory)
    if files is None:
        if require_files or hub.is_local_model(base):
            raise AdapterRefused(f"the base {describe_source(current)} is not complete on this machine, so the "
                                 f"adapter's binding to its bytes cannot be checked (cache the pinned base first)")
        return False
    refuse_unless_base_files(record.base_files, files, record.directory)
    return True


def refuse_unless_base_files(recorded: dict, current: dict, where) -> None:
    """Refuse when a base's ``config.json`` and weights are not, file for file, the bytes an adapter or a run recorded."""
    if recorded != current:
        moved = sorted(name for name in set(recorded) | set(current) if recorded.get(name) != current.get(name))
        raise AdapterRefused(f"the base's files are not the ones {where} recorded ({', '.join(moved[:4])}): an adapter "
                             f"is used on the exact base it was trained on")


def describe_source(source: dict) -> str:
    """A base source for a message: ``repo at revision[:12]`` or ``the local directory PATH``."""
    if source["kind"] == "hub":
        return f"{source['repo']} at {source['revision'][:12]}"
    return f"the local directory {source['path']}"


def base_weight_name(shapes: dict[str, tuple], target: str) -> tuple[str, str] | None:
    """Where an adapter target's weight is in a base's header: ``(the on-disk name, the route)``, or None if not there.

    A target is named as the LOADED model names its module (``model.layers.0.mlp.down_proj``); the header holds the
    names the checkpoint was SAVED under (``base_shapes``). Most bases save each weight under its loaded name, and that
    exact name, ``<target>.weight``, wins whenever it is on disk: the route is ``"exact"``. A checkpoint that wraps its
    text decoder saves the same weight under another prefix while the model library loads it as a causal LM
    (``policy.BASE_WRAPPED_DECODER_PREFIXES``, pairs of the loaded prefix and the on-disk prefix): for each pair whose
    loaded prefix starts the target, the candidate is the on-disk prefix, the rest of the target and ``.weight``.
    Exactly one candidate on disk is the weight, and its route is that on-disk prefix. Two are refused as ambiguous
    (``AdapterRefused``): which one the model loads would be a guess. None found is None.
    """
    exact = f"{target}.weight"
    if exact in shapes:
        return exact, "exact"
    found = []
    for loaded, on_disk in policy.BASE_WRAPPED_DECODER_PREFIXES:
        if target.startswith(loaded):
            name = f"{on_disk}{target[len(loaded):]}.weight"
            if name in shapes:
                found.append((name, on_disk))
    if len(found) > 1:
        raise AdapterRefused(f"the adapter targets {target}, which its base holds under more than one declared prefix "
                             f"({', '.join(name for name, _ in found)}): which weight the model loads is ambiguous")
    return found[0] if found else None


def _route_words(route: str) -> str:
    """A route of ``base_weight_name`` for a message: under the targets' own names, or under an on-disk prefix."""
    return "under their own names" if route == "exact" else f"under the prefix {route}"


def check_shapes(record: AdapterRecord, shapes: dict[str, tuple] | None) -> str | None:
    """With the base's header shapes, every resolved target is ONE 2-D weight and the adapter's matrices fit it exactly.

    Each target's weight is found by ``base_weight_name``: under its own (loaded) name, or under the on-disk prefix of
    a checkpoint that wraps its text decoder. Every target of one adapter must be found by the same route, all by
    their own names or all under the same prefix, since one base is saved one way; a second route is refused. Returns
    that route (``"exact"`` or the on-disk prefix), so a caller that needs the loaded and the saved names to be the same
    (the merge) can refuse the rest; None, checking nothing, when the base's shapes are not known.
    """
    if shapes is None:
        return None
    header = safetensors_header(record.directory / policy.ADAPTER_WEIGHTS_FILE)
    route = first = None
    for target in record.resolved_targets:
        found = base_weight_name(shapes, target)
        weight = None if found is None else shapes[found[0]]
        if weight is None or len(weight) != 2:
            raise AdapterRefused(f"the adapter targets {target}, which is not a 2-D weight of its base")
        if route is None:
            route, first = found[1], target
        elif found[1] != route:
            raise AdapterRefused(f"the adapter's targets are found in its base partly {_route_words(route)} ({first}) "
                                 f"and partly {_route_words(found[1])} ({target}): one base is saved one way, so its "
                                 f"names are not trusted")
        out_features, in_features = weight
        a = header[f"base_model.model.{target}.lora_A.weight"]["shape"]
        b = header[f"base_model.model.{target}.lora_B.weight"]["shape"]
        if a != [record.lora.r, in_features] or b != [out_features, record.lora.r]:
            raise AdapterRefused(f"the adapter's matrices for {target} are {a} and {b}, not rank {record.lora.r} on its "
                                 f"base's {in_features}->{out_features} projection")
    return "exact" if route is None else route  # no target (read_adapter refuses one) translates no name


def read_adapter_tensors(record: AdapterRecord) -> dict:
    """The adapter's tensors (CPU), read from bytes whose SHA-256 is the manifest's: the check and the load see one file."""
    from safetensors.torch import load

    path = _readable(record.directory / policy.ADAPTER_WEIGHTS_FILE, "the adapter weights")
    data = path.read_bytes()
    want = record.manifest["files"][policy.ADAPTER_WEIGHTS_FILE]
    if len(data) != want["size"] or hashlib.sha256(data).hexdigest() != want["sha256"]:
        raise AdapterRefused(f"{path} changed after it was checked: refusing to load it")
    return load(data)


def read_checkpoint_tensors(checkpoint: Path) -> dict:
    """A LoRA checkpoint's adapter tensors (CPU); its stamp was verified when the stage chose it, its header is checked."""
    from safetensors.torch import load

    path = Path(checkpoint) / policy.ADAPTER_WEIGHTS_FILE
    if entry_problem(path) is not None:
        raise AdapterRefused(f"{checkpoint} holds no readable {policy.ADAPTER_WEIGHTS_FILE}: it is not a LoRA run's "
                             f"checkpoint")
    safetensors_header(path)
    return load(path.read_bytes())


# ---------------------------------------------------------------------------------------
# Output containment
# ---------------------------------------------------------------------------------------


def inside(path: str | Path, root: str | Path) -> bool:
    """Whether ``path`` resolves to ``root`` or to somewhere beneath it."""
    child, parent = Path(path).resolve(), Path(root).resolve()
    return child == parent or parent in child.parents


def refuse_outputs_inside(sources: dict, **roots) -> None:
    """Refuse any output root (a run's, a results', a cache's, a final's, a merge's) that resolves into a base or adapter.

    ``sources`` maps a description (``the base``, ``the input adapter``) to its directory; ``roots`` the outputs by
    name. Checked at the command line and again where a stage, an evaluation or a merge is about to write, before
    anything exists.
    """
    for what, source in sources.items():
        if source is None:
            continue
        for name, root in roots.items():
            if root is not None and inside(root, source):
                raise AdapterRefused(f"--{name.replace('_', '-')} {root} lies inside {what} {source}, which is never "
                                     f"written; put outputs elsewhere")
