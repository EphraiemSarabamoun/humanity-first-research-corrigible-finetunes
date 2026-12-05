"""Load, layer and validate YAML configs into frozen dataclasses.

A config file describes one section of a run (a model, a hardware profile, a pipeline's recipe).
This module is responsible for three things and nothing else:

1. Layering: a file may name a parent with ``inherit: <relative path>``; the child is
   deep-merged over the parent (mappings merge key by key, everything else is replaced).
   Command-line overrides (``train.epochs=1``) are merged over the result the same way.
2. Validation: the merged mapping is converted into a frozen dataclass tree. Unknown keys,
   missing keys and wrong types are errors, so a typo in a YAML file fails at load time
   instead of silently falling back to a default.
3. Serialisation back to plain data (``to_dict``) for ``config.yaml`` in a run directory.

It does no I/O beyond reading the YAML files it is pointed at. Every way reading one can fail
(a file that does not exist or cannot be read, text that is not YAML, YAML that is not a
mapping) is a one-line ``ConfigError`` naming the file (``read_mapping``), so a pipeline that
turns ``ConfigError`` into a refusal never meets the parser's or the OS's own exception.

The raw API keeps that promise by itself, without the phase runner: ``read_mapping``, ``load`` and ``build`` turn any
``Exception`` into a ``ConfigError`` (``_only_config_errors``: what no rule names, a value or a
path nobody listed, becomes one naming the file and the exception's type), every check inside
that boundary, the kind ``load`` is asked for included. A ``ConfigError`` a rule raised keeps its
own words. A ``ConfigError``'s message is always one line (``phases.one_line``), whatever path or
value it names: a file name with a line break in it included. **By design, an exception that is
not an ``Exception`` passes through** (an interrupt, an exit, or a class written to behave like
one): turning anything at all into the one line is ``phases.run_command``'s job in validation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import re
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ludus_core import policy
from ludus_core.phases import Refusal, one_line


class ConfigError(Refusal, ValueError):
    """A config file or override is malformed, incomplete or inconsistent: a refusal (``phases.Refusal``), still a ValueError.

    Its message is one line, made so by ``phases.one_line`` when it is raised (uncut: the
    refusal's line cuts it), so whatever it names, a path with a line break in it included,
    cannot break the line. Making it one line twice changes nothing, so a copy is the same.
    """

    def __init__(self, message: object = "") -> None:
        super().__init__(one_line(str(message), cut=False))


# The metadata key of a field added to a section after configurations were stored: while it holds
# its default, ``to_dict`` leaves it out, so a configuration written before the field existed keeps
# its bytes (its config.yaml) and its fingerprint. Set to any
# other value, it is data like every other field and moves the fingerprint. Public: a pipeline's
# own section marks a field it adds later with
# ``dataclasses.field(default=..., metadata={config.OMITTED_AT_DEFAULT: True})``.
OMITTED_AT_DEFAULT = "ludus_core.omitted_at_default"
# A private alias of the same object, kept working for code that uses it, so either name marks a
# field alike.
_OMITTED_AT_DEFAULT = OMITTED_AT_DEFAULT


# ---------------------------------------------------------------------------------------
# Section dataclasses. Field names are the YAML keys.
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RandomInit:
    """A small model of a known architecture with seeded random weights (tests, CPU shakedowns).

    ``family`` is a transformers model type (``qwen3``); the other fields are that config's
    own argument names. The vocabulary always comes from the tokenizer, so every id it can
    emit has an embedding.
    """

    family: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    tie_word_embeddings: bool
    seed: int

    def __post_init__(self) -> None:
        for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "head_dim", "max_position_embeddings"):
            _check_positive(key, getattr(self, key))
        check_seed("seed", self.seed)
        if not known_model_family(self.family):
            from importlib.metadata import version

            raise ConfigError(f"family {self.family!r} is not a model type transformers {version('transformers')} "
                              f"knows, so no model can be built from it (AutoConfig.for_model)")


@dataclass(frozen=True)
class ModelConfig:
    """The model a run starts from, from exactly one source.

    Two sources, never both:

    * **A pinned Hub repository** (``repo`` and ``revision``, a full commit hash): its weights, or,
      with ``random_init``, a seeded random model on its tokenizer. This is every config written
      before local sources existed, and it reads, serialises and fingerprints byte for byte as
      before.
    * **A local full-model directory** (``path``): a model already on disk, a post-trained
      checkpoint or another run's ``final/``, whose own files hold its weights, tokenizer and
      configuration. ``repo`` and ``revision`` are then None (there is no Hub commit to pin, and the
      run fingerprints the directory's bytes instead), ``random_init`` is refused (the directory
      brings its weights), and ``path`` must be an absolute, normalized path. A hand-written YAML
      must give it so; the ``ludus-sft --init`` flag resolves a relative one at the command line.
      Whether the directory exists, is resolved and holds full weights is checked by the pipeline's
      validation (``hub.local_model_directory``), not here: building a config reads no model files.

    ``allow_template_conversion`` (a local directory only) is the caller's permission, persisted with
    the run's config and so in its fingerprints, to replace the directory's own chat template with
    this library's template of ``chat_format`` when the two texts differ (the SFT pipeline's template rule,
    ``ludus_sft.local_source``); it is refused on a Hub config. ``path`` and it were added after
    configurations were stored (``OMITTED_AT_DEFAULT``): at their defaults they are left out of the
    configuration's data, so a Hub config's ``config.yaml`` and fingerprint do not move.
    ``chat_format`` names the model family's chat format, one of ``policy.CHAT_FORMATS``, defined in
    ``ludus_core.chat``: ``chatml`` when the key is absent, and then
    left out of the configuration's data (``to_dict``), so every existing config, cache key and run
    reads byte for byte as before. The positional order of the fields is unchanged (``name``,
    ``repo``, ``revision``, ``random_init``, ``chat_format``); ``path`` and ``allow_template_conversion`` come last.
    ``trust_remote_code`` and ``remote_code_sha256`` let a model whose type the model library
    does not know load through its own Python files: only together, only with a file name and sha256 for each file
    (``{"modeling_x.py": "<64 hex>"}``), never with ``random_init``, and only for a type and hashes
    ``policy.REMOTE_CODE`` accepts, which ``ludus_core.remote_code`` checks against the files at load. Added after
    configurations were stored, both are left out at their defaults, so every existing config, cache key and
    fingerprint is unchanged; set, they are data and the run's provenance records the hashes (``runs.hub_sources``).
    """

    name: str
    repo: str | None = None
    revision: str | None = None
    random_init: RandomInit | None = None
    chat_format: str = dataclasses.field(default=policy.DEFAULT_CHAT_FORMAT, metadata={OMITTED_AT_DEFAULT: True})
    path: str | None = dataclasses.field(default=None, metadata={OMITTED_AT_DEFAULT: True})
    allow_template_conversion: bool = dataclasses.field(default=False, metadata={OMITTED_AT_DEFAULT: True})
    trust_remote_code: bool = dataclasses.field(default=False, metadata={OMITTED_AT_DEFAULT: True})
    remote_code_sha256: dict | None = dataclasses.field(default=None, metadata={OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        if self.path is None:
            _check_hub_source(self.repo, self.revision)
            if self.allow_template_conversion:
                raise ConfigError("model.allow_template_conversion permits replacing a local model directory's own chat "
                                  "template with this library's (model.path); a Hub model's config names its chat format "
                                  "(model.chat_format) and has no such permission")
        else:
            _check_local_source(self.path, self.repo, self.revision, self.random_init)
        _check_choice("model.chat_format", self.chat_format, policy.CHAT_FORMATS)
        _check_remote_code(self.trust_remote_code, self.remote_code_sha256, self.random_init)


_REMOTE_CODE_FILE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.py")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _check_remote_code(trust: bool, pins: dict | None, random_init: "RandomInit | None") -> None:
    """``trust_remote_code`` and ``remote_code_sha256`` only together: a file name (``name.py``, no folder) and a
    sha256 (64 lowercase hex) for each file, at least one; never with random weights (they have no code of their own).
    Whether the type and hashes are the accepted ones is ``remote_code``'s check at load, against the files."""
    if not isinstance(trust, bool):
        raise ConfigError(f"model.trust_remote_code is true or false, got {trust!r}")
    if not trust:
        if pins is not None:
            raise ConfigError("model.remote_code_sha256 pins a model's own code, which runs only with "
                              "model.trust_remote_code: true; set both or neither")
        return
    if not isinstance(pins, dict) or not pins:
        raise ConfigError("model.trust_remote_code: true needs model.remote_code_sha256, the sha256 of each of the "
                          "model's own Python files ({file: sha256})")
    for name, digest in pins.items():
        if not isinstance(name, str) or not _REMOTE_CODE_FILE.fullmatch(name):
            raise ConfigError(f"model.remote_code_sha256: {name!r} is not a Python file name of the model's own folder")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ConfigError(f"model.remote_code_sha256.{name}: expected 64 lowercase hex characters, got {digest!r}")
    if random_init is not None:
        raise ConfigError("model.trust_remote_code loads a model's own code with its weights; model.random_init builds "
                          "random weights of a known architecture and takes none")


def _check_hub_source(repo: str | None, revision: str | None) -> None:
    """A model with no ``path`` comes from the Hub: it needs a repository and its full commit hash.

    The refusals read as the configuration builder's own for a missing key, and the revision's as
    it always did (``_check_revision``), so a Hub config is refused exactly as before local sources.
    """
    if repo is None:
        raise ConfigError("missing key 'repo' for ModelConfig: a model comes from a pinned Hub repository (repo and "
                          "revision) or from a local full-model directory (path)")
    if revision is None:
        raise ConfigError("missing key 'revision' for ModelConfig: a Hub repository is pinned by its full commit hash")
    _check_revision("model.revision", revision)


def _check_local_source(path: str, repo: str | None, revision: str | None, random_init: "RandomInit | None") -> None:
    """A model with a ``path`` comes from that local directory alone: no repository, no revision, no random weights.

    Refuses an ambiguous config (a path beside a repository or a revision: two sources) and a path
    that is not absolute and normalized (``os.path.normpath`` leaves it as it is). Reads nothing on
    disk: the directory itself is checked where a pipeline validates the model.
    """
    import os

    if repo is not None or revision is not None:
        raise ConfigError(f"model.path {path!r} names a local model directory, so model.repo and model.revision must be "
                          f"absent (a model has exactly one source), got repo {repo!r} and revision {revision!r}")
    if random_init is not None:
        raise ConfigError(f"model.random_init builds random weights on a Hub repository's tokenizer; model.path {path!r} "
                          f"is a local directory that brings its own weights, so it cannot take random_init")
    if not path or not os.path.isabs(path) or os.path.normpath(path) != path:
        raise ConfigError(f"model.path must be an absolute, normalized directory path (ludus-sft --init resolves a "
                          f"relative one), got {path!r}")


@dataclass(frozen=True)
class QLoraConfig:
    """QLoRA's quantization of the base: ``lora.quantization`` in a recipe (``{}`` opts in with both defaults).

    The QLoRA design fixes everything but two settings: the backend is bitsandbytes, the weights
    are 4-bit NormalFloat (NF4) blocks in uint8 storage, quantized while the original full base loads onto the one
    admitted card (``ludus_core.qlora``), from the original weights loaded in float32 (``policy.QLORA_LOAD_DTYPE``,
    whatever dtype the checkpoint stores them in). A recipe chooses only ``compute_dtype``, the dtype the packed layers compute
    in (``policy.QLORA_COMPUTE_DTYPES``, bfloat16 by default), and ``double_quant``, whether the blocks' scales are
    quantized too (a real boolean, true by default). Any other key is refused by the configuration builder, as for
    every section, so a recipe cannot ask for another bit width, format or backend by a key this code would ignore.

    ``record`` is the contract an adapter's manifest and a run's provenance carry: the five fixed values (the load dtype
    among them, the seventh key) and the two requested ones. ``from_record`` reads one back strictly (exactly those
    keys, the fixed values exactly, the requested ones typed), so a manifest can describe only this contract, never
    widen it. ``load_dtype`` is deliberately not a field: a recipe cannot change it.
    """

    compute_dtype: str = policy.QLORA_DEFAULT_COMPUTE_DTYPE
    double_quant: bool = policy.QLORA_DEFAULT_DOUBLE_QUANT

    def __post_init__(self) -> None:
        if not isinstance(self.compute_dtype, str) or self.compute_dtype not in policy.QLORA_COMPUTE_DTYPES:
            raise ConfigError(f"lora.quantization.compute_dtype must be one of {list(policy.QLORA_COMPUTE_DTYPES)}, "
                              f"got {_kind(self.compute_dtype)}")
        if not isinstance(self.double_quant, bool):
            raise ConfigError(f"lora.quantization.double_quant must be true or false, got {_kind(self.double_quant)}")

    def record(self) -> dict:
        """The quantization contract, fixed values first (``policy.QLORA_RECORD_KEYS`` order): what a manifest records."""
        return {"backend": policy.QLORA_BACKEND, "bits": policy.QLORA_BITS, "quant_type": policy.QLORA_QUANT_TYPE,
                "quant_storage": policy.QLORA_QUANT_STORAGE, "compute_dtype": self.compute_dtype,
                "double_quant": self.double_quant, "load_dtype": policy.QLORA_LOAD_DTYPE}

    def describe(self) -> str:
        """The contract in words, for a refusal or a ``--check`` line (no torch, no backend imported)."""
        return (f"{policy.QLORA_BITS}-bit {policy.QLORA_QUANT_TYPE.upper()} ({policy.QLORA_BACKEND}, "
                f"{policy.QLORA_QUANT_STORAGE} storage, packed from {policy.QLORA_LOAD_DTYPE} weights, "
                f"{'double' if self.double_quant else 'single'} quantization, {self.compute_dtype} compute)")

    @classmethod
    def from_record(cls, record: Any) -> "QLoraConfig":
        """A recorded contract (``record``'s mapping) read back strictly; anything else is a ``ConfigError`` naming why."""
        if not isinstance(record, dict) or set(record) != set(policy.QLORA_RECORD_KEYS):
            keys = sorted(record) if isinstance(record, dict) else _kind(record)
            raise ConfigError(f"a quantization record holds exactly {list(policy.QLORA_RECORD_KEYS)}, got {keys}")
        fixed = {"backend": policy.QLORA_BACKEND, "bits": policy.QLORA_BITS, "quant_type": policy.QLORA_QUANT_TYPE,
                 "quant_storage": policy.QLORA_QUANT_STORAGE, "load_dtype": policy.QLORA_LOAD_DTYPE}
        for key, value in fixed.items():
            if type(record[key]) is not type(value) or record[key] != value:
                raise ConfigError(f"a quantization record's {key} is {_kind(record[key])}; this mechanism runs only "
                                  f"{value!r}")
        return cls(compute_dtype=record["compute_dtype"], double_quant=record["double_quant"])


def probe_weights_dtypes(quantization: "QLoraConfig | None", ordinary: tuple[str, ...]) -> tuple[str, ...]:
    """The weight dtypes a probe measures: ``ordinary`` (both, as ever) without QLoRA; for QLoRA the fixed load dtype alone.

    The one home of that choice for both pipelines' probes and their ``--check`` lines (torch-free, so a command line
    can say it): a QLoRA probe must not build a second, differently rounded NF4 base from bfloat16-loaded weights, so
    it measures one pass, loaded in ``policy.QLORA_LOAD_DTYPE``, computing in the recipe's ``compute_dtype``.
    """
    return ordinary if quantization is None else (policy.QLORA_LOAD_DTYPE,)


@dataclass(frozen=True)
class LoraConfig:
    """Ordinary LoRA on an unquantized full base: the one shared section both pipelines' recipes take as ``lora``.

    The SFT recipe's ``sft.lora`` and the RL recipe's ``rl.lora`` are this section, optional and left
    out of the recipe's data while absent (``OMITTED_AT_DEFAULT``), so a recipe without one is the
    full-parameter recipe it always was, byte for byte. Present, it asks for LoRA training: low-rank
    adapter matrices of rank ``r`` on the base's ordinary linear projections, scaled by
    ``alpha / r``, with dropout ``dropout`` on their input, while every base weight stays frozen. The
    optimization settings (learning rate, schedule, steps) stay in the recipe's train section.

    ``target_modules`` is the special string ``policy.LORA_ALL_LINEAR`` (every module that is exactly
    ``torch.nn.Linear``, never an embedding or the output head; ``ludus_core.lora.resolve_targets``)
    or a nonempty tuple of unique literal module-name suffixes (``q_proj``, ``self_attn.v_proj``),
    each of which must match a supported module of the loaded base. ``init_adapter`` (an absolute,
    normalized directory; the ``--adapter`` flag resolves a relative one) starts the adapter from a
    base-bound adapter this project wrote (``ludus_core.adapter``) instead of PEFT's fresh
    initialization; it is part of the recipe and so of the run's identity, while the adapter's own
    hyperparameters must equal the other fields here. Building a config reads no files: whether the
    directory holds a valid adapter is the pipeline's validation.

    ``quantization`` (a ``QLoraConfig``, None by default) asks for QLoRA: the same adapter trained over the base
    quantized to 4 bits as it loads (``ludus_core.qlora``). It was added after configurations were stored
    (``OMITTED_AT_DEFAULT``): absent or null it is left out of the recipe's data, so an ordinary LoRA recipe, its
    fingerprint and every adapter it wrote read exactly as before; ``hyperparameters`` carries it only when set.
    """

    r: int = policy.LORA_DEFAULT_RANK
    alpha: float = policy.LORA_DEFAULT_ALPHA
    dropout: float = policy.LORA_DEFAULT_DROPOUT
    target_modules: tuple[str, ...] | str = policy.LORA_ALL_LINEAR
    init_adapter: str | None = None
    quantization: QLoraConfig | None = dataclasses.field(default=None, metadata={OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        if isinstance(self.r, bool) or not isinstance(self.r, int) or self.r <= 0:
            raise ConfigError(f"lora.r must be a positive whole number (the adapter's rank), got {_kind(self.r)}")
        alpha = _strict_number("lora.alpha", self.alpha)
        if not alpha > 0:
            raise ConfigError(f"lora.alpha must be a positive finite number (the adapter's scale is alpha / r), "
                              f"got {self.alpha!r}")
        dropout = _strict_number("lora.dropout", self.dropout)
        if not 0.0 <= dropout < 1.0:
            raise ConfigError(f"lora.dropout must be at least 0 and below 1, got {self.dropout!r}")
        object.__setattr__(self, "alpha", alpha)  # an integer alpha from Python reads as the float YAML would give
        object.__setattr__(self, "dropout", dropout)
        _check_lora_targets(self.target_modules)
        _check_init_adapter(self.init_adapter)
        if self.quantization is not None and not isinstance(self.quantization, QLoraConfig):
            raise ConfigError(f"lora.quantization is a mapping of compute_dtype and double_quant (QLoraConfig) or "
                              f"absent, got {_kind(self.quantization)}")

    def hyperparameters(self) -> dict:
        """The adapter's shape and scale, without ``init_adapter``: what an adapter's manifest records and must match.

        A QLoRA section adds ``quantization`` (``QLoraConfig.record``: the fixed contract and the requested settings);
        an ordinary one has exactly the four keys it always had, so its manifests and comparisons do not move.
        """
        targets = self.target_modules
        out = {"r": self.r, "alpha": self.alpha, "dropout": self.dropout,
               "target_modules": targets if isinstance(targets, str) else list(targets)}
        if self.quantization is not None:
            out["quantization"] = self.quantization.record()
        return out


def _strict_number(what: str, value: Any) -> float:
    """A finite real number given as an int or a float (never a bool), as a float; anything else refuses."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{what} must be a number, got {_kind(value)}")
    try:
        number = float(value)
    except OverflowError:
        raise ConfigError(f"{what} is too large for a floating-point number, got {_kind(value)}") from None
    if not math.isfinite(number):
        raise ConfigError(f"{what} must be a finite number, got {value!r}")
    return number


def _check_lora_targets(targets: Any) -> None:
    """``target_modules`` is ``policy.LORA_ALL_LINEAR`` or a nonempty tuple of unique literal dotted module suffixes."""
    if isinstance(targets, str):
        if targets != policy.LORA_ALL_LINEAR:
            raise ConfigError(f"lora.target_modules is the string {policy.LORA_ALL_LINEAR!r} or a list of module-name "
                              f"suffixes (q_proj, v_proj), got the string {targets!r}")
        return
    if not isinstance(targets, tuple) or not targets:
        raise ConfigError(f"lora.target_modules is {policy.LORA_ALL_LINEAR!r} or a nonempty list of module-name "
                          f"suffixes, got {_kind(targets)}")
    for target in targets:
        if not isinstance(target, str) or not re.fullmatch(policy.LORA_TARGET_PATTERN, target):
            raise ConfigError(f"each of lora.target_modules is a literal module-name suffix of dotted identifiers "
                              f"(q_proj, self_attn.v_proj; never a pattern or {policy.LORA_ALL_LINEAR!r} in a list), "
                              f"got {_kind(target)}")
    repeated = next((target for target in targets if targets.count(target) > 1), None)
    if repeated is not None:
        raise ConfigError(f"lora.target_modules names {repeated!r} more than once; each suffix once")


def _check_init_adapter(path: Any) -> None:
    """``init_adapter`` is absent or an absolute, normalized directory path (reads nothing on disk)."""
    import os

    if path is None:
        return
    if not isinstance(path, str) or not path or not os.path.isabs(path) or os.path.normpath(path) != path:
        raise ConfigError(f"lora.init_adapter must be an absolute, normalized directory path (the --adapter flag "
                          f"resolves a relative one), got {_kind(path)}")


@dataclass(frozen=True)
class DatasetSource:
    """A dataset split on the Hub, pinned to one commit."""

    repo: str
    revision: str
    split: str
    config: str | None = None

    def __post_init__(self) -> None:
        _check_revision(f"{self.repo} revision", self.revision)


@dataclass(frozen=True)
class GPUSpec:
    """One physical card, named by the UUID nvidia-smi reports for it."""

    uuid: str
    name: str
    memory_mib: int

    def __post_init__(self) -> None:
        if not self.uuid.startswith(policy.GPU_UUID_PREFIX) or not self.name.strip():
            raise ConfigError(f"a gpu needs an nvidia-smi UUID ({policy.GPU_UUID_PREFIX}...) and a name, got {self.uuid!r}, {self.name!r}")
        _check_positive("gpu.memory_mib", self.memory_mib)


@dataclass(frozen=True)
class GPUKind:
    """Cards named by kind, for a machine whose UUIDs nobody knows in advance.

    ``count`` cards whose reported name contains ``name`` (case-insensitively) and whose total
    memory is at least ``min_memory_mib``: a rented machine's "8 H100s". Admission chooses which
    (``guards.select_gpus``): among the cards that match and are free, lowest index first.
    """

    count: int
    name: str
    min_memory_mib: int

    def __post_init__(self) -> None:
        _check_positive("gpus.count", self.count)
        if not self.name.strip():
            raise ConfigError("gpus.name must name the kind of card (a part of the name nvidia-smi reports), got a blank")
        _check_positive("gpus.min_memory_mib", self.min_memory_mib)


@dataclass(frozen=True)
class HardwareConfig:
    """Where a run executes and the optimizer that fits there: the fields both pipelines read.

    The base of each pipeline's hardware profile. A pipeline
    subclasses it with its own batch-shape fields (the SFT pipeline its micro-batch, the RL
    pipeline its micro-batch and generation chunk) and checks them in its own
    ``__post_init__``, after calling this one. Unknown keys stay an error, so a profile that
    carries the other pipeline's fields refuses to load in this one: intended.

    ``foreign_memory_limit_mib`` (optional, a positive number) is the most memory, in MiB, other
    processes may hold on the profile's card before the GPU guard refuses it as in use by someone
    else; absent, the guard uses ``policy.GPU_FOREIGN_MEMORY_LIMIT_MIB``. A profile raises the limit with it rather than switching the check off, which
    ``allow_shared_gpu: true`` still does for those who mean it. It is keyword-only, so a pipeline's
    subclass keeps its own fields positional, and it is left out of the profile's data while
    absent, so every existing profile keeps its bytes and its fingerprint.

    ``checkpoints_kept`` (optional, 1 or 2, ``policy.CHECKPOINTS_KEPT_CHOICES``) is how many stamped checkpoints a run
    on the profile's machine keeps: ``policy.CHECKPOINTS_KEPT``, 2, unless the profile says 1, since free disk is a
    property of the machine. The disk plan reads it (``disk.plan_for_hardware``) and so does the pruning
    (``stage.stage_callbacks``' ``keep``). Keyword-only and left out of the profile's data at its default, as the limit
    above, so every existing profile keeps its bytes and its fingerprint.

    A cuda profile may name its card, ``gpu:``, or (a ``CardsHardwareConfig``) its cards under ``gpus:``; one that
    names neither runs on the CUDA device the environment exposes (plain device choice, ``guards.select_gpu``).
    """

    name: str
    device: str
    gpu: GPUSpec | None
    allow_shared_gpu: bool
    precision: str
    weights_dtype: str
    optimizer: str
    gradient_checkpointing: bool
    foreign_memory_limit_mib: float | None = dataclasses.field(default=None, kw_only=True,
                                                               metadata={OMITTED_AT_DEFAULT: True})
    checkpoints_kept: int = dataclasses.field(default=policy.CHECKPOINTS_KEPT, kw_only=True,
                                              metadata={OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        _check_choice("device", self.device, policy.DEVICES)
        _check_choice("precision", self.precision, policy.PRECISIONS)
        _check_choice("weights_dtype", self.weights_dtype, policy.WEIGHT_DTYPES)
        _check_choice("optimizer", self.optimizer, policy.OPTIMIZERS)
        if self.device == "cpu" and self.gpu is not None:
            raise ConfigError("a cpu profile must not name a gpu")
        limit = self.foreign_memory_limit_mib
        if limit is not None and not (math.isfinite(limit) and limit > 0):  # an infinite limit would admit any card
            raise ConfigError(f"foreign_memory_limit_mib must be a positive finite number of MiB, got {limit!r}")
        kept = self.checkpoints_kept
        if isinstance(kept, bool) or kept not in policy.CHECKPOINTS_KEPT_CHOICES:
            raise ConfigError(f"checkpoints_kept must be one of {', '.join(map(str, policy.CHECKPOINTS_KEPT_CHOICES))}, "
                              f"got {kept!r}")


@dataclass(frozen=True)
class CardsHardwareConfig(HardwareConfig):
    """A hardware profile that may name any number of cards: the base a
    pipeline's profile derives from to run a stage on several cards.

    A cuda profile names its cards in exactly one of two ways. Pinned, by UUID: ``gpu:`` with one
    card, exactly as ``HardwareConfig`` (and then stored, fingerprinted and recorded byte for byte
    as one), or ``gpus:`` with a list of cards. By kind, for a rented machine whose UUIDs nobody
    knows in advance: ``gpus:`` with ``count``, ``name`` and ``min_memory_mib`` (``GPUKind``). A
    profile that names ``gpus:`` writes ``gpu: null``, as a cpu profile does. ``gpus`` is
    keyword-only, so a pipeline's subclass can still add fields without defaults after it, and it is
    left out of the profile's data while it is None (``OMITTED_AT_DEFAULT``). ``HardwareConfig``
    itself is unchanged: its fields, its constructor and every profile built on it read as before.
    """

    gpus: tuple[GPUSpec, ...] | GPUKind | None = dataclasses.field(default=None, kw_only=True,
                                                                     metadata={OMITTED_AT_DEFAULT: True})

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.device == "cpu" and self.gpus is not None:
            raise ConfigError("a cpu profile must not name gpus")
        if self.gpu is not None and self.gpus is not None:
            raise ConfigError("a profile names its cards one way: gpu: (one card) or gpus: (a list of cards, or count, "
                              "name and min_memory_mib), not both")
        if isinstance(self.gpus, tuple):
            _check_pinned_cards(self.gpus)


def pinned_cards(hardware: HardwareConfig) -> tuple[GPUSpec, ...]:
    """The cards a profile names by UUID, in order: ``gpu`` as one, or a ``gpus:`` list; none for cpu or for a kind."""
    if hardware.gpu is not None:
        return (hardware.gpu,)
    gpus = getattr(hardware, "gpus", None)
    return gpus if isinstance(gpus, tuple) else ()


def card_kind(hardware: HardwareConfig) -> GPUKind | None:
    """The kind of card a profile asks for (``gpus:`` with count, name and min_memory_mib), or None."""
    gpus = getattr(hardware, "gpus", None)
    return gpus if isinstance(gpus, GPUKind) else None


def worker_count(hardware: HardwareConfig) -> int:
    """How many processes a stage on a profile runs: one per card it names, and one on the cpu."""
    kind = card_kind(hardware)
    if kind is not None:
        return kind.count
    return max(1, len(pinned_cards(hardware)))


def _check_pinned_cards(cards: tuple[GPUSpec, ...]) -> None:
    """A ``gpus:`` list names at least one card, and each card once (UUIDs compared without regard to letter case)."""
    if not cards:
        raise ConfigError("gpus: an empty list names no card; give one card or more (uuid, name, memory_mib)")
    keys = [card.uuid.lower() for card in cards]
    repeated = next((card.uuid for card, key in zip(cards, keys) if keys.count(key) > 1), None)
    if repeated is not None:
        raise ConfigError(f"gpus: names card {repeated} more than once; each card once")


# The section kinds ``load`` knows, each with its dataclass. The core registers only the
# model; each pipeline registers its own kinds when its config module is imported:
# its recipe, and its hardware profile under a kind of its own,
# ``sft_hardware`` or ``rl_hardware``, because a program may import both
# pipelines in one process. Nothing registers ``hardware``: that stays the name a user and a
# run's stored config.yaml see. So this table never names a pipeline.
SECTIONS: dict[str, type] = {}


def register_section(kind: str, cls: type) -> None:
    """Make ``load(kind, path)`` build ``cls``; the one way a section kind becomes known.

    Registering the same class again is a no-op, so importing a pipeline's config module
    twice is harmless. Registering a kind that is already taken by a different class is an
    error: two pipelines (or two versions of one) would otherwise silently decide what one
    YAML file means.
    """
    if not isinstance(kind, str) or not kind:
        raise ConfigError(f"a section kind must be a non-empty string, got {kind!r}")
    if not dataclasses.is_dataclass(cls) or not isinstance(cls, type):
        raise ConfigError(f"section {kind!r} must be registered with a dataclass, got {cls!r}")
    held = SECTIONS.get(kind)
    if held is not None and held is not cls:
        raise ConfigError(f"section kind {kind!r} is already registered to {held.__module__}.{held.__qualname__}; "
                          f"refusing to register {cls.__module__}.{cls.__qualname__}")
    SECTIONS[kind] = cls


register_section("model", ModelConfig)


# ---------------------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------------------


def load(kind: str, path: str | Path, overrides: list[str] | None = None) -> Any:
    """Load one section file of the given kind, with its parents and overrides applied.

    ``kind`` must have been registered (``register_section``); the refusal names every kind
    that is, so a pipeline that forgot to import its config module says so. Every check is
    inside the boundary, the kind's included, so any ``Exception`` is a
    ``ConfigError`` (a kind that is not text, which cannot even be looked up, names the file); an
    exception that is not an ``Exception`` passes through, by design.
    """
    with _only_config_errors(str(path), "cannot be loaded as a configuration"):
        if kind not in SECTIONS:
            raise ConfigError(f"unknown config kind {kind!r}; registered: {sorted(SECTIONS)}")
        raw = load_layered(Path(path))
        raw = apply_overrides(raw, overrides or [])
        return build(SECTIONS[kind], raw, where=f"{kind}:{path}")


def load_layered(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Read a YAML mapping and merge it over the parent it names with ``inherit``.

    Each file of the chain, the parents included, is read by ``read_mapping``, so a parent
    that is missing, unreadable, not YAML or not a mapping refuses as the child would, naming
    the parent. ``inherit`` must name the parent as a path relative to the child.
    """
    path = _resolved(path)
    if path in _seen:
        chain = " -> ".join(str(p) for p in (*_seen, path))
        raise ConfigError(f"config inheritance cycle: {chain}")
    data = read_mapping(path)
    parent_ref = data.pop(policy.CONFIG_INHERIT_KEY, None)
    if parent_ref is None:
        return data
    if not isinstance(parent_ref, str) or not parent_ref:
        raise ConfigError(f"{path}: {policy.CONFIG_INHERIT_KEY} must name a parent file by a relative path, got {parent_ref!r}")
    parent = load_layered(path.parent / parent_ref, (*_seen, path))
    return deep_merge(parent, data)


def _resolved(path: Path) -> Path:
    """``path`` made absolute with its symbolic links followed; a path that cannot be resolved refuses, naming it.

    Resolving is how the inheritance chain sees a cycle, and it fails in ways the reader's own
    checks never meet: a loop of symbolic links, in the file or in a
    directory above it (``RuntimeError`` on Python 3.12, ``OSError`` from 3.13), and a path
    holding a NUL character, which no system path can (``ValueError``).
    """
    try:
        return path.resolve()
    except RuntimeError:  # Python 3.12's "Symlink loop from ..."
        raise ConfigError(f"{path}: cannot be read: a loop of symbolic links") from None
    except OSError as err:
        raise ConfigError(f"{path}: cannot be read: {err.strerror or err}") from None
    except ValueError:
        raise ConfigError(f"{path}: cannot be read: the path holds a NUL character") from None


def deep_merge(base: dict, over: dict) -> dict:
    """Return ``base`` with ``over`` merged in: mappings recurse, other values replace."""
    merged = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Merge ``dotted.key=value`` strings over a mapping; values are parsed as YAML."""
    result = raw
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"override {item!r} is not of the form dotted.key=value")
        value = _parse_config_text(text, f"override {item!r}")  # its value is YAML, read like a file's
        nested: Any = value
        for part in reversed(key.split(".")):
            nested = {part: nested}
        result = deep_merge(result, nested)
    return result


def to_dict(cfg: Any) -> Any:
    """Turn a config dataclass tree back into plain YAML-safe data (tuples become lists).

    A field marked as added after configurations were stored (``OMITTED_AT_DEFAULT``) is left
    out while it holds its default, so what was written before it existed is written the same.
    """
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in dataclasses.fields(cfg) if not _left_out(cfg, f)}
    if isinstance(cfg, (list, tuple)):
        return [to_dict(v) for v in cfg]
    if isinstance(cfg, dict):
        return {k: to_dict(v) for k, v in cfg.items()}
    return cfg


def _left_out(cfg: Any, field: dataclasses.Field) -> bool:
    """True for a field added after configurations were stored that holds its default (``to_dict``)."""
    return bool(field.metadata.get(OMITTED_AT_DEFAULT)) and getattr(cfg, field.name) == field.default


def flatten(data: Any, at: str = "") -> dict[str, Any]:
    """Every leaf of plain config data under its dotted key (``rl.train.temperature``).

    Mappings and lists are walked (list items as ``key[i]``); an empty mapping or list is a
    leaf of its own, so adding the first option to ``options: {}`` is a change too.
    """
    if isinstance(data, dict) and data:
        out: dict[str, Any] = {}
        for key, value in data.items():
            out.update(flatten(value, f"{at}.{key}" if at else str(key)))
        return out
    if isinstance(data, list) and data:
        out = {}
        for i, value in enumerate(data):
            out.update(flatten(value, f"{at}[{i}]"))
        return out
    return {at: data}


def canonical_sha256(value: Any) -> str:
    """SHA-256 of a JSON value in canonical form (sorted keys, no spaces): the one hash every fingerprint uses.

    Only JSON data is accepted (a value that is not raises TypeError), so two equal digests
    always mean the same data, never two objects that print alike. ``config_fingerprint``
    hashes a configuration with it and ``train.common.fingerprint_value`` every other input.
    """
    import hashlib
    import json

    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def config_fingerprint(cfg: Any) -> dict:
    """The fingerprint of a whole resolved configuration: its SHA-256 and every effective value.

    ``cfg`` is what a run writes to its config.yaml (a mapping of section dataclasses, every
    default resolved). The digest covers every section and every field generically, so a
    section added to a run's config later cannot be left out. The one fingerprint of a
    resolved configuration, shared by the stages: a run records this at start and a resume
    recomputes it from the stored config (``changed_config`` names what moved).
    """
    values = flatten(to_dict(cfg))
    return {"sha256": canonical_sha256(values), "values": values}


def changed_config(recorded: dict, current: dict) -> list[tuple[str, Any, Any]]:
    """Every key whose effective value differs between two ``config_fingerprint`` records, with both values.

    A key present on one side only is reported with ``None`` for the missing side.
    """
    old, new = recorded["values"], current["values"]
    return [(key, old.get(key), new.get(key)) for key in sorted(set(old) | set(new)) if old.get(key, KeyError) != new.get(key, KeyError)]


def dump_yaml(cfg: Any) -> str:
    """Serialise a config (dataclass tree or mapping) as YAML, keys in field order."""
    return yaml.safe_dump(to_dict(cfg), sort_keys=False)


# ---------------------------------------------------------------------------------------
# Typed construction
# ---------------------------------------------------------------------------------------


def build(cls: type, raw: Any, where: str) -> Any:
    """Convert a mapping into dataclass ``cls``, checking keys and types recursively; any failure is a ``ConfigError`` naming ``where``.

    Any failure that is an ``Exception``, a dataclass's own check included; an
    exception that is not an ``Exception`` passes through, by design.
    """
    with _only_config_errors(where, "cannot be built"):
        return _build(cls, raw, where)


def _build(cls: type, raw: Any, where: str) -> Any:
    """``build``'s work, without the guarantee that only a ``ConfigError`` leaves it."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping for {cls.__name__}, got {type(raw).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    not_text = [key for key in raw if not isinstance(key, str)]
    if not_text:  # a mapping built in code, not read from YAML: the reader refuses these earlier
        raise ConfigError(f"{where}: a key must be text, got {_kind(not_text[0])}")
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown} for {cls.__name__}")
    kwargs = {}
    for name, field in fields.items():
        if name not in raw:
            if field.default is not dataclasses.MISSING:
                continue
            raise ConfigError(f"{where}: missing key {name!r} for {cls.__name__}")
        kwargs[name] = _coerce(hints[name], raw[name], f"{where}.{name}")
    try:
        return cls(**kwargs)
    except ConfigError as err:
        raise ConfigError(f"{where}: {err}") from None


def _coerce(hint: Any, value: Any, where: str) -> Any:
    """Check ``value`` against a type hint and return it in the hinted form."""
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(hint)
        if value is None:
            if type(None) in options:
                return None
            raise ConfigError(f"{where}: may not be null")
        non_null = [opt for opt in options if opt is not type(None)]
        if len(non_null) == 1:
            return _coerce(non_null[0], value, where)
        return _coerce(_union_member_for(non_null, value, hint, where), value, where)
    if origin is tuple:
        (item_type, _ellipsis) = typing.get_args(hint)
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        return tuple(_coerce(item_type, v, f"{where}[{i}]") for i, v in enumerate(value))
    if dataclasses.is_dataclass(hint):
        return build(hint, value, where)
    if hint is dict:
        # A free-form mapping (an environment's options): whoever consumes it checks its keys.
        if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
            raise ConfigError(f"{where}: expected a mapping with string keys, got {value!r}")
        return dict(value)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if hint is float:
        # YAML 1.1 reads 2e-5 (no dot) as a string; insist on 2.0e-5 rather than guess.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r} (write floats as 2.0e-5)")
        try:
            number = float(value)
        except OverflowError:  # an integer YAML reads exactly, too large for a float (math.isfinite raises too)
            raise ConfigError(f"{where}: too large for a floating-point number, got {_kind(value)}") from None
        if not math.isfinite(number):
            raise ConfigError(f"{where}: must be a finite number, got {value!r}")
        return number
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported field type {hint}")


def _union_member_for(options: list, value: Any, hint: Any, where: str) -> Any:
    """The one member of a union of a list type and a section type that a value's shape asks for.

    A union of several types is read by the value's shape alone, never by trying each: a YAML
    list is the list member (``tuple[...]``), a mapping the section member (a dataclass). So
    ``gpus:`` is a list of cards or the mapping of a kind, and
    a value of any other shape is refused naming both. A union of other members is not supported.
    """
    lists = [opt for opt in options if typing.get_origin(opt) is tuple]
    sections = [opt for opt in options if dataclasses.is_dataclass(opt)]
    # A string member beside a list or a section (``lora.target_modules``: a shorthand or a list of names) is read by
    # shape too; a union of scalars alone (``int | str``) stays unsupported.
    strings = [opt for opt in options if opt is str]
    if (len(lists) + len(sections) + len(strings) != len(options) or len(lists) > 1 or len(sections) > 1
            or len(strings) > 1 or not (lists or sections)):
        raise ConfigError(f"{where}: unsupported union type {hint}")
    if isinstance(value, list) and lists:
        return lists[0]
    if isinstance(value, dict) and sections:
        return sections[0]
    if isinstance(value, str) and strings:
        return str
    shapes = [*(["a list"] if lists else []), *([f"a mapping ({sections[0].__name__})"] if sections else []),
              *(["a string"] if strings else [])]
    raise ConfigError(f"{where}: expected {' or '.join(shapes)}, got {_kind(value)}")


class _StrictLoader(yaml.SafeLoader):
    """yaml.SafeLoader that refuses a mapping with a repeated key (safe_load keeps the last)."""


def _construct_strict_mapping(loader, node, deep=False):
    """A mapping whose keys are all text and each used once; anything else is refused with its line."""
    seen = set()
    for key_node, _value in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):  # before hashing: a list key is unhashable, mixed keys cannot be sorted
            shown = {yaml.SequenceNode: "a list", yaml.MappingNode: "a mapping"}.get(type(key_node)) or _kind(key)
            raise ConfigError(f"a mapping key must be text, got {shown} at line {key_node.start_mark.line + 1}")
        if key in seen:
            raise ConfigError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_strict_mapping)


def parse_yaml(text: str):
    """Parse YAML strictly: safe types only, and a repeated key is an error, not an overwrite.

    Merge keys (``<<: *anchor``) are refused too, deliberately: a merge silently layers
    values, and layering has one home, ``inherit:``.
    """
    return yaml.load(text, Loader=_StrictLoader)


def _yaml_problem(err: yaml.YAMLError) -> str:
    """What is wrong with some YAML text, in one line, with the line and column the parser names.

    PyYAML's own message spans several lines (it quotes the text around the problem); a
    refusal is one line, so this keeps what it says and where: the context and the problem of
    a marked error, at the problem's line and column (1-based), or the reader's account of a
    character YAML does not allow.
    """
    mark = getattr(err, "problem_mark", None) or getattr(err, "context_mark", None)
    where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
    if isinstance(err, yaml.reader.ReaderError):
        code = err.character if isinstance(err.character, int) else ord(err.character[:1] or "\0")
        what = f"unacceptable character #x{code:04x} at position {err.position}: {err.reason}"
    else:
        parts = [part for part in (getattr(err, "context", None), getattr(err, "problem", None)) if part]
        what = ", ".join(parts) if parts else " ".join(str(err).split())
    return f"not valid YAML{where}: {what}"


def _parse_config_text(text: str, where: str) -> Any:
    """YAML text that is to be (part of) a configuration, parsed and its shape checked; every failure names ``where``.

    The parser's own refusals (a repeated key, a key that is not text) and its errors are
    ConfigErrors naming the file or override; so is anything else the parser can raise on
    hostile text (an integer too long to convert, a document nested past the recursion
    limit). Then the shape: no alias that contains itself, and no deeper nesting than
    ``policy.CONFIG_MAX_DEPTH``.
    """
    try:
        data = parse_yaml(text)
    except ConfigError as err:
        raise ConfigError(f"{where}: {err}") from None
    except yaml.YAMLError as err:
        raise ConfigError(f"{where}: {_yaml_problem(err)}") from None
    except (ValueError, TypeError, OverflowError, RecursionError) as err:
        raise ConfigError(f"{where}: cannot be read as a configuration ({_described(err)})") from None
    _check_shape(data, where)
    return data


def _check_shape(data: Any, where: str) -> None:
    """Refuse parsed YAML that no configuration has: an alias that contains itself, or nesting deeper than the policy allows.

    One walk over the nodes, not the paths: each mapping or list is visited once however many
    aliases refer to it (so a document of nested aliases, a "billion laughs", is checked in
    time linear in its text), a node met again while it is still being walked is a cycle, and
    each node's height is computed once from its children's. An explicit stack, so a deep
    document cannot exhaust the recursion limit here.
    """
    height: dict[int, int] = {}  # id of a node walked to the end -> the levels below and including it
    walking: set[int] = set()  # ids of the nodes on the current path
    stack: list[tuple[Any, bool]] = [(data, False)]
    while stack:
        node, children_done = stack.pop()
        if not isinstance(node, (dict, list)) or (id(node) in height and not children_done):
            continue
        children = [c for c in (node.values() if isinstance(node, dict) else node) if isinstance(c, (dict, list))]
        if children_done:
            walking.discard(id(node))
            height[id(node)] = 1 + max((height[id(c)] for c in children), default=0)
            if height[id(node)] > policy.CONFIG_MAX_DEPTH:
                raise ConfigError(f"{where}: nested more than {policy.CONFIG_MAX_DEPTH} levels deep; not a configuration")
            continue
        if id(node) in walking:
            raise ConfigError(f"{where}: an alias that contains itself; a configuration is a tree")
        walking.add(id(node))
        stack.append((node, True))
        for child in children:
            if id(child) in walking:
                raise ConfigError(f"{where}: an alias that contains itself; a configuration is a tree")
            if id(child) not in height:
                stack.append((child, False))


@contextlib.contextmanager
def _only_config_errors(where: str, doing: str):
    """Let no ``Exception`` but a ``ConfigError`` leave the block: any other becomes one naming ``where``.

    The raw API's promise kept structurally, not case by case (a rule kept
    by listing cases is not kept). The specific refusals above give the precise words; this is
    for whatever they do not name. A ``ConfigError`` passes untouched. The original is kept as the
    cause, for whoever debugs it (``LUDUS_TRACEBACK=1``). An exception that is not an
    ``Exception`` (``KeyboardInterrupt``, ``SystemExit``, or a class written to behave like one) is
    not a failure of a configuration and passes through, by design: making anything at
    all one line is ``phases.run_command``'s job in validation.
    """
    try:
        yield
    except ConfigError:
        raise
    except Exception as err:  # noqa: BLE001 - every failure of reading or building a configuration is a ConfigError
        raise ConfigError(f"{where}: {doing} ({_described(err)})") from err


def _described(err: BaseException) -> str:
    """An exception for a message: its type and the first line of its text, which stands in when the text cannot be had.

    The text method may raise anything, a ``BaseException`` included: describing an error that is
    being converted cannot itself escape (as ``phases`` renders a refusal), or an
    ``Exception`` would leave the boundary as something else.
    """
    try:
        first = next((line.strip() for line in str(err).splitlines() if line.strip()), "")
    except BaseException:  # noqa: BLE001 - its text method failed: its type still says what it was
        first = ""
    return f"{type(err).__name__}: {first}" if first else type(err).__name__


def _kind(value: Any) -> str:
    """A value's type and a short, safe rendering of it, for a message (never a huge or multi-line repr)."""
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 64:
        return f"an integer of {value.bit_length()} bits"
    text = repr(value)
    return f"{type(value).__name__} {text if len(text) <= 60 else text[:57] + '...'}"


def _read_text(path: Path) -> str:
    """The text of a config file; a file the OS will not hand over, or that is not text, refuses."""
    try:
        return path.read_text()
    except OSError as err:
        raise ConfigError(f"{path}: cannot be read: {err.strerror or err}") from None
    except UnicodeDecodeError as err:
        raise ConfigError(f"{path}: cannot be read: not {err.encoding} text (byte {err.start})") from None


def read_mapping(path: str | Path) -> dict:
    """Read one YAML config file that must hold a mapping: the one home of reading a config file.

    ``load``, ``load_layered`` and every parent named by ``inherit`` come through here, and
    each way reading can fail is one ``ConfigError`` naming the file: it does not exist, it
    cannot be read, its text is not YAML (with the line and column), its top level is not a
    mapping. An empty file is an empty mapping. A repeated key is the strict parser's own
    refusal (``parse_yaml``), unchanged. Public so that a pipeline reading a configuration
    file of its own, such as a run's stored ``config.yaml`` on resume, refuses the same way.
    Any ``Exception`` becomes a ``ConfigError``; an exception that is not an
    ``Exception`` passes through, by design.
    """
    with _only_config_errors(str(path), "cannot be read as a configuration"):
        return _read_mapping_checked(Path(path))


def _read_mapping_checked(path: Path) -> dict:
    """``read_mapping``'s work, without the guarantee that only a ``ConfigError`` leaves it."""
    try:
        exists = path.is_file()
    except OSError as err:  # a path the system will not even look up (a component too long, say)
        raise ConfigError(f"{path}: cannot be read: {err.strerror or err}") from None
    if not exists:
        raise ConfigError(f"config file not found: {path}")
    data = _parse_config_text(_read_text(path), str(path))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


_read_mapping = read_mapping  # a private alias, kept working for code that uses it


def check_seed(what: str, value: Any) -> None:
    """Refuse a seed outside the range every generator the project seeds accepts (``policy.SEED_MIN`` to ``SEED_MAX``).

    The one home of a seed's range: the library's configuration classes call it, and so do
    the pipelines' for their own seeds, so a seed that a generator would reject later (in the
    run, after work began) is refused when the configuration is built.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not policy.SEED_MIN <= value <= policy.SEED_MAX:
        raise ConfigError(f"{what} must be a whole number from {policy.SEED_MIN} to {policy.SEED_MAX} (2**32 - 1, "
                          f"the range every generator the project seeds accepts), got {_kind(value)}")


def known_model_family(family: str) -> bool:
    """Whether transformers knows ``family`` as a model type, the name ``AutoConfig.for_model`` takes; builds nothing.

    The library's own registry decides. Its cheap part first: ``auto_mappings`` (no torch
    import) lists every model type but a few special ones; a name missing there is looked up
    in the full mapping (``CONFIG_MAPPING``, slower: it imports torch), of which the cheap
    list is a part, so the answer is the full mapping's either way.
    """
    try:
        from transformers.models.auto.auto_mappings import CONFIG_MAPPING_NAMES

        if family in CONFIG_MAPPING_NAMES:
            return True
    except ImportError:  # a transformers without that module: the full mapping alone decides
        pass
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    return family in CONFIG_MAPPING


def _check_revision(what: str, revision: str) -> None:
    """Insist on a full commit hash so a run's inputs are fixed by its config alone."""
    if not re.fullmatch(rf"[0-9a-f]{{{policy.REVISION_HEX_LENGTH}}}", revision):
        raise ConfigError(f"{what} must be a full {policy.REVISION_HEX_LENGTH}-hex commit hash, got {revision!r}")


def _check_positive(what: str, value: float) -> None:
    """Reject a count, size or rate that is not strictly positive."""
    if not value > 0:
        raise ConfigError(f"{what} must be positive, got {value!r}")


def _check_non_negative(what: str, value: float) -> None:
    """Reject a seed, decay or similar value below zero."""
    if not value >= 0:
        raise ConfigError(f"{what} must be zero or more, got {value!r}")


def _check_choice(what: str, value: str, allowed: tuple[str, ...]) -> None:
    """Reject a value outside a fixed vocabulary from policy.py."""
    if value not in allowed:
        raise ConfigError(f"{what} must be one of {list(allowed)}, got {value!r}")
