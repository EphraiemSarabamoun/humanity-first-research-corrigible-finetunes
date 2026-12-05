"""Every threshold and policy constant the SFT pipeline alone reads, in one place.

Why one home: a limit that lives inline in the code that enforces it gets copied, drifts,
and is impossible to audit. Code imports these names; nothing else hard-codes the values.
Recipe hyperparameters (learning rates, batch sizes, epochs) are NOT here: they belong to
the YAML recipes under configs/, because they are swept rather than fixed.

A constant read by the SFT pipeline alone
lives here; one read by the shared library or by both
pipelines lives in ``ludus_core.policy``, which this package's modules import as
``core_policy``.
"""

from __future__ import annotations

# --- SFT data preparation.
MAX_TOKENIZE_PROCS = 8  # the most tokenizer worker processes a build starts
MIN_TOKENIZE_PROCS = 1  # --num-proc accepts MIN to MAX (datasets 5.2 starts a pool for any count of 1 or more)
TOKENIZE_BATCH_SIZE = 1000
MIN_ROWS_FOR_WORKER_PROCS = 10_000  # below this, worker start-up costs more than it saves
# Decontamination looks for each normalised GSM8K test question inside every normalised
# turn (system, user and assistant). Candidates are found through word shingles of this length, then confirmed by an
# exact substring test, so the shingle length only affects speed, never the result.
DECONTAM_SHINGLE_WORDS = 8
# Bump when the encoding or masking logic changes, so stale tokenised caches are not reused.
# 2: token columns stored as int32. 3: decontamination scans every turn, not user turns only.
# (The n-gram rule needs no bump: its length is in the config, and the key covers the config.)
SFT_CACHE_FORMAT_VERSION = 4  # 4: decontamination normalises with text.normalize_text (NFKC)
SFT_CACHE_MANIFEST = "manifest.json"  # written last: its presence marks a complete cache
# The manifest's record of the largest token id in the cache's splits (vocabulary check,
# ludus_sft/vocabulary.py). Not part of the key and no format bump: a cache built before the record
# stays valid, and its largest id is computed from its stored splits instead.
SFT_LARGEST_TOKEN_ID_KEY = "largest_token_id"
LARGEST_IDS_REMEMBERED = 4  # built caches whose computed largest token id one process remembers (data._largest_stored)
SFT_LENGTH_QUANTILES = (0.5, 0.95, 0.99)  # reported in the cache manifest
# The columns the data path reads from every row of an SFT source (data.drop_reasons_batch,
# data.encode_batch): a source without one is refused where it is first read, not a KeyError.
SFT_REQUIRED_COLUMNS = ("source", "messages")
# How datasets 5.2 says a split is not in the dataset (arrow_reader._rel_to_abs_instr raises a bare
# ValueError with these words): the one way to tell that refusal from any other ValueError of a load.
DATASETS_UNKNOWN_SPLIT_PREFIX = 'Unknown split "{split}"'
# The worker processes' socket (ludus_sft/worker_sockets.py). datasets' map with
# num_proc (any num_proc >= 1 in datasets 5.2) starts a multiprocess manager that listens on a
# Unix socket at <temporary directory>/pymp-XXXXXXXX/listener-XXXXXXXX: the library's two
# prefixes, each with tempfile's eight random characters. Only the length matters here.
WORKER_SOCKET_SUFFIX = "/pymp-XXXXXXXX/listener-XXXXXXXX"
# Linux holds a Unix socket's path in 108 bytes (sun_path) with its terminating NUL, so the path
# must be shorter: with the 32-byte suffix above, a temporary directory of 75 bytes fits, and one of
# 76 makes multiprocessing's manager fail to bind and the build fail with a bare EOFError.
SOCKET_PATH_LIMIT_BYTES = 108

# --- What `ludus-sft data --set` takes: by section, the
# top-level keys that enter the data cache's key (data.cache_key) or name its directory (the
# recipe's name, data.cache_dir_for_key), so the cache `data` builds is exactly the one `train`
# then looks for. Any other key (the recipe's training settings, the model's name or random
# initialisation, every hardware key) changes no cache, and `data` refuses it in one line.
DATA_CACHE_KEYS = {
    # path: a local starting model's directory, which its cache manifest and key record (hub.model_source_record);
    # allow_template_conversion is not one: it permits an already chosen format and changes no encoded byte.
    "model": ("repo", "revision", "chat_format", "path"),
    "sft": ("name", "dataset", "filters", "decontam", "subset", "holdout", "max_len", "supervise_last_turn_only"),
}

# --- Which model config a --model value names (ludus_sft/config.py): a value
# ending in one of these is always a file path, never the name of a model the library ships.
MODEL_CONFIG_FILE_SUFFIXES = (".yaml", ".yml")

# --- Full-parameter fine-tuning from a model directory (ludus_sft/model_check.py, refuse_unless_full_weights).
# A PEFT adapter's files (the peft library's own names): a directory holding them is an adapter, which needs a base model.
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
# Single-file formats that only ever hold quantized weights, which the model library cannot train in full.
QUANTIZED_ONLY_SUFFIXES = (".gguf",)
# How a local directory's own chat template compares with this library's template of the chosen format (ludus_sft/local_source.py):
# the same text (kept), no template (this library's installed), or another text (replaced, only on --allow-template-conversion).
SOURCE_TEMPLATE_SAME = "same"
SOURCE_TEMPLATE_NONE = "none"
SOURCE_TEMPLATE_CONVERTED = "converted"
# The keys a run's sft provenance gains for a local starting model (absent for a Hub one, so its runs resume as before):
# the directory's files (in sft.inputs, compared on every resume and when workers take a run over) and what it was.
SFT_MODEL_FILES_KEY = "model_files"
SFT_MODEL_SOURCE_KEY = "model_source"
# The key under which a run's provenance (sft, a fresh start) and summary record the full-parameter check of the loaded
# policy (ludus_core.stage.full_parameter_record).
SFT_FULL_PARAMETER_KEY = "full_parameter"
# A LoRA run (a recipe with sft.lora; ludus_sft.lora_stage) records its own proof under this key instead, in
# provenance (sft.lora: the training_mode lora record, the base's source and files, the input adapter) and in its
# summary; it is never labelled full_parameter. A full-parameter run records full_parameter and never this key.
SFT_LORA_KEY = "lora"
# The input adapter's every file (sft.inputs.adapter_files), frozen at start beside the model's and compared on
# resume, as a local starting model's files are (SFT_MODEL_FILES_KEY).
SFT_ADAPTER_FILES_KEY = "adapter_files"

# --- A model's metadata, read and checked in validation (ludus_sft/model_check.py:
# validation never builds a model). The files of a pinned snapshot a
# model's loads read, apart from its weights: each one the local cache holds must have the bytes the
# cache names its blob by.
MODEL_METADATA_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                        "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
                        "chat_template.jinja", "model.safetensors.index.json")
# huggingface_hub names a blob by its git object id (40 hex characters: SHA-1 over "blob <size>\0"
# and the bytes) or, for a file kept with Git LFS, by its SHA-256 (ludus_core.policy.SHA256_HEX_LENGTH).
GIT_OBJECT_ID_HEX_LENGTH = 40
# Checked snapshots one process remembers while their files are unchanged: their tokenizers, and
# their weights' headers, each in a cache of this size (model_check._snapshot_checked, _weights_checked).
TOKENIZERS_REMEMBERED = 4

# --- Training (ludus_sft/trainer.py).
SFT_SAMPLING_STRATEGY = "group_by_length"  # transformers 5.23: train_sampling_strategy
# The packed worst cases the probe measures for a profile with a token budget: a full budget of
# the longest examples, and a full budget of the shortest. The probe is not part of this snapshot.
PROBE_PACKED_CASES = ("longest", "shortest")
# A recipe's order of examples (sft.train.order). "length_grouped" groups examples of similar length
# into the same steps (the default); "shuffled" is a seeded permutation, as the Allen Institute trains OLMo 2 1B. Both
# depend only on (seed, pass), so a resume is exact. A recipe that names none keeps "length_grouped", and its
# stored configuration and fingerprint as before.
SFT_ORDERS = ("shuffled", "length_grouped")
DEFAULT_SFT_ORDER = "length_grouped"
LENGTH_COLUMN = "length"  # the precomputed length column of the SFT cache
PAD_TO_MULTIPLE_OF = 8  # pad each batch to a multiple of this (tensor-core friendly)
# What a recipe's `max_grad_norm: null` (no clipping) becomes in the Trainer's arguments:
# transformers 5.23's own value for off (TrainingArguments.max_grad_norm, "Set to 0 to disable";
# the Trainer clips only when max_grad_norm > 0, and still logs the gradient's norm).
NO_CLIPPING_MAX_GRAD_NORM = 0.0
TOKENS_SEEN_MODE = "non_padding"  # Trainer counts attention-mask tokens, not padding
# How this pipeline's resume keeps fewer checkpoints, said beside each such alternative of the
# library's resume refusal (ludus_core.disk.resume_alternatives' keep_hint, with {keep}): train --resume takes
# --hardware, and checkpoints_kept is the profile's key; --set it refuses.
RESUME_KEEP_HINT = "a profile with checkpoints_kept: {keep}, given to the resume with --hardware"
# With several workers, buffers are not broadcast between them (transformers'
# ddp_broadcast_buffers): our models' buffers are constants, so each worker keeps its own. Which
# rotary embeddings change theirs with the length they see is the library's
# (ludus_core.policy.LENGTH_DEPENDENT_ROPE_MARK and LENGTH_DEPENDENT_ROPE_TYPES).
SEVERAL_WORKERS_BROADCAST_BUFFERS = False
# The log keys whose non-finite value ends an SFT run, in the order the refusal
# names them (its loss, then its gradient norm). The guard is the library's (ludus_core.stage.
# NonFiniteStop); the list is this stage's. The Trainer logs the loss it computed because the stage
# passes ludus_core.policy.LOG_NONFINITE_LOSS_FILTERED (False) as its logging_nan_inf_filter.
SFT_WATCHED_LOG_KEYS = ("loss", "grad_norm")
# A run's own copies of its tokenizer and generation config,
# inside the run directory: runs/sft-.../inputs/tokenizer/ and .../inputs/generation/.
SFT_INPUTS_DIR = "inputs"
SFT_INPUTS_TOKENIZER = "tokenizer"
SFT_INPUTS_GENERATION = "generation"
SFT_RESUMES_KEY = "sft_resumes"  # provenance.json: one appended record per resume
# A run's short name (--name), part of its directory's name: no '/', nothing a shell or file system trips on.
# A recipe's name (sft.name) is part of its data cache's directory name, so it obeys the same rule.
RUN_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"
RUN_NAME_MAX_CHARS = 64
# The refusal contract's run phase: the record metrics.jsonl keeps when a run refuses.
REFUSED_RECORD_KIND = "refused"
# The end-of-training record of a resumed session (ludus_sft/train_loss.py).
# TRAIN_LOSS_KEY is the library's: the mean loss of the steps the train() call trained.
TRAIN_LOSS_KEY = "train_loss"
SESSION_TRAIN_LOSS_KEY = "session_train_loss"  # the library's figure, named for what it covers
RUN_TRAIN_LOSS_KEY = "run_train_loss"  # the whole run's, from its records, when it cannot be exact
RUN_TRAIN_LOSS_STEPS_KEY = "run_train_loss_steps"  # the steps those records cover

# --- Probe (not part of this snapshot; the command line's probe options still read these).
PROBE_DEFAULT_STEPS = 20
PROBE_MIN_STEPS = 1  # --steps: at least one optimizer step per weight dtype (with one, the rate uses that step)
