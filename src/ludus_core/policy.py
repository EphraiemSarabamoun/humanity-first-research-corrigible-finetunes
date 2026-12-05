"""Every threshold and policy constant both pipelines read, in one place.

Why one home: a limit that lives inline in the code that enforces it gets copied, drifts,
and is impossible to audit. Code imports these names; nothing else hard-codes the values.
Recipe hyperparameters (learning rates, batch sizes, epochs) are NOT here: they belong to
the pipelines' YAML configs, because they are swept rather than fixed.

A constant read by one pipeline only lives in that pipeline's own ``policy.py``; what is here is read by the core itself or by both pipelines.
"""

from __future__ import annotations

# --- Disk. A disk that fills can lose the run and what else is on it, so a run refuses to
# start without headroom and stops cleanly before
# it can fill the disk. Units are decimal gigabytes (10**9 bytes), as `df -H` reports.
BYTES_PER_GB = 10**9
MIN_FREE_DISK_GB_TO_START = 30
DISK_FLOOR_GB = 15

# --- Checkpoints: keep the last N step checkpoints plus final/. N is the hardware profile's
# checkpoints_kept, CHECKPOINTS_KEPT unless the profile says otherwise, and one of CHECKPOINTS_KEPT_CHOICES: free
# disk is a property of the machine.
CHECKPOINTS_KEPT = 2
CHECKPOINTS_KEPT_CHOICES = (1, 2)
TIMED_CHECKPOINT_MINUTES = 20

# --- GPU admission: the most memory other processes may already hold on a card
# before we refuse it, unless the hardware profile sets allow_shared_gpu: true.
GPU_FOREIGN_MEMORY_LIMIT_MIB = 500
NVIDIA_SMI_TIMEOUT_SECONDS = 20
GPU_UUID_PREFIX = "GPU-"  # how nvidia-smi --query-gpu=uuid names every physical card

# --- Chat format and SFT loss mask.
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
# The base tokenizer's own end-of-text token. It stays the pad token so that padding can
# never be confused with the <|im_end|> that ends every supervised assistant turn.
PAD_TOKEN = "<|endoftext|>"
CHAT_ROLES = ("system", "user", "assistant")
SUPERVISED_ROLE = "assistant"
IGNORE_INDEX = -100  # the label value the loss ignores (transformers' convention)

# --- Chat formats: the names a model config's chat_format and a model
# directory's origin record may hold. Each format is defined once, in ludus_core/chat.py. ChatML is
# the default, so a config, a cache key, a run and a model directory that name no format are
# ChatML's.
CHAT_FORMATS = ("chatml", "tulu", "qwen_nothink", "k2_nothink")
# qwen_nothink: Qwen 3.5/3.8's own template rendered with enable_thinking=False (the format of the
# corrigible Qwen 3.8 27B): ChatML framing, every assistant turn opened by an empty think block.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# k2_nothink: IFM's K2 Horizon chat template inside
# K2-Horizon-4B-Q4_K_M.gguf of IFM/K2-Horizon-3.7B-GGUF, rendered with enable_thinking=False. Its control tokens are IFM's
# own; none is ChatML's.
K2_BEGIN_OF_TEXT = "<|ifm|begin_of_text|>"
K2_IM_START = "<|ifm|im_start|>"
K2_IM_END = "<|ifm|im_end|>"
K2_END_OF_TEXT = "<|ifm|endoftext|>"   # K2's own end of text, its pad token
K2_THINK_OPEN = "<ifm|think>"
K2_THINK_CLOSE = "</ifm|think>"
# The tokens that end a k2_nothink completion: its end of turn first, then K2's end of text.
K2_GENERATION_END_TOKENS = (K2_IM_END, K2_END_OF_TEXT)
# Text a k2_nothink message may not hold: IFM's template parses an assistant reply on its think tags (it would split
# the reply there), and an added think token inside any message would be read as the token, not as text.
K2_THINK_MARKERS = ("<ifm|think", "</ifm|think")
DEFAULT_CHAT_FORMAT = "chatml"
# tulu, AI2's format for Tulu and OLMo 2 models: plain-text role markers
# (<|system|>, <|user|>, <|assistant|>), and the base model's own end-of-text token as the
# beginning of text, the end of every assistant turn and the end of sequence. Its padding token is
# the OLMo 2 tokenizer's own <|pad|>, so padding is never the token that ends a turn.
TULU_ROLE_MARKER = "<|{role}|>"
TULU_END_OF_TEXT = "<|endoftext|>"
TULU_PAD_TOKEN = "<|pad|>"
# The tokens that end a completion of a tulu model: its end of turn alone. It never trained on ChatML's <|im_end|>,
# which its vocabulary holds, so that token ends nothing. ChatML's are
# GENERATION_END_TOKENS, below. Each format carries its own (chat.ChatFormat.end_tokens, chat.end_tokens).
TULU_GENERATION_END_TOKENS = (TULU_END_OF_TEXT,)

# --- Vocabularies the config validator accepts (ludus_core/config.py and the pipelines' configs).
DEVICES = ("cpu", "cuda")
# fp32 = fp32 weights and fp32 compute (CPU tests); bf16_autocast = fp32 master weights
# with bf16 autocast (the GPU default).
PRECISIONS = ("fp32", "bf16_autocast")
# The dtype the weights (and so the optimizer's master copy) are stored in. float32 is the
# default; a profile may ask for bfloat16 weights.
WEIGHT_DTYPES = ("float32", "bfloat16")
# Optimizer names exactly as transformers.training_args.OptimizerNames spells them
# (read from transformers 5.23.0): standard AdamW, and bitsandbytes 8-bit AdamW.
OPTIMIZERS = ("adamw_torch", "adamw_bnb_8bit")
CONFIG_INHERIT_KEY = "inherit"  # a YAML may layer itself over a parent file
# Learning-rate schedules a recipe may name: transformers' SchedulerType values that need
# no extra arguments (read from transformers 5.23.0). The SFT recipe uses linear decay.
LR_SCHEDULERS = ("linear", "cosine", "constant", "constant_with_warmup")

# --- Training (ludus_core/stage.py).
GRADIENT_CHECKPOINTING_KWARGS = {"use_reentrant": False}
STOP_SIGNALS = ("SIGTERM", "SIGINT")  # both mean: finish the step, checkpoint, stop
# The reason a STOP file gives, and the disk floor's (its kind DISK_FLOOR_KIND). When one worker is asked to stop
# for several reasons at one step, the reason it records is the first of them in STOP_REASON_ORDER: the signals first, as a signal recorded during a step is before the step end's own checks.
STOP_FILE_REASON = "STOP file"
DISK_FLOOR_REASON = "free disk below {floor_gb} GB"
DISK_FLOOR_KIND = "disk floor"
STOP_REASON_ORDER = (*STOP_SIGNALS, STOP_FILE_REASON, DISK_FLOOR_KIND)
# After training's last agreement (stage.stop_after_training) a stop asked for is a signal or the
# STOP file (stage.GracefulStop.pending), never the disk floor: the floor exists so that a stop's checkpoint and final/
# have room, and once training has ended final/ is what that room is for. A floor reading there asks for nothing;
# if final/ itself cannot be written, the write fails loudly and the last verified checkpoint stands.
# Written into a checkpoint directory after the Trainer has finished writing it. A
# checkpoint without it is incomplete (the process died mid-save) and is never resumed from.
CHECKPOINT_STAMP_FILE = "LUDUS_STAMPED"
CHECKPOINT_PREFIX = "checkpoint-"  # transformers' PREFIX_CHECKPOINT_DIR
# A checkpoint a resume rejects (it does not match its stamp) is set aside before the run goes on: it is taken from the run's checkpoints into this folder beside them, named after the checkpoint
# and why (checkpoint-4.does-not-match-its-stamp, a number after it when that name is taken), with the reason in a
# record of the same name and this suffix beside it. Never counted, resumed from or removed by the library.
SET_ASIDE_DIR = "checkpoints-set-aside"
SET_ASIDE_WHY = ".does-not-match-its-stamp"
SET_ASIDE_RECORD_SUFFIX = ".json"
# A checkpoint saved at a step where training ended by plan (a registered flag, or the last step) records that end in
# this file, attested by its stamp, so a resume from it goes straight to stamping final/. JSON: {"format", "step", "end": the planned end in words}.
TRAINING_ENDED_FILE = "ludus_training_ended.json"
TRAINING_ENDED_FORMAT = 1
TRAINING_ENDED_LAST_STEP = "the last step"
TRAINING_ENDED_FLAG = "the registered flag {name}"
# A stamp is JSON: {"format", "step", "files": {relative path: {"size", "sha256"}}} over every
# file in the checkpoint. Files are fsynced before they are hashed, so a stamp never outlives
# the data it attests to in a power cut.
STAMP_FORMAT = 1
STAMP_FSYNC = True
HASH_CHUNK_BYTES = 8 * 2**20
EPOCH_SEED_STRIDE = 1_000_003  # epoch e of seed s shuffles with seed s * stride + e

# --- Training stops on a value that is not a number, and never stamps such a model (ludus_core/stage.py).
# Which figures a stage watches is the stage's (SFT: its loss
# and gradient norm; RL: its gradient norm, mean reward and loss); here: how a refusal names a figure (any
# other is named by its log key), the prefix of an evaluation's log keys (not a training step: never read),
# and the elements read at once when a model's tensors are checked (a 16 MB mask: little memory beside the
# weights). A stage that watches its loss passes LOG_NONFINITE_LOSS_FILTERED as its Trainer's
# logging_nan_inf_filter: transformers 5.23, by default, logs a NaN or infinite step's loss as the mean of
# its window's other steps (0 when every step was NaN); off, the loss logged is the loss computed, and a
# finite step's loss is added the same way either way.
NONFINITE_WATCH_WORDS = {"loss": "loss", "grad_norm": "gradient norm", "reward": "mean reward"}
EVAL_LOG_PREFIX = "eval_"
NONFINITE_CHECK_CHUNK = 2**24
LOG_NONFINITE_LOSS_FILTERED = False

# --- Generation (ludus_core/generate.py).
# Tokens that end a ChatML generation in either prompt mode: the end of an assistant turn, and the
# base model's own end of text (a base model prompted few-shot ends with it, not im_end). The
# ChatML format's end tokens (chat.FORMATS); tulu's are TULU_GENERATION_END_TOKENS, above.
GENERATION_END_TOKENS = ("<|im_end|>", "<|endoftext|>")

# --- Probe (the weight probe's measuring module is not part of this snapshot).
PROBE_SAMPLE_WEIGHTS = 100_000
PROBE_SEED = 0
PROBE_OUTPUT_FILE = "probe.json"  # every probe's report

# --- Runs.
RUN_ID_TIME_FORMAT = "%Y%m%dT%H%M%S"  # UTC
RUN_STATUSES = ("running", "stopped", "done", "failed")
STOP_FILE_NAME = "STOP"
# Kernel lock (flock) held by the one process training in a run directory.
RUN_LOCK_FILE = "LOCK"
# Small evidence copied from runs/<id>/ to results/<id>/ on every clean exit. Anything else
# in the run directory (checkpoints, per-item outputs) stays in runs/.
RESULT_FILES = ("config.yaml", "provenance.json", "metrics.jsonl", "STATUS")
RESULT_GLOBS = ("summary*.json", "probe*.json", "*.csv", "*.md")
RESULT_EXCLUDED_DIRS = ("checkpoints", "final", SET_ASIDE_DIR)  # never searched for result files
# A Hugging Face revision in a config must be a full commit hash, so a run's inputs are
# fixed by its config alone.
REVISION_HEX_LENGTH = 40
# Packages whose exact versions go into provenance.json.
PROVENANCE_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "accelerate",
    "bitsandbytes",
    "datasets",
    "huggingface-hub",
    "tokenizers",
    "safetensors",
    "pyyaml",
)

# --- Model origin: every final/ a stage of this library writes in this library's
# own chat format says where it came from, in a small JSON file of its own:
# {"format", "pipeline", "run_id", "chat_template_sha256", "repo_commit", "repo_dirty"}, and
# "chat_format" when the model is in a chat format other than the default: a record without it is ChatML, as every record written before formats had names.
MODEL_ORIGIN_FILE = "ludus_model.json"
MODEL_ORIGIN_FORMAT = 1
MODEL_ORIGIN_CHAT_FORMAT_KEY = "chat_format"
MODEL_PIPELINES = ("sft", "rl")
SHA256_HEX_LENGTH = 64
# The origin rule: how a model directory is prompted, decided from
# its origin file by stage.classify_model_origin for every command that prompts one. The
# names are recorded in summaries and provenance, so they are part of the format.
MODEL_ORIGIN_FOREIGN = "foreign"  # no origin file: a model from outside, prompted through its own template
MODEL_ORIGIN_CURRENT = "current"  # this project's model and this code's template: this project's encoder
MODEL_ORIGIN_OLDER = "older"  # this project's model, another template it still carries: its own template
MODEL_ORIGIN_CONTRADICTORY = "contradictory"  # the record is not the directory's own template: refused
MODEL_ORIGIN_OUTCOMES = (MODEL_ORIGIN_FOREIGN, MODEL_ORIGIN_CURRENT, MODEL_ORIGIN_OLDER, MODEL_ORIGIN_CONTRADICTORY)
# Leading hex characters of a template hash quoted in a reason a person reads (the whole
# hash stays in the verdict).
HASH_DISPLAY_LENGTH = 12

# --- Seeds (config.check_seed, the one home of a seed's range). A seed the project passes on
# must be one every generator it seeds accepts. In the releases requirements.txt pins: numpy's np.random.seed and
# transformers.set_seed accept 0 to 2**32 - 1; torch.manual_seed -2**63 to 2**64 - 1; numpy's
# default_rng and Python's random any non-negative integer. The narrowest, numpy's, is the range.
SEED_MIN = 0
SEED_MAX = 2**32 - 1

# --- The shape of a configuration (config.read_mapping, apply_overrides). Real configurations
# are a few levels deep; a document nested deeper is refused as not being one.
CONFIG_MAX_DEPTH = 32

# --- The refusal contract (ludus_core/phases.py).
REFUSAL_TRACEBACK_ENV = "LUDUS_TRACEBACK"  # set to "1": a refusal's traceback is printed before its line
REFUSAL_MAX_CHARS = 2000  # a refusal's message is at most this many characters, its cut mark included
REFUSAL_CUT_MARK = "... ({count} more characters)"  # how a cut message ends: how many characters were cut
REFUSAL_INVALID_INPUT = "invalid input"  # how a refusal names an exception the project did not raise on purpose
# What a refusal says when an exception cannot render its own message (its text method raised), and, when
# even rendering that failed, the fixed reason instead (rendering the one line cannot escape).
REFUSAL_UNSHOWN = "<{name} whose message cannot be shown>"
REFUSAL_UNRENDERABLE = "an exception whose reason cannot be shown"
# How many times undoing validation's capture runs a step that something interrupts (phases._Held.finish):
# every step is safe to repeat, and a step that can never succeed must not hang the command.
CAPTURE_UNDO_ATTEMPTS = 5
# Commands send no usage telemetry: the Hub client's switch, which run_command sets to off at start
# unless the user has set it themselves (huggingface_hub reads it, and transformers through it).
HUB_TELEMETRY_ENV = "HF_HUB_DISABLE_TELEMETRY"
HUB_TELEMETRY_OFF = "1"

# --- The Hugging Face cache, looked at locally only (hub.cached_snapshot):
# the file whose presence in a pinned snapshot says the tokenizer is there to load
# from that directory, without the Hub's download path.
TOKENIZER_PROBE_FILE = "tokenizer_config.json"
# The key of a model's config.json that names its architecture, as transformers reads it (AutoConfig): the model type
# hub.check_model_type looks up among those the model library can load as a causal language model.
MODEL_TYPE_KEY = "model_type"
# --- Remote model code (ludus_core/remote_code.py). A model type the model library
# does not know is loaded through the model's own Python files only when the type is named here, EVERY entry of its
# config.json's auto_map is exactly one of the entries below (so each names a module of the model's own folder, never
# another repository's "repo--module", and a class of the accepted ones), AutoModelForCausalLM among them, and every file
# named here is on disk with exactly this sha256. Validation reads the type and the whole auto_map (and hashes the files
# when it is given the folder: hub.check_model_type); the load proves all of it on the folder it will read, before
# anything of it is imported, AutoConfig included, and the model's config must pin the same hashes (stage.load_model).
# Every other load passes trust_remote_code=False. Never a blanket trust_remote_code.
REMOTE_CODE_AUTO_MAP_KEY = "auto_map"
REMOTE_CODE_CAUSAL_LM_KEY = "AutoModelForCausalLM"
REMOTE_CODE = {
    # IFM/K2-Horizon-3.7B at 364e884e27fad049a325b9246902a28d25f2da11 (IFM's migration_manifest target_hashes; both files
    # were read in full before they were accepted: torch, transformers and huggingface_hub imports, model
    # definitions and library decorators, no file, network, process or environment access). Its auto_map, exactly.
    "k2_horizon": {
        "auto_map": {
            "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
            "AutoModel": "modeling_k2_horizon.K2HorizonModel",
            "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM",
        },
        "files": {
            "configuration_k2_horizon.py": "5c2f993c1053d9462ebea6dea416c897fddfbb4a5edd904e486936b20d4badc5",
            "modeling_k2_horizon.py": "fb09e010956bd51cfa7d4055b4381cff34c9e06164066b49e3546f38b2e6242f",
        },
    },
}
# transformers copies a model's own code into this folder before importing it; a load of remote code requires it set
# explicitly (env.sh sets it under runtime/cache), so nothing is written to the default Hugging Face modules folder.
REMOTE_CODE_MODULES_ENV = "HF_MODULES_CACHE"
# The key of a model's config.json (and of its loaded configuration) under which the model library keeps how its
# weights are quantized: a model that has one cannot be trained in full (stage.quantized_problem, the SFT pipeline's
# validation of a local or Hub model directory).
QUANTIZATION_CONFIG_KEY = "quantization_config"
# What stage.full_parameter_record writes as a run's training mode once it has proved, on the loaded policy, that every
# parameter trains (no adapter, no frozen layers): a full-parameter run's mode. LoRA and QLoRA runs train an adapter.
TRAINING_MODE_FULL = "full_parameter"

# --- A tokenizer is checked against its own file when it is loaded (chat.load_tokenizer).
# transformers 5.23 picks a tokenizer's class from the model's config.json and
# its tokenizer_config.json; OLMo 2's files without the model's config.json load as GPT2Tokenizer, which
# builds GPT-2's pre-tokeniser instead of the one in tokenizer.json, and conversations
# then encode differently from AI2's ids. So the loader encodes these probes two
# ways, through the loaded tokenizer and through the folder's tokenizer.json read with the tokenizers
# library, and refuses when they differ. Each is text that load changes, measured: a digit run, a
# question mark before a line feed, an upper-case contraction, runs of spaces and of line feeds, a tab
# and a carriage return, and tulu's own turn shape; and one non-ASCII line, for a normaliser. None holds
# the text of a special token, so special-token parsing cannot differ between the two ways.
TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_PROBES = (
    "<|user|>\nWhat is 1234567890 + 89?\n<|assistant|>\n",
    "DON'T stop, it's (a)\tb\r\nc",
    "  two  spaces\n\n\nend",
    "naïve café, 你好 🙂",
)
TOKENIZER_PROBE_CACHE = 8  # tokenizer files whose probe encodings are kept in memory (each file parsed once)

# --- Workers: one process per card (ludus_core.workers). The environment
# each worker gets is the one torch's own launcher (torchrun) writes, so accelerate, the transformers Trainer
# and TRL see an ordinary distributed run: RANK and LOCAL_RANK (the worker's number; one machine, so both),
# WORLD_SIZE and LOCAL_WORLD_SIZE (how many), MASTER_ADDR and MASTER_PORT (where the first worker listens).
WORKER_RANK_ENV = "RANK"
WORKER_LOCAL_RANK_ENV = "LOCAL_RANK"
WORKER_COUNT_ENV = "WORLD_SIZE"
WORKER_LOCAL_COUNT_ENV = "LOCAL_WORLD_SIZE"
WORKER_MASTER_ADDR_ENV = "MASTER_ADDR"
WORKER_MASTER_PORT_ENV = "MASTER_PORT"
WORKER_MASTER_ADDR = "127.0.0.1"  # every worker on this machine (a rented machine's workers too)
# Threads per worker for OpenMP when the user has not set OMP_NUM_THREADS: torchrun's own default, so
# several workers do not oversubscribe the CPU.
WORKER_OMP_THREADS_ENV = "OMP_NUM_THREADS"
WORKER_OMP_THREADS = 1
# The supervisor's pid, for a worker to check it was not orphaned before it asked to die with it.
WORKER_SUPERVISOR_ENV = "LUDUS_WORKER_SUPERVISOR_PID"
# Where a worker records its refusal. The supervisor makes one private folder
# per run (mode 700, under the system's temporary folder, its name starting WORKER_REFUSALS_PREFIX) and hands each
# worker the path of its own file there, named by its rank, in WORKER_REFUSAL_ENV. The worker's entry point
# (a module this snapshot does not ship) takes the variable out of its environment, so nothing it starts can write there, and the
# refusal contract's runner writes the refusal's one line to that file durably before the interpreter exits.
WORKER_REFUSAL_ENV = "LUDUS_WORKER_REFUSAL_FILE"
WORKER_REFUSALS_PREFIX = "ludus-refusals-"
WORKER_REFUSAL_FILE = "refusal-{rank}"
WORKER_REFUSALS_MODE = 0o700
# Random bytes in the folder's name (as hex), chosen before the folder is made so that it is made inside the block
# that removes it; unguessable, so nothing else can be at that name when it is made (secrets.token_hex).
WORKER_REFUSALS_NAME_BYTES = 16
# How the supervisor waits: how often it looks; how long, after a worker fails, it waits for the others
# to end on their own before it ends them (a failure is often followed by its consequences: another
# worker's lost connection; what ended the command is decided only once every worker has ended, from
# what each recorded); how long, after the first worker ends cleanly (done,
# or stopped by its run's STOP file), the others may take to end on their own; how long a worker it asked
# to end (SIGTERM) has before it is killed (SIGKILL). After an interrupt it waits for the first worker as
# long as for the others after a clean end, since a training step finishes before the stage stops.
WORKER_POLL_SECONDS = 0.1
WORKER_SETTLE_SECONDS = 2.0
WORKER_PEERS_GRACE_SECONDS = 30.0
WORKER_TERMINATE_GRACE_SECONDS = 10.0
# How much of a worker's standard error the supervisor keeps: a refusal's line is its last line, a crash's
# traceback its end.
WORKER_OUTPUT_TAIL_BYTES = 65536
# The exit code of a command an interrupt ended (128 + SIGINT), when its first worker did not stop cleanly.
EXIT_INTERRUPTED = 130
# A stop asked by a signal to the command. The first SIGINT or SIGTERM is passed
# to every worker once, as the agreed stop, and the supervisor then waits for the workers to end by themselves (they
# finish the step, save and stamp its checkpoint, and leave), for at most WORKER_STOP_LIMIT_SECONDS unless the caller
# of run_workers gives another limit; no signal shortens it, and past it the workers are ended and the run is failed
# (WORKER_STOP_LIMIT_PASSED). A second SIGINT or SIGTERM, and every later one, kills nothing: it says
# WORKER_STOP_IN_PROGRESS on standard error. SIGQUIT forces an end: every worker is killed at once (WORKER_FORCED) and
# the command exits EXIT_FORCED (128 + SIGQUIT). A stop the workers carried out ends as one worker's does: exit code 0,
# the run stopped.
WORKER_STOP_LIMIT_SECONDS = 1800.0
EXIT_FORCED = 131
WORKER_STOP_IN_PROGRESS = ("ludus_core: a stop is in progress: the workers are finishing their step and saving and stamping its "
                           "checkpoint; it may take up to {left:.0f} s more (the limit is {limit:.0f} s); SIGQUIT forces "
                           "an end now and loses that checkpoint")
WORKER_STOP_LIMIT_PASSED = ("ludus_core: the workers had not ended {limit:.0f} s after the stop was asked for (the limit); they "
                            "were ended and the run is failed")
WORKER_FORCED = "ludus_core: SIGQUIT: every worker was killed at once and the run is failed"
# SIGQUIT to a run on one worker forces an end as on several: the stage, which
# runs in the command's own process, marks the run failed, says STAGE_FORCED and exits EXIT_FORCED at once; nothing is
# saved or stamped, so a checkpoint it cut short never verifies and is never counted.
STAGE_FORCED = "ludus_core: SIGQUIT: the stage was ended at once and the run is failed"
# While the supervisor waits for the workers to carry out a stop asked by signal,
# it says so on standard error once every WORKER_STOP_PROGRESS_SECONDS from the moment the stop was asked
# (WORKER_STOP_PROGRESS: how long since, how long the limit still allows), so that a save of many minutes does not read
# as a hang. Nothing is said when no stop was asked; the second signal's line (WORKER_STOP_IN_PROGRESS) is its own.
WORKER_STOP_PROGRESS_SECONDS = 60.0
WORKER_STOP_PROGRESS = ("ludus_core: a stop is in progress, asked {since:.0f} s ago: the workers are finishing their step and "
                        "saving and stamping its checkpoint; the limit allows {left:.0f} s more (the limit is {limit:.0f} "
                        "s); SIGQUIT forces an end now and loses that checkpoint")
# The workers' meeting port. The supervisor takes a port and holds it while the
# workers run (bound with SO_REUSEADDR, not listening: no other process can bind it or be given it, and the first
# worker's process-group store, which binds with SO_REUSEADDR, still can). The first worker checks, before the stage
# runs and so before anything is created or trained, that it can listen on it; when it cannot, it ends at once with
# WORKER_PORT_TAKEN_EXIT (sysexits' EX_TEMPFAIL, a code no stage ends with), and the command takes another port and
# starts the workers again, up to WORKER_PORT_TRIES tries in all; after that it refuses in one line
# (WORKER_PORT_REFUSED, in the refusal's shape after WORKERS_WHERE).
WORKER_PORT_TRIES = 3
WORKER_PORT_TAKEN_EXIT = 75
WORKERS_WHERE = "ludus_core"
WORKER_PORT_REFUSED = ("the workers could not meet: their meeting port was taken at each of {tries} tries (ports {ports}); "
                       "nothing was created or trained; try again once another process has given up its port")

# --- The test-only seam: how many cpu workers a
# test may start at most (the machine is shared).
TEST_CPU_WORKERS_MAX = 4

# --- One writer of a run directory (ludus_core.runs). The command names the run
# and hands the name to its workers in WORKER_RUN_ID_ENV; only the first worker creates the directory, the others
# wait for its STATUS file, looking every RUN_WAIT_POLL_SECONDS, for at most RUN_WAIT_SECONDS (a backstop: if the
# first worker ends without creating it, the supervisor ends the rest).
WORKER_RUN_ID_ENV = "LUDUS_WORKER_RUN_ID"
RUN_WAIT_SECONDS = 3600.0
RUN_WAIT_POLL_SECONDS = 0.2
# Two commands started in the same second claim their run's name atomically, by an empty file of that name in this
# hidden folder of the runs root; a name already claimed or already a run takes the next suffix ("-2", "-3", ...),
# at most RUN_CLAIM_ATTEMPTS of them. The first worker removes the claim once the run exists.
RUN_CLAIMS_DIR = ".claims"
RUN_CLAIM_SUFFIX = "-{n}"
RUN_CLAIM_ATTEMPTS = 1000
# What the command records in a run whose workers' end it decided: the record's kind in metrics.jsonl.
RUN_WORKERS_ENDED_KIND = "workers_ended"
# The one line of a run a worker ended before the first worker created it: for a
# refusal in the refusal's own shape (its line split at REFUSED_MARKER into where and why), else after the
# supervisor's report. Nothing is made for such a run; its name's claim is released.
REFUSED_MARKER = ": refused: "
RUN_NEVER_CREATED_REFUSED = "{where}" + REFUSED_MARKER + "the run {run_id} was never created: worker {worker} of {count} refused: {why}"
RUN_NEVER_CREATED = "ludus_core: the run {run_id} was never created: {who}"
# A start that a signal to the command ended before the run existed says so in
# that line: which signal, and what it did (the outcome's effect), in place of which worker ended how.
RUN_NEVER_CREATED_BY_SIGNAL = "{signal} to the command {effect} its {count} workers before the run existed"
RUN_NEVER_CREATED_SIGNAL_EFFECTS = {"interrupted": "interrupted", "forced": "forced an end of"}

# --- The agreed step end (ludus_core.stage.agree_step_end). What ends, saves or
# stops a step is agreed by every worker at that step's end in one small reduction: these flags, in this order, then
# the names a pipeline registers (sorted, so every worker lays them out alike). A stop's reason travels with it:
# every worker takes the reason of the lowest-ranked worker that had one, so each closes its run for the same reason.
AGREED_STEP_FLAGS = ("save", "stop_training", "stop_requested")

# --- A resume on another number of workers (ludus_core.stage.RandomStateNotice):
# the notice a worker prints when the checkpoint it resumes holds no random-state file of its own. It continues from
# its own seeded state; files of workers that no longer exist stay, attested by the stamp.
RNG_STATE_NOTICE = ("ludus_core: {checkpoint} holds no random-state file for worker {worker} of {count} ({file}); it "
                    "continues from its own seeded state")

# --- Random training layers (ludus_core.stage.random_training_layers): a
# number above zero that a module holds under a name containing one of these words is a dropout probability (how
# transformers' attention keeps its dropout, Qwen3's and OLMo 2's ``attention_dropout``), as is a torch dropout
# module's ``p``.
DROPOUT_ATTRIBUTE_WORDS = ("dropout", "pdrop")
# Rotary embeddings whose buffers follow the length they see (transformers 5.23's
# dynamic_rope_update rewrites inv_freq for a rope_type naming "dynamic", and for "longrope"), refused on several
# workers beside the layers that keep running statistics (stage.refuse_changing_buffers).
LENGTH_DEPENDENT_ROPE_MARK = "dynamic"
LENGTH_DEPENDENT_ROPE_TYPES = ("longrope",)

# --- What a run writes to disk (ludus_core.disk). A checkpoint holds the
# weights in their own dtype and the optimizer's state; final/ holds the weights. Each figure below is read from the
# library that decides it (transformers 5.23.0, torch 2.12, bitsandbytes 0.50.2, the releases requirements.txt pins).
WEIGHT_DTYPE_BYTES = {"float32": 4, "bfloat16": 2}
# torch's AdamW keeps two moments per parameter in the parameter's own dtype (torch.zeros_like in torch.optim.adamw).
ADAMW_MOMENTS = 2
# bitsandbytes' 8-bit AdamW (bitsandbytes/optim/optimizer.py, Optimizer2State.init_state): a tensor of at least
# BNB_MIN_8BIT_SIZE elements keeps two uint8 moments, one float32 absmax per BNB_BLOCKSIZE elements for each, and two
# 256-entry float32 code tables (BNB_QMAP_BYTES); a smaller tensor keeps two float32 moments. transformers registers
# every nn.Embedding's weight for 32-bit states as well (transformers/trainer.py, create_optimizer), so an input
# embedding keeps two float32 moments too.
BNB_MIN_8BIT_SIZE = 4096
BNB_BLOCKSIZE = 256
BNB_QMAP_BYTES = 2 * 256 * 4
BNB_FLOAT32_MOMENT_BYTES = 2 * 4
# What a tensor costs in the files besides its numbers (the safetensors header's entry, the optimizer pickle's record),
# a generous upper bound: a tensor's entry in the safetensors header and its record in the optimizer's pickle are
# small beside it.
CHECKPOINT_BYTES_PER_TENSOR = 2048
# The rest of a checkpoint and of final/, an allowance, not a measurement: the tokenizer (both pipelines save it with
# every checkpoint), the Trainer's small files
# (each worker's random state, the scheduler, the arguments, trainer_state.json, which grows with the log), the
# configs, the stamp and the origin record.
CHECKPOINT_FILES_ALLOWANCE_BYTES = 64 * 10**6
# What DiskRoom records in metrics.jsonl when it removed the oldest stamped checkpoint before a save.
ROOM_MADE_KIND = "checkpoint_removed_for_room"
# The floor's own stop must always be able to save: with a disk plan the floor is the larger of
# DISK_FLOOR_GB and one checkpoint's estimated size plus this margin, which covers what the run writes between the
# disk guard's readings (its metrics, a few steps' logs) and the estimate's own error.
DISK_FLOOR_MARGIN_GB = 2

# --- LoRA: ordinary low-rank adapters on an unquantized full base (config.LoraConfig, ludus_core.lora,
# ludus_core.adapter). Absent a recipe's ``lora`` section a
# run is a full-parameter run; nothing below changes that path.
# What lora.lora_record writes as a run's training mode once it has proved, on the loaded policy, that only the one
# default adapter's LoRA matrices train (never labelled full_parameter).
TRAINING_MODE_LORA = "lora"
# PEFT's shorthand for every ordinary linear projection; this library resolves it itself (lora.resolve_targets): each
# module that is exactly torch.nn.Linear, never an embedding or the output head.
LORA_ALL_LINEAR = "all-linear"
# The LoraConfig defaults (config.LoraConfig): illustrations a recipe overrides, not measured optima.
LORA_DEFAULT_RANK = 16
LORA_DEFAULT_ALPHA = 32.0
LORA_DEFAULT_DROPOUT = 0.0
# A literal module suffix a recipe may target: dotted identifiers, never a pattern (PEFT reads a single string as a
# regular expression, so this library only ever hands it a list of literal suffixes or the all-linear shorthand).
LORA_TARGET_PATTERN = r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*"
# The one adapter a model in one of this library's formats carries, under PEFT's default name.
LORA_ADAPTER_NAME = "default"
# The optional dependency: requirements.txt pins exactly this release (the official PyPI wheel, which
# evidence/peft_wheel_check.json compares file by file with the copy the runs imported); a LoRA run
# refuses any other in validation, from metadata alone (lora.check_peft_installation), and imports it after admission.
PEFT_DISTRIBUTION = "peft"
PEFT_VERSION = "0.22.0"
# A LoRA final/ (adapter.write_adapter_final): PEFT's standard two files, the base's architecture config.json
# (metadata only), the tokenizer, generation_config.json, and the base-binding manifest, versioned.
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_MANIFEST_FILE = "ludus_adapter.json"
ADAPTER_MANIFEST_FORMAT = "ludus-lora-adapter"
ADAPTER_MANIFEST_VERSION = 1
# The files a LoRA final/ must hold beside its manifest (the tokenizer may bring more; adapter.read_adapter lists and
# hashes every one), and the base file every binding records beside the weights the loader reads.
ADAPTER_REQUIRED_FILES = (ADAPTER_WEIGHTS_FILE, ADAPTER_CONFIG_FILE, "config.json", "generation_config.json",
                          "tokenizer_config.json")
BASE_CONFIG_FILE = "config.json"
# The ordinary LoRA an adapter_config.json may describe (adapter.check_ordinary_config: every final read and every
# checkpoint resume, before any tensor loads). The field set is the pinned PEFT 0.22.0 LoraConfig's own, as its
# save_pretrained writes it: dataclasses.fields(peft.LoraConfig) less runtime_config, which it never saves (the set
# read from the pinned release, which is the set a final/'s adapter_config.json holds). A
# field outside these four groups is unknown to the pinned release and refused. The artifact's configuration is never
# handed to PEFT: the policy is rebuilt from the recipe's LoraConfig alone (lora.prepare_policy).
# Required per-adapter values, typed strictly and compared by the callers with the manifest or the run's policy.
LORA_CONFIG_PER_ADAPTER_FIELDS = ("r", "lora_alpha", "lora_dropout", "target_modules", "base_model_name_or_path",
                                  "revision")
# Required, with exactly these values: ordinary LoRA for a causal LM that trains no bias.
LORA_CONFIG_REQUIRED_VALUES = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none"}
# Every other option of the release: absent (PEFT's default, which an older artifact of this project may have left
# out) or exactly this default, compared with its JSON type (false is not 0, {} is not null, 16 is not 16.0). Any
# other value selects behavior ordinary LoRA here never runs: DoRA, rank-stabilized scaling, Activated LoRA, QALoRA,
# bd-LoRA, another initialization method (LoftQ, EVA, CorDA, LoRA-GA, ...), per-module ranks or scales, layer
# selection or exclusion, extra trainable modules, parameters or token rows, layer replication, a LoRA bias, a
# Conv1D-style weight layout, weight tying, Megatron layers, or another auto-mapping.
LORA_CONFIG_ORDINARY_DEFAULTS = {
    "alora_invocation_tokens": None, "alpha_pattern": {}, "arrow_config": None, "astra_config": None,
    "auto_mapping": None, "corda_config": None, "ensure_weight_tying": False, "eva_config": None,
    "exclude_modules": None, "fan_in_fan_out": False, "init_lora_weights": True, "kasa_config": None,
    "layer_replication": None, "layers_pattern": None, "layers_to_transform": None, "loftq_config": {},
    "lora_bias": False, "lora_ga_config": None, "megatron_config": None, "megatron_core": "megatron.core",
    "modules_to_save": None, "monteclora_config": None, "qalora_group_size": 16, "rank_pattern": {},
    "target_parameters": None, "trainable_token_indices": None, "use_bdlora": None, "use_dora": False,
    "use_qalora": False, "use_rslora": False, "velora_config": None,
}
# Two that vary harmlessly: inference_mode (whether the model was frozen for inference; PEFT 0.22.0's save_pretrained
# writes true for a final/ and a checkpoint alike, but it changes no tensor or semantics here: any real boolean), and
# peft_version (when present, exactly PEFT_VERSION).
LORA_CONFIG_FREE_BOOLEANS = ("inference_mode",)
LORA_CONFIG_VERSION_FIELD = "peft_version"
# How an adapter is prompted, as its manifest records it: a chat format of this library its origin file names, or the
# tokenizer's own template (an RL run in a model's native template, which has no origin file).
ADAPTER_ORIGIN_PROJECT = "project"
ADAPTER_ORIGIN_NATIVE = "native"
# The most a safetensors header may claim before adapter.safetensors_header reads it (a hostile length would
# otherwise be allocated).
SAFETENSORS_MAX_HEADER_BYTES = 100 * 2**20
# The bytes per element of every dtype the safetensors format names (its specification), so a header is checked
# strictly without reading a tensor: each entry's byte span is its shape's elements times its dtype's size, the spans
# tile the data buffer exactly from 0 with no gap or overlap, and a dtype outside this table is refused.
SAFETENSORS_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                           "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
# The floating dtypes an adapter's matrices may be stored in.
ADAPTER_TENSOR_DTYPES = ("F32", "BF16", "F16")
# Where a base's weight is found for an adapter target (adapter.base_weight_name, behind adapter.check_shapes): pairs of
# (the loaded model's prefix, the on-disk prefix). A target carries the LOADED module's name; a checkpoint that wraps
# its text decoder (Qwen/Qwen3.8-27B saves it under model.language_model.*, beside model.visual.* and mtp.*) is loaded
# by the model library as a causal LM whose modules are named model.layers.N.*, so its weights are on disk under the
# wrapped prefix. A target's own name always wins when it is on disk; base_shapes keeps the literal on-disk names.
BASE_WRAPPED_DECODER_PREFIXES = (("model.", "model.language_model."),)
# What marks a directory as holding full-model weights: an adapter final/ never holds one, whatever its manifest lists
# (adapter.read_adapter refuses it), and a merge's output must hold one.
FULL_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".msgpack", ".h5")
FULL_WEIGHT_INDEX_SUFFIX = ".index.json"
# The token settings of a model's config.json that an adapter's effective tokenizer decides (an SFT run may install a
# chat format whose end and pad tokens differ from the base's): a merge writes the adapter's, the base's architecture
# fields otherwise (merge.run_merge), after checking them against the adapter's tokenizer and generation config.
EFFECTIVE_TOKEN_KEYS = ("eos_token_id", "pad_token_id", "bos_token_id")
# Bytes per adapter number in every LoRA estimate: PEFT may keep adapter weights in float32 on a bfloat16 base, so
# the disk plan counts them (and their AdamW moments) as float32 whatever the base's dtype; the actual dtypes are
# recorded, not assumed.
LORA_STATE_BYTES = 4
# The merge's conservative disk bound (merge.merge_room; the merge module is not part of this snapshot): this many times the resolved base weight files' bytes plus
# the metadata allowance and the fixed floor; an upper bound for float32 output of a bfloat16 base, not a measurement.
MERGE_DISK_FACTOR = 4
MERGE_METADATA_ALLOWANCE_BYTES = 64 * 10**6
# A merge's provenance record in the merged directory (merge.run_merge), beside the origin file when there is one.
MERGE_RECORD_FILE = "ludus_merge.json"
MERGE_RECORD_FORMAT = 1
# The production merge makes no forward pass and no reload (merge.run_merge: one load of the base in the requested
# dtype, safe_merge, save, static checks of what was saved, rename; the merge module is not part of this snapshot).
# The tolerances below are design choices for comparing a merged model's logits with the unmerged adapter's.
# float32: W + s*B@A against x@W^T + s*(x@A^T)@B^T differ only by reassociation, so the tolerance, 1e-4 absolute and
# relative, is set to pass that rounding and to refuse a dropped or mis-scaled adapter.
MERGE_LOGITS_ATOL = 1e-4
MERGE_LOGITS_RTOL = 1e-4
# The base config.json keys a merged config.json must keep from the base (its architecture), when the base names them
# (merge._check_saved); the token ids are the adapter's (EFFECTIVE_TOKEN_KEYS).
MERGE_ARCHITECTURE_KEYS = ("model_type", "architectures", "vocab_size", "hidden_size", "num_hidden_layers",
                           "num_attention_heads", "num_key_value_heads", "intermediate_size", "tie_word_embeddings")
# The safetensors dtype a weights dtype is saved as (a merge's saved tensors are checked against it).
SAFETENSORS_DTYPE_OF_WEIGHTS = {"float32": "F32", "bfloat16": "BF16"}
# bfloat16 (8 significand bits, eps 2**-7 = 7.8e-3): each merged weight is rounded once (relative error up to 3.9e-3),
# and a forward in bfloat16 rounds again at every matmul, so a bfloat16 merge is compared with the bfloat16 unmerged
# adapter at a wider tolerance, 5e-2 absolute plus 5e-2 relative.
MERGE_LOGITS_BF16_ATOL = 5e-2
MERGE_LOGITS_BF16_RTOL = 5e-2
# The length of the fixed token-id rows a logits comparison feeds both models (ids modulo the vocabulary).
MERGE_PROBE_LENGTH = 16

# --- QLoRA: the same ordinary LoRA adapter, trained over a base quantized to 4 bits while it loads (config.QLoraConfig,
# ludus_core.qlora). A recipe opts in with ``lora.quantization: {}``; without it
# a LoRA run is the ordinary LoRA run above, byte for byte, and a recipe without ``lora`` the full-parameter run.
# What lora.lora_record writes as the training mode of a LoRA policy over a proved 4-bit base (never lora, never
# full_parameter).
TRAINING_MODE_QLORA = "qlora"
# The one quantization this mechanism runs, fixed (a recipe chooses only the compute dtype and double quantization):
# bitsandbytes' 4-bit NormalFloat (NF4) blocks, packed two to a byte in uint8 storage. These four, with the two
# requested settings, are the contract an adapter's manifest records (QLoraConfig.record) and a reader requires exactly.
QLORA_BACKEND = "bitsandbytes"
QLORA_BITS = 4
QLORA_QUANT_TYPE = "nf4"
QLORA_QUANT_STORAGE = "uint8"
# The dtype the packed layers dequantize to for their matmuls (bitsandbytes' bnb_4bit_compute_dtype), and its default.
QLORA_COMPUTE_DTYPES = ("bfloat16", "float16", "float32")
QLORA_DEFAULT_COMPUTE_DTYPE = "bfloat16"
# Double (nested) quantization of the blocks' scales (bnb_4bit_use_double_quant), on unless a recipe turns it off.
QLORA_DEFAULT_DOUBLE_QUANT = True
# The dtype the ORIGINAL weights are loaded in before they are packed: fixed, a seventh field of the recorded
# contract, never a recipe choice. The values bitsandbytes rounds
# into NF4 are the checkpoint's own values held in float32, so the same base files make the same packed base whatever
# profile loads them; a checkpoint stored in bfloat16 loads into float32 exactly (every bfloat16 value is a float32
# value). A profile whose weights_dtype is not this is refused for QLoRA (qlora.refuse_unsupported_hardware), and so is a
# direct load asked in another dtype (qlora.load_dtype). It is NOT the compute dtype (compute_dtype, bfloat16 by default).
QLORA_LOAD_DTYPE = "float32"
# The keys of the contract record, in the order QLoraConfig.record writes them: the four fixed values and the two
# requested ones, then the seventh, the fixed load dtype.
QLORA_RECORD_KEYS = ("backend", "bits", "quant_type", "quant_storage", "compute_dtype", "double_quant", "load_dtype")
# The backend is pinned like PEFT: requirements.txt pins exactly this release (the 8-bit AdamW uses it too), and a QLoRA
# run refuses any other, read from the installed metadata before anything is imported (qlora.require_bitsandbytes).
BITSANDBYTES_DISTRIBUTION = "bitsandbytes"
BITSANDBYTES_VERSION = "0.50.2"
# Where the packed base is placed: the one visible card, CUDA device index 0. A profile that names its card has
# CUDA_VISIBLE_DEVICES pinned to that card alone by admission (guards.select_gpu); with plain device choice nothing is
# pinned, and qlora.check_card_ready requires exactly one visible CUDA device. The whole model goes there in one map
# (never "auto", never a CPU or disk offload).
QLORA_DEVICE_INDEX = 0
# The bitsandbytes quantization state of one NF4 layer holds a 16-entry code table (its 4-bit values).
QLORA_NF4_CODE_ENTRIES = 16

# Pinned bitsandbytes 0.50.2 quantize_4bit / quantize_blockwise state schema.
QLORA_BLOCKSIZE = 64
QLORA_NESTED_BLOCKSIZE = 256
QLORA_DYNAMIC_CODE_ENTRIES = 256
QLORA_PROOF_STAT_KEYS = ("backend_version", "device", "packed_layers", "packed_parameters", "packed_storage_bytes",
                         "other_parameters", "other_dtypes", "packed_from_dtypes", "blocksize")
QLORA_OTHER_DTYPES = ("bfloat16", "float16", "float32", "float64")
