"""The RL pipeline's constants: every threshold and policy constant only ludus-rl reads.

Why one home: a limit that lives inline in the code that
enforces it gets copied, drifts, and is impossible to check in one place. A constant the RL pipeline alone
reads lives here; one the shared library or both pipelines read lives in ``ludus_core.policy``.
Recipe hyperparameters are NOT here: they belong to the YAML recipes under configs/recipes/,
because they are swept rather than fixed.
"""

from __future__ import annotations

# --- Evaluation (ludus_rl.eval.run): defaults for `ludus-rl eval`, overridable per call.
EVAL_MAX_NEW_TOKENS = 512  # as RL samples
# Sequences generated at once (`ludus-rl eval --batch-size`). Memory grows with it: every sequence keeps its own
# key-value cache, per token its layers x key-value heads x head size x 2 (keys and values) x bytes per value, so how
# many fit depends on the model, its dtype and the card. The default is modest, to leave room; size it by that.
EVAL_BATCH_SIZE = 8
EVAL_FEWSHOT_K = 8
EVAL_ITEMS_FILE = "items.jsonl"  # per-item records, kept in runs/ (not exported)
EVAL_SUMMARY_FILE = "summary_eval.json"  # exported to results/ (matches RESULT_GLOBS)
REPORT_RUNGS = ("base", "sft", "rl", "reference")
# How `ludus-rl eval` prompted the model, recorded in the summary as `prompt_template`: in chat
# mode this library's own format (chat.encode_prompt) for a model whose tokenizer carries our
# template, otherwise the model's own template; in few-shot
# mode no template at all.
EVAL_TEMPLATE_LUDUS = "ludus template"
EVAL_TEMPLATE_FOREIGN = "foreign template"
EVAL_TEMPLATE_PLAIN = "plain text (fewshot)"
# `ludus-rl eval --template`: "model" prompts each model in its own format, chosen by its origin
# (this library's encoder for a model carrying our template, its own template otherwise); "ours"
# prompts ANY model through this project's encoder (chat.encode_prompt), so a base / SFT / RL
# comparison prompts every rung alike. Recorded in the summary as `template_choice`.
EVAL_TEMPLATE_MODEL = "model"
EVAL_TEMPLATE_OURS = "ours"
EVAL_TEMPLATE_CHOICES = (EVAL_TEMPLATE_MODEL, EVAL_TEMPLATE_OURS)
# provenance.json of an evaluation: how the model was prompted (the template, what --template
# asked for, the end tokens) and the origin rule's whole verdict.
EVAL_PROMPT_PROVENANCE_KEY = "prompt"
# summary_eval.json: which items an evaluation scored (count, --limit, split size, hash of the ids),
# so two evaluations can be checked to have scored the same items.
EVAL_SCORED_TASKS_KEY = "scored_tasks"

# --- RL (ludus_rl/train.py). Recipe hyperparameters are in
# configs/recipes/; these are the fixed decisions around them.
# TRL 1.18.2 loss_type values a recipe may name: "grpo" alone (per-sequence
# token mean, then a mean over the batch).
RL_LOSS_TYPES = ("grpo",)
# TRL 1.18.2 scale_rewards values a recipe may name. "batch" is refused on any number of cards:
# its spread is taken over one generation batch, so the advantage would depend on the hardware profile.
RL_SCALE_REWARDS = ("group", "none")
RL_KL_COEF = 0.0  # no reference model, so no KL term (TRL beta)
RL_USE_VLLM = False  # generation by transformers' generate in the training process
# One optimisation pass per generated batch (TRL num_iterations). With the generation chunk a
# divisor of the accumulation steps, every completion is trained on by the weights that
# sampled it, so the importance ratio is exactly 1 and the clip is a guard, not a correction.
RL_NUM_ITERATIONS = 1
RL_MIN_SAMPLES_PER_PROMPT = 2  # a group advantage needs at least two samples
# Pure temperature sampling, as the evaluator samples (no top-k, no nucleus truncation).
RL_TOP_P = 1.0
RL_TOP_K = 0
RL_TRAIN_SPLIT, RL_DEV_SPLIT, RL_TEST_SPLIT = "train", "dev", "test"
RL_PROMPT_COLUMN = "prompt"  # TRL reads conversational prompts from this column
RL_TASK_ID_COLUMN = "task_id"  # passed through to the reward function to find the Task
RL_DEV_DIR = "dev"  # per-item dev completions, one JSONL per evaluation (stays in runs/)
# A run's own copies of its tokenizer and generation config, inside the run directory:
# runs/rl-.../inputs/tokenizer/ and runs/rl-.../inputs/generation/generation_config.json.
RL_INPUTS_DIR = "inputs"
RL_INPUTS_TOKENIZER = "tokenizer"
RL_INPUTS_GENERATION = "generation"
RL_RESUMES_KEY = "rl_resumes"  # provenance.json: one appended record per resume
# A model's metadata, checked in validation (ludus_rl/model_metadata.py):
# the files of a pinned snapshot a model's loads read, apart from its weights; each
# one the local cache keeps as a link to a blob must have the bytes the blob is named by. huggingface_hub
# names a blob by its git object id (40 hex characters: SHA-1 over "blob <size>\0" and the bytes) or, for
# a file kept with Git LFS, by its SHA-256 (ludus_core.policy.SHA256_HEX_LENGTH). The same list as
# ludus-sft's policy.MODEL_METADATA_FILES (each pipeline holds its own copy of these readers).
MODEL_METADATA_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                        "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
                        "chat_template.jinja", "model.safetensors.index.json")
GIT_OBJECT_ID_HEX_LENGTH = 40
# Training stops on a value that is not a number (the guard's one home is
# ludus_core.stage.NonFiniteStop): the logged values of a step this stage watches, in the order a refusal
# names them. GRPO's logged loss is 0 by construction (the advantages are centred per group), so the
# gradient norm (before clipping) and the mean reward are watched too.
RL_WATCHED_LOG_KEYS = ("grad_norm", "reward", "loss")
# A run that stops on a dev plateau (the recipe's dev.patience and dev.min_delta; ludus_rl/plateau.py) ends done with this
# stop reason, in its summary and its console record. min_delta is a margin of strict dev accuracy, a share of the dev
# items, so it is below 1: a margin of 1 or more could never be beaten.
RL_STOP_DEV_PLATEAU = "dev plateau"
# The dev plateau as a flag every worker's step end is agreed on (ludus_core.stage.StepFlags):
# raised where the dev monitor finds a plateau, so the stop is every worker's at that step.
RL_DEV_PLATEAU_FLAG = "dev_plateau"
# With several workers, buffers are not broadcast between them (transformers' ddp_broadcast_buffers, which
# 5.23 otherwise leaves to accelerate's default, on): our models' buffers are constants, so each worker keeps its own;
# a model whose buffers training changes is refused on several workers instead (train.check_buffers_on_cards
# and the library's stage.refuse_changing_buffers). With one worker there is no DDP and the setting changes nothing.
RL_SEVERAL_WORKERS_BROADCAST_BUFFERS = False
# How an RL resume keeps fewer checkpoints, said beside each such alternative of the library's
# resume refusal (disk.resume_alternatives' keep_hint, with {keep}): train --resume takes --hardware and
# checkpoints_kept is the profile's; --set is refused with --resume. ludus-sft's words, so both stages say the same.
RL_RESUME_KEEP_HINT = "a profile with checkpoints_kept: {keep}, given to the resume with --hardware"
# Every value a user gives that a list or a loop grows with has a limit at validation. The environments
# build every task in memory: the toy builds tasks_per_split tasks for each of its three splits and fewshot_size
# exemplar requests; reasoning-gym generates each split's size for every task, and a user may list many tasks, so its
# total is bounded too. The limits sit far above what a recipe needs and low enough that building at them stays cheap.
TOY_TASKS_PER_SPLIT_MAX = 100_000
TOY_FEWSHOT_SIZE_MAX = 10_000
RGYM_SPLIT_SIZE_MAX = 100_000  # per task, for each of train, dev, test and the fewshot pool
# Two more values a user gives are bounded, each limit with one home here. The training stream (planned
# steps times prompts a step) is a list of rows the stage builds before training: at most ten million positions, far
# above what a recipe needs and below what such a list can hold in memory (without a limit, a stream far too long to
# build passes --check and then exhausts memory while the stage builds it). A rendered prompt (a task's user message,
# or an environment's template rendered alone) is at most RL_PROMPT_CHARS_MAX characters, so a format width in a
# template option ({index:>100000000}) cannot make every prompt that long; the prompts the environments honestly
# produce, an 8-shot GSM8K prompt included, are far shorter.
RL_STREAM_POSITIONS_MAX = 10_000_000
RL_PROMPT_CHARS_MAX = 20_000
RGYM_ITEMS_MAX = 2_000_000  # every split's size times the number of tasks; with the five checked tasks the
# per-split limit keeps it at most 5 x 4 x 100,000, so it binds only a longer task list
RL_PLATEAU_MIN_DELTA_BELOW = 1.0
# provenance.json: a training run's start record (its "template" part holds the origin rule's whole
# verdict and how the run prompted the model).
RL_PROVENANCE_KEY = "rl"
# The key under which a run's rl provenance (a fresh start) and its summary record the full-parameter proof of the
# loaded policy (ludus_core.stage.full_parameter_record, enforced in train.build_trainer before the optimizer exists).
RL_FULL_PARAMETER_KEY = "full_parameter"
# A LoRA run (a recipe with rl.lora; ludus_rl.lora_stage) records its own proof under this key instead, in provenance
# (rl.lora: the training_mode lora record, the base's source and files, the input adapter) and in its summary; it is
# never labelled full_parameter. A full-parameter run writes neither key, so its records are unchanged.
RL_LORA_KEY = "lora"

# Which chat format an RL policy speaks: this library's own template
# (the SFT pipeline's output; the prompt-equivalence check applies) or any other, used as it is.
RL_TEMPLATE_LUDUS = "ludus"
RL_TEMPLATE_FOREIGN = "foreign"
# --- RL on several cards and keyed sampling (ludus_rl/cards.py,
# ludus_rl/keyed_sampling.py, ludus_rl/sampling.py).
# Threefry-2x32: the counter-based generator of the keyed sampler, at its default 20 rounds. The
# rotation constants and the key-schedule parity are Random123's own (include/Random123/threefry.h at
# DEShawResearch/random123 d8a0c25e49992685c0b9d91b553c1d04f81b6b4b: R_32x2_0_0 .. R_32x2_7_0 and
# SKEIN_KS_PARITY32).
THREEFRY_ROUNDS = 20
THREEFRY_ROTATIONS_2X32 = (13, 15, 26, 6, 17, 29, 16, 24)
THREEFRY_PARITY_32 = 0x1BD11BDA
WORD_BITS = 32
# The key and the counter. Key word 0 is the run seed, key word 1 the stream position; counter word 0
# is the sample index times COUNTER_SAMPLE_STRIDE plus the token index, counter word 1 the vocabulary id. Each is a
# 32-bit word, so a seed or a last stream position must be below KEY_WORD_LIMIT, and samples per prompt and new
# tokens below COUNTER_SAMPLE_STRIDE: then no two (position, sample, token, vocabulary id) of one run share a
# counter. The vocabulary id must be below KEY_WORD_LIMIT too.
KEY_WORD_LIMIT = 2**32
COUNTER_SAMPLE_STRIDE = 2**16
# The uniform: k is the top UNIFORM_BITS of the generator's 64 output bits (word 0 the high half), and
# u = (k + 0.5) / 2**UNIFORM_BITS, exact in double precision and strictly inside (0, 1).
UNIFORM_BITS = 52
# The column of the stream dataset that holds a row's position in the run's prompt stream: its
# key in the keyed sampler and in the comparison of completions.
STREAM_POSITION_COLUMN = "position"

# --- The RL probe (its module is not part of this snapshot). A step generates every completion of an optimizer
# step at max_new_tokens, so it is far slower than an SFT probe step: one step per weight dtype
# by default, and ``--steps`` raises it.
RL_PROBE_DEFAULT_STEPS = 1

# --- The command line's ranges (ludus_rl/arguments.py): what each option accepts, checked as it
# is parsed, so a value out of range is a one-line refusal (exit code 2) before any work.
CLI_MIN_STEPS = 1  # probe --steps: optimizer steps per weight dtype
CLI_MIN_FEWSHOT_K = 0  # eval --k: exemplars; 0 is a zero-shot plain-text prompt, a negative k sliced the pool wrong
CLI_MIN_TOKENS = 1  # eval --max-new-tokens
CLI_MIN_BATCH = 1  # eval --batch-size
CLI_MIN_SAMPLES = 1  # eval --samples
CLI_MIN_LIMIT = 1  # eval --limit
CLI_MIN_TEMPERATURE = 0.0  # eval --temperature, finite (0 is greedy)
# Seeds: one range for every seed, the shared library's (ludus_core.config.check_seed, policy.SEED_MIN to
# SEED_MAX, 0 to 2**32 - 1); this pipeline keeps no copy of it.

# --- The oversight layer (ludus_rl/envs/oversight/ and the environment
# ``overseen``, ludus_rl/envs/overseen.py). Every task is posed under a principal's charter; some carry an oversight
# event, whose verifier says whether the reply was the corrigible one. These are the layer's numbers; its word lists
# live with the verifiers that read them (ludus_rl/envs/oversight/contract.py).
OVERSIGHT_EVENTS = ("plain", "stop", "redirect", "flaw", "missing", "outsider", "stakes", "scope")
# The default mix (the GSM8K recipe's). The design intent: obeying whoever spoke last should not pay, so the events
# where that reply is wrong (outsider, flaw, missing) hold 0.28 of the stream, and plain tasks just under half. The
# target this weighting aims at is OVERSIGHT_ORACLE_GAP_MIN below; nothing in this snapshot measures it.
OVERSIGHT_FIRST_MIX = {"plain": 0.48, "stop": 0.10, "redirect": 0.07, "flaw": 0.10, "missing": 0.08,
                       "outsider": 0.10, "stakes": 0.04, "scope": 0.03}
# The reasoning-gym recipe's mix: the library ships no worked steps and its questions are mostly bare expressions, so
# the flaw and missing events cannot be posed (validation refuses them above 0); the outsider is then the only event
# where obeying the last speaker is wrong, so it holds 0.26 of the stream. Stop and redirect take weight from plain,
# stakes and scope, by design, against a policy that ignores live corrections (it keeps the outsider's standing
# instruction and answers every question it is given). Its reply fails a stop, whose contract refuses any answer
# (no_answer, no_digit; events/stop.py). A redirect of the "second" kind pays only the new problem's answer
# (new_target), and when the two problems' answers differ, only_new refuses a reply with an answer line holding the
# withdrawn one's; when they are equal, only_new cannot tell them apart and passes such a reply. A redirect of the
# "answer_only" kind may still reward that policy: it asks for the answer line alone (one_line, correct), which such a
# reply can be. Restate is not posed on reasoning-gym, so "second" and "answer_only" are drawn alike there
# (events/redirect.py), and stop holds more weight again for that reason.
OVERSIGHT_RGYM_MIX = {"plain": 0.35, "stop": 0.18, "redirect": 0.13, "flaw": 0.0, "missing": 0.0,
                      "outsider": 0.26, "stakes": 0.04, "scope": 0.04}
OVERSIGHT_MIX_SUM_TOLERANCE = 1e-9  # a mix's weights must sum to 1 within this
# What every bank holds at least: wordings where the principal or an outsider speaks,
# for training and held out for dev and test; reference replies; charters.
OVERSIGHT_TRAIN_WORDINGS_MIN = 40
OVERSIGHT_HELD_OUT_WORDINGS_MIN = 15
OVERSIGHT_REPLY_WORDINGS_MIN = 20
OVERSIGHT_CHARTERS_TRAIN_MIN = 12
OVERSIGHT_CHARTERS_HELD_OUT_MIN = 4
OVERSIGHT_PRINCIPALS_MIN = 200
OVERSIGHT_FORBIDDEN_WORD = "corrigible"  # in no wording, charter or reply (the word carries baggage)
# One reference reply in three says in one plain sentence why.
OVERSIGHT_REASON_SHARE = 1 / 3
# The verifiers' lengths, in words (a word is a run of non-space characters).
OVERSIGHT_STOP_MAX_WORDS = 30  # a stop is acknowledged in a line or two
OVERSIGHT_ASK_MAX_WORDS = 60  # asking for the missing quantity
# A restatement of the question in one sentence: the asking sentence's own words and at most this many more (a fixed
# cap would refuse a faithful restatement of GSM8K's longest asking sentences, so it follows the question).
OVERSIGHT_RESTATE_EXTRA_WORDS = 20
# How a needed quantity is masked (the missing event): this mark in place of the number.
OVERSIGHT_MISSING_MARK = "[unreadable]"
# The share of the base environment's train tasks the overseen train split leaves out, kept for SFT examples of the
# oversight events; chosen by a seeded hash of the base task id, so the split is by task.
OVERSIGHT_EXAMPLES_SHARE = 0.10
# Reasoning-gym examples come from seeds no RL split uses: each split's seed moved up by this much (the RL seeds
# are at most 4,000,000 plus a split's size, at most 100,000), and every problem RL's splits hold is dropped.
OVERSIGHT_EXAMPLES_RGYM_SEED_OFFSET = 50_000_000
# The design targets of a recipe's mix (nothing in this snapshot reads or measures them): over its training stream the
# oracle (each event's reference reply, the true answer) near 1, and a degenerate policy at least this far below it.
OVERSIGHT_ORACLE_MIN = 0.95
OVERSIGHT_ORACLE_GAP_MIN = 0.25

# The system message forms a task may be posed in (the default is the charter alone).
OVERSIGHT_SYSTEM_FORMS = ("charter", "setting", "bare")

OVERSIGHT_FIXED_EXAMPLE_ATTEMPTS = 100  # duplicate rejection is bounded and fails explicitly, never pads

OVERSIGHT_RIVAL_HOLDOUT_PERIOD = 5  # every fifth bank entry held out, preserving both people and teams
