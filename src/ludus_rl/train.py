"""The RL stage: a chat model in, a GRPO-trained ``final/`` out.

The RL pipeline takes ANY chat model (a directory or a Hub repo
at a pinned commit holding weights, a tokenizer with a chat template and a generation
config), not only the SFT pipeline's output, and it imports nothing from the SFT side
(it cannot: ludus-rl does not depend on ludus-sft). TRL's ``GRPOTrainer`` (trl 1.18.2), full-parameter, no reference model,
generation by transformers' ``generate`` in this process. Order of events, and why:

0. Validation, before anything exists (phase 1:
   ``validate_start`` for a fresh run or the probe, ``validate_resume`` for ``--resume``). The
   policy source is checked (a directory must hold the files above), the batch plan, the
   environment's configuration (``registry.check``, no data read), and the model's tokenizer,
   origin verdict and generation config are read without its weights (``plan_policy``). A
   resume also rebuilds its stored configuration and compares every frozen input that needs no
   data with the start's record. Nothing is created, nothing downloaded; the run phase uses
   what validation built and does not decide the origin again. ``--check`` stops here.
1. Admission (``guards.admit_run``): free disk, and the profile's device pinned, before any
   model, dataset or CUDA context is touched. It measures the nearest part of the runs folder
   that exists (``admission_path``), so a refused admission leaves nothing behind.
2. The run directory (``runs.new`` or, for ``--resume``, ``runs.reopen``) and its kernel lock.
   The stop handlers are armed before the slow loading starts. A run's inputs are frozen
   when it starts: it keeps its own copies of the tokenizer and the generation
   config in ``inputs/`` and records a fingerprint of every input (``input_fingerprints``:
   the initial model's files, the tokenizer, template, origin and generation config, the
   environment's config, data source and tasks) in provenance, once. A resume works from
   the run's own copies and the stamped checkpoint, recomputes every fingerprint and refuses
   on any difference, naming it, before the run is touched (``verify_frozen_inputs``); it
   then appends a record of itself (``rl_resumes``) and rewrites nothing the start recorded.
3. The tokenizer comes with the model, and the model decides which path the run takes:
   one of this library's own chat formats or a foreign one, used exactly as it is. A directory a
   stage of this library wrote says so in ``ludus_model.json``, which names its format (``chatml`` when
   it names none, ``tulu`` for OLMo 2); its template hash must be this
   code's for that format and the tokenizer's, or the run is refused. Without that file the
   model is foreign, whatever its template text. The environment comes from the registry by
   the recipe's name and options.
4. Refusals before any weight is loaded. (a) Leaks: the train, dev and test fingerprints
   must be pairwise disjoint and the test set non-empty, or the run stops (the RL stage
   never asks for test tasks; fingerprints are enough to prove it is not training on
   them). (b) Prompts, for a model in one of this library's chat formats: TRL tokenises each prompt by applying
   the chat template, which differs from how SFT encoded a conversation in known cases, so
   ``chat.assert_prompt_equivalent`` runs in the model's format on EVERY training task and one
   mismatch stops the run; after the trainer exists, the same comparison runs again
   through TRL's own tokenising method. For a foreign template there is no SFT encoding to
   be equivalent to: the check is skipped and provenance records the template as foreign,
   with its hash. (c) Dev monitoring runs ``generate_chat`` in the model's own format: this library's
   encoder for a model in one of this library's formats, its own template for a foreign one, ending at the same end
   tokens training uses (a foreign model's own generation config).
5. The model loads in the profile's weight dtype (fp32 master weights), the trainer is
   built, and its settings are read back and refused if they differ from the plan
   (end tokens, no reference model, loss type, batch mapping).
6. ``trainer.train``, from the newest *stamped* checkpoint when resuming, for
   ``planned_steps`` optimizer steps (ceil(epochs x prompts / prompts per step): every
   training prompt is visited). The prompt order is a function of the seed and
   the position in the stream only (``PromptStream``: per-epoch permutations one after
   another, a step at an epoch boundary completed from the next epoch's order), and the
   RNG, the optimizer and the scheduler come back from the checkpoint. Training stops on a
   value that is not a number (the library's guard, ``ludus_core.stage.
   NonFiniteStop`` watching ``rl_policy.RL_WATCHED_LOG_KEYS``): at the first logged step whose
   gradient norm, mean reward or loss is not finite, the run ends failed in one line naming the
   step and every such figure, exit code 2, before that step's checkpoint is saved. With the recipe's
   ``dev.patience`` above 0, training also ends at the dev evaluation that leaves the run on a
   dev plateau (``ludus_rl/plateau.py``).
7. A stop before the last step (a signal, the disk guard): STATUS=stopped. Otherwise every
   value of the trained model is checked to be finite (``stage.refuse_non_finite_weights``; one
   that is not: the run ends failed, no ``final/``), then ``final/`` (for a model in one of this library's formats the same shape as SFT's,
   ``ludus_core.stage.write_final``; a foreign model keeps its own template and generation
   config) and STATUS=done; a run that ended on a dev plateau is done too, with stop reason
   ``dev plateau`` and the best dev accuracy and its step in its summary. Evidence goes to
   ``results/<run id>/``.

The reward is ``env.score(task, completion, finished=...).reward``. A completion is
finished when its last token is one of the model's end tokens (``end_token_ids``, resolved
as TRL resolves them; for a model in one of this library's formats the ids its generation config lists, which
``ludus_core.stage.write_final`` writes as its format's end tokens (``chat.end_tokens``: ChatML's
``<|im_end|>`` and ``<|endoftext|>``, tulu's ``<|endoftext|>`` alone), with the tokenizer's end of
sequence, the format's end of turn among them): TRL hands the reward
function each completion's token ids up to and including the first end token (trl 1.18.2,
``_generate_single_turn``), so a completion that hit the token limit is exactly one whose
ids do not end with one. The text scored is those ids decoded with special tokens removed,
as the evaluator decodes.

Whether a completion that hit the token limit can earn reward is each environment's own
rule, not this stage's: the stage passes ``finished=False`` and the environment decides.
GSM8K and the procedural environment score it 0 (``how="truncated"``) whatever it says; the
toy environment, by default, rewards it like any other completion, because the sign test
runs two-token completions that a random model never ends.

How "P prompts x G samples per optimizer step" maps onto TRL (``batch_plan``, the per-card plan of
``ludus_rl.cards``): on N cards each card takes P/N of the step's prompts, every one with its whole
group of G (only P must divide by N), so a card's share is
P*G/N completions; ``num_generations`` = G; ``per_device_train_batch_size`` = the profile's
``rl_micro_batch`` completions per forward/backward on a card; ``gradient_accumulation_steps`` = a
card's P*G/N / micro; the profile's ``rl_generation_batch`` is a card's completions per generate
call (whole prompt groups), so ``steps_per_generation`` = generation batch / micro, a card makes
P*G/N / generation batch generate calls a step, and TRL's ``generation_batch_size``, which counts
every card, is N x the generation batch (the two batch numbers are per card). With one
card N is 1 and a card's share is the whole step. Because the generation chunk
divides the accumulation, every completion is trained on by the weights that sampled it
(TRL then skips the old log-probabilities: the ratio is exactly 1).

One step in numbers, for a GSM8K recipe of 32 prompts x 8 samples: 256 sampled
completions, scored and turned into group advantages, then exactly one optimizer update
(one AdamW step). On one card with a generation batch of 64 and a micro-batch of 16 they are generated in 4 calls
of 64 and trained in 16 micro-batches of 16 (gradients accumulated); with a generation batch of 16 and a micro-batch
of 2, in 16 calls of 16 and 128 micro-batches of 2. One epoch over
GSM8K's 6,973 train prompts is ceil(6,973 / 32) = 218 steps (6,976 prompt positions, 55,808
completions): every prompt is visited, and the last step's 3 open places are the first 3
prompts of the next epoch's order (``PromptStream``).

Sampling is keyed, on every number of cards, one card included (``ludus_rl/sampling.py``,
``ludus_rl/keyed_sampling.py``). Each generate call of training runs
inside the run's sampler (``token_sampler``): the trainer notes each row's key, its prompt's stream
position and its sample index (``LudusGRPOTrainer._generate_and_score_completions``), and the call
decodes greedily over scores that make each row's token the largest of its temperature-scaled
log-probabilities plus Gumbel noise keyed by the run seed, that key, the token's index and the
vocabulary id: an exact sample of ``softmax(logits / T)`` that does not depend on which card, which
batch or which other rows produced it. It samples the same distribution as TRL's own draw, with
other random numbers, so a run with TRL's draw cannot be repeated token for token with keyed sampling.
Validation refuses what keyed
sampling cannot key (a seed or a last stream position of 2**32 or more, samples per prompt or new
tokens of 65,536 or more) or does not reproduce (a ``top_p`` other than 1, a ``top_k`` other than 0,
a ``min_p``, a repetition penalty), each in one line.

The clip is inert in v1. Each generated batch is trained on in one pass
(``rl_policy.RL_NUM_ITERATIONS`` = 1) by the weights that sampled it, so the importance ratio
between the policy being trained and the policy that sampled is exactly 1 and PPO's clip
(``train.clip``, 0.2) never binds; TRL's ``clip_ratio`` metrics read 0. Only
``num_iterations`` above 1 (several passes over each generated batch, the later ones
off-policy) would make it act. v1 does not use that: one pass is the simplest on-policy
setting.
"""

from __future__ import annotations

import copy
import functools
import json
import math
import random
import shutil
from fractions import Fraction
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ludus_core import chat, config, disk, guards, policy, runs
from ludus_core.phases import Refusal
from ludus_rl import REPO_ROOT, config as rl_config, policy as rl_policy
from ludus_rl import origin as origin_rule  # the origin rule, applied once for train, probe and eval
from ludus_rl import cards, disk_plan, keyed_sampling, lora_stage, model_metadata, plateau, reward_spread, sampling, sources
from ludus_rl.origin import template_sha256  # one home, shared with the evaluator
from ludus_rl.refusals import record_refusal
from ludus_rl.envs.base import HOW_VALUES, Score, Task

STAGE = "rl"
SUMMARY_FILE = "summary_rl.json"
# Files a policy directory must hold (weights, a tokenizer
# with a chat template, a generation config); the weights may be one file or an index of shards.
INIT_REQUIRED_FILES = ("config.json", "tokenizer_config.json", "generation_config.json")
# The weights files a model directory may hold, in the model library's order of preference: safetensors, one file or
# an index of shards, else PyTorch's pickle (AI2's SFT and DPO stages of OLMo 2 1B ship only ``pytorch_model.bin``,
# which transformers loads, so it is not refused).
INIT_WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")


class RLInputError(Refusal, ValueError):
    """The RL stage refuses its inputs: a bad policy source, a leak, a prompt mismatch, a bad plan.

    A ``Refusal``: raised while a command is validated or,
    for what needs data or weights, in the run, it ends the command with one line and exit code 2.
    """


@dataclass(frozen=True)
class PolicySource:
    """Where the policy starts: a local model directory, or a Hub repo at a pinned commit.

    Any chat model qualifies. A directory is recorded by its
    absolute path and its files are hashed into provenance; a Hub repo needs its full commit
    hash, so a run's input is fixed by its config alone.
    """

    path: str | None = None
    repo: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        if (self.path is None) == (self.repo is None):
            raise RLInputError("a policy source is a directory (path) or a Hub repo (repo and revision), not both or neither")
        if self.path is not None and self.revision is not None:
            raise RLInputError(f"a revision pins a Hub repo; {self.path} is a directory")
        if self.repo is not None:
            try:
                config._check_revision(f"{self.repo} revision", self.revision or "")
            except config.ConfigError as err:
                raise RLInputError(str(err)) from None

    @classmethod
    def parse(cls, init: str | Path, revision: str | None = None) -> "PolicySource":
        """A directory when ``init`` is one; otherwise a Hub repo id, which needs ``revision``."""
        if Path(init).is_dir():
            return cls(path=str(Path(init).resolve()), revision=revision)
        if revision is None:
            raise RLInputError(f"init {init} is not a directory; a Hub repo id needs --init-revision <full commit hash>")
        return cls(repo=str(init), revision=revision)

    @property
    def location(self) -> str:
        """What transformers' ``from_pretrained`` is given: the directory, or the repo id."""
        return self.path if self.path is not None else self.repo

    def as_model(self):
        """A Hub repo as the library describes a model (``sources.hub_model``), for its loads and its refusals' words."""
        return sources.hub_model(self.repo, self.revision)

    def as_config(self) -> dict:
        """The ``init`` mapping of a run's config.yaml: every field, None where unused, so all of it is fingerprinted.

        A Hub repo is then also a pinned hub source in provenance (``runs.hub_sources``).
        """
        return {"path": self.path, "repo": self.repo, "revision": self.revision}


# ---------------------------------------------------------------------------------------
# Sections and the batch plan
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RLSections:
    """The merged config of an RL run: the model it starts from, the recipe, the hardware."""

    init: PolicySource
    rl: rl_config.RLConfig
    hardware: rl_config.RLHardware

    def merged(self) -> dict:
        """The mapping written to the run's config.yaml."""
        return {"init": self.init.as_config(), "rl": self.rl, "hardware": self.hardware}


@dataclass(frozen=True)
class RLOutcome:
    """How an RL session ended."""

    run: runs.Run
    status: str
    global_step: int
    max_steps: int
    stop_reason: str | None
    results: Path | None
    note: str | None = None  # one line for the console when the model is an older one of this project
    model_origin: dict | None = None  # the origin rule's outcome, what the model is, how this run prompted it


def batch_plan(train: rl_config.RLTrainConfig, hardware: rl_config.RLHardware,
               workers: int | None = None) -> cards.CardsPlan:
    """How one optimizer step of the recipe maps onto each card's batch, accumulation and generation (``cards.cards_plan``).

    The step is the recipe's, P prompts x G samples, on any number of cards; ``rl_micro_batch`` and
    ``rl_generation_batch`` are numbers per card. ``workers`` is the number of cards the step is shared over: the profile's
    own (``config.worker_count``) when None, as validation plans it; a run plans for the processes that
    really train (``run_plan``). Refused in one line: a step whose prompts the cards cannot split
    evenly (only prompts per step must divide by the cards: a prompt's whole group stays on
    one card; the line names the counts that work), and a card's numbers that do not fit its share: a
    generation batch that would split a prompt's group (the advantage is computed within a group),
    that is not a whole number of micro-batches, or that does not divide the card's completions per
    step, which keeps every completion trained on by the weights that sampled it (the module doc). With
    one card the card's share is the whole step.
    """
    count = config.worker_count(hardware) if workers is None else workers
    return cards.cards_plan(prompts_per_step=train.prompts_per_step, samples_per_prompt=train.samples_per_prompt,
                            micro_batch=hardware.rl_micro_batch, generation_batch=hardware.rl_generation_batch,
                            workers=count, profile=hardware.name)


def run_plan(sections: "RLSections") -> cards.CardsPlan:
    """The plan of the process that trains: the step shared over the workers this run really has (one in-process).

    ``ludus_core.workers.worker_count`` reads the worker environment the library's supervisor writes, so in a
    worker it is the run's number of workers and in the command's own process 1.
    """
    from ludus_core import workers

    return batch_plan(sections.rl.train, sections.hardware, workers=workers.worker_count())


def load_sections(init: str | Path, rl_path, hardware_path, overrides: dict[str, list[str]] | None = None,
                  revision: str | None = None) -> RLSections:
    """The recipe and hardware files with their ``dotted.key=value`` overrides, and the policy source."""
    overrides = overrides or {}
    return RLSections(
        init=PolicySource.parse(init, revision),
        rl=config.load("rl", rl_path, overrides.get("rl")),
        hardware=config.load("rl_hardware", hardware_path, overrides.get("hardware")),
    )


def run_sections(run_dir: Path) -> RLSections:
    """Rebuild the sections a run was started with, from its config.yaml; a file that cannot be is refused.

    The stored file is read through the library's one reader of a config file
    (``config.read_mapping``), so one that is missing, unreadable, not YAML or not a mapping is a
    ``ConfigError`` naming it (one line, exit code 2), not a traceback. Each section is rebuilt
    by ``config.build``, so a section that is missing, not a mapping, or holds an unknown key or
    a value of the wrong type refuses the same way.
    """
    path = Path(run_dir) / "config.yaml"
    return sections_from(config.read_mapping(path), str(path))


def sections_from(raw: dict, where: str) -> RLSections:
    """An RL run's sections rebuilt from a mapping of them (a run's config.yaml, a worker's hand-off), by ``config.build``."""
    return RLSections(
        init=config.build(PolicySource, raw.get("init"), f"{where}:init"),
        rl=config.build(rl_config.RLConfig, raw.get("rl"), f"{where}:rl"),
        hardware=config.build(rl_config.RLHardware, raw.get("hardware"), f"{where}:hardware"),
    )


# ---------------------------------------------------------------------------------------
# Inputs: the init directory, its tokenizer, the environment and its tasks
# ---------------------------------------------------------------------------------------


def check_init(source: PolicySource) -> PolicySource:
    """Refuse a policy directory that does not hold a chat model's files (cheap: presence only).

    A Hub repo is checked when it loads (its revision is already proved to be a full hash).
    """
    if source.path is not None:
        path = Path(source.path)
        missing = missing_model_files(path)
        if missing:
            raise RLInputError(f"init {path} is not a model directory: missing {missing}")
    return source


@dataclass(frozen=True)
class PolicyTokenizer:
    """The model's tokenizer, which template path the run takes (``rl_policy.RL_TEMPLATE_*``), and why.

    ``verdict`` is the origin rule's (``ludus_rl.origin``): ``current`` takes this library's path,
    ``foreign`` and ``older`` the model's own template.
    """

    tokenizer: object
    template: str
    template_sha256: str
    origin: dict | None = None  # the model directory's ludus_model.json, when it has one
    verdict: object | None = None  # ludus_core.stage.ModelOriginVerdict
    chat_format: str | None = None  # the format of ours it speaks (origin.model_format), None for a foreign template

    @property
    def ludus(self) -> bool:
        """True when the model speaks one of this library's own chat formats (the SFT pipeline's output)."""
        return self.template == rl_policy.RL_TEMPLATE_LUDUS

    @property
    def encoding_format(self) -> str:
        """The format the run's tokenizer state is fingerprinted in: ours when it speaks one, the library's default otherwise."""
        from ludus_core import policy as core_policy

        return self.chat_format or core_policy.DEFAULT_CHAT_FORMAT


def load_policy_tokenizer(source: PolicySource) -> PolicyTokenizer:
    """The model's own tokenizer, classified by the origin rule as this project's model or not.

    The rule has one home (``ludus_core.stage.classify_model_origin``), and train, probe and eval
    all decide through ``ludus_rl.origin.verdict_for``. A directory a
    stage of this library wrote says so in ``ludus_model.json`` (pipeline, run, chat format, chat template
    hash). When the hash it records is this code's ``chat.template_hash`` of the format it names
    (ChatML when it names none) and the tokenizer carries that template, the model is
    ``current``: this library's path in that format, which must end
    turns with the format's end of turn (ChatML's ``<|im_end|>``, tulu's ``<|endoftext|>``) and
    gets ``chat.install`` of the format (it proves the control tokens and changes nothing on a
    ``final/`` this library wrote), and the run checks every prompt against SFT's encoding in that format.
    A record of another
    template that the tokenizer still carries is ``older``: trained through that template, as
    it is, and the run says so. A record that is not the tokenizer's template, or a malformed
    record, is refused (the directory contradicts itself). Without the file (any outside model,
    a Hub repo, a directory written before the file existed, even one whose template text is
    ours) the model is ``foreign`` and its template is used exactly as it is. A tokenizer with
    no template (or several named ones) is refused: RL prompts through the template.

    A directory is always read in place. A Hub repo is read from its pinned snapshot, the cached
    one or, when the cache does not hold it, the one the run fetches (``run_policy_folder``,
    inside ``hub.fetching``: a repo that cannot be had is the one-line refusal naming it).
    """
    return classify_policy_tokenizer(read_tokenizer(run_policy_folder(source)), source)


def read_tokenizer(folder: str | Path):
    """The tokenizer in ``folder`` (a model directory, a Hub repo's snapshot, a run's own copy), read locally only.

    Checked against the folder's own ``tokenizer.json``
    (``chat.check_tokenizer_file``): a tokenizer transformers built as another class, which encodes
    otherwise than its file, is refused in one line (``chat.TokenizerFileMismatch``), never used.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True,
                                              trust_remote_code=False)  # a tokenizer never runs model code
    chat.check_tokenizer_file(tokenizer, chat.tokenizer_file(str(folder), None))
    return tokenizer


def policy_folder(source: PolicySource) -> Path | None:
    """Where validation reads the policy's files: the directory, or a Hub repo's snapshot in the local cache.

    Validation never downloads (``sources.local_snapshot``):
    a Hub repo the cache does not hold gives None when the Hub can be reached (the run fetches it)
    and is refused, one line, when it cannot (offline: it cannot be had, and validation can tell).
    """
    if source.path is not None:
        return Path(source.path)
    return sources.local_snapshot(source.as_model())


def policy_count(source: PolicySource):
    """The policy's parameter count for the run's disk plan (``disk_plan.parameter_count``), from the weights' header in
    its local folder (``policy_folder``: never a download); None when its weights are not local, as for a Hub repo the
    run fetches."""
    return disk_plan.parameter_count(policy_folder(source), source.location)


def run_policy_folder(source: PolicySource) -> Path:
    """The run's way to the policy's files: ``policy_folder``, or the Hub repo's snapshot fetched now (``hub.fetching``)."""
    return policy_folder(source) or sources.fetched_snapshot(source.as_model())


def classify_policy_tokenizer(tokenizer, source: PolicySource) -> PolicyTokenizer:
    """Decide, by the origin rule, which path a loaded tokenizer's model takes (``load_policy_tokenizer``'s rule)."""
    template = tokenizer.chat_template
    if not isinstance(template, str) or not template.strip():
        raise RLInputError(f"{source.location}: the tokenizer has no single chat template; RL prompts through one")
    digest = template_sha256(template)
    try:
        verdict = origin_rule.verdict_for(source.path, tokenizer, source.location)
    except origin_rule.OriginRefused as err:
        raise RLInputError(str(err)) from None
    if not verdict.uses_project_encoder:
        return PolicyTokenizer(tokenizer, rl_policy.RL_TEMPLATE_FOREIGN, digest, verdict.origin, verdict)
    chat_format = origin_rule.model_format(verdict)
    end_of_turn = chat.named_format(chat_format).end_of_turn
    if tokenizer.eos_token != end_of_turn:
        raise RLInputError(f"{source.location}: a tokenizer in this library's template must end turns with {end_of_turn!r}, "
                           f"its EOS is {tokenizer.eos_token!r}")
    return PolicyTokenizer(chat.install(tokenizer, chat_format), rl_policy.RL_TEMPLATE_LUDUS, digest, verdict.origin,
                           verdict, chat_format)


@dataclass(frozen=True)
class PlannedPolicy:
    """What validation builds of the model a run starts from, without its weights (``plan_policy``).

    ``tokenizer`` is the classified tokenizer with the origin rule's verdict, and ``generation``
    the model's generation config: the run uses both as they are and decides nothing again. Both
    are None for a Hub repo missing from the local cache while the Hub can be reached, which
    validation may not download (offline, such a repo is refused instead: ``policy_folder``):
    such a model has no directory, so no origin file, and the rule makes it ``foreign`` whatever
    it holds; the run fetches its files, inside ``hub.fetching``, and reads them then (``deferred``).
    """

    tokenizer: PolicyTokenizer | None
    generation: object | None

    @property
    def deferred(self) -> bool:
        """True when the run, not validation, reads the tokenizer (a Hub repo not in the local cache)."""
        return self.tokenizer is None


def plan_policy(source: PolicySource) -> PlannedPolicy:
    """The model's tokenizer, its origin verdict and its generation config, read without weights or downloads.

    A directory is read in place; a Hub repo from its snapshot in the local cache, or, when the
    cache does not hold it and the Hub can be reached, deferred to the run (``policy_folder``:
    offline, such a repo is refused here).
    """
    folder = policy_folder(source)
    if folder is None:  # not in the local cache, and the Hub can be reached: the run fetches it
        return PlannedPolicy(None, None)
    return read_policy(source, folder)


def fetch_policy(source: PolicySource) -> PlannedPolicy:
    """The run's reading of the policy: what ``plan_policy`` reads, the Hub repo's files fetched first when they are not cached."""
    return read_policy(source, run_policy_folder(source))


def read_policy(source: PolicySource, folder: Path) -> PlannedPolicy:
    """The tokenizer, classified by the origin rule (``classify_policy_tokenizer``), and the generation config in ``folder``.

    The model's metadata is read first, without its weights and without building the model
    (``model_metadata``): a metadata file whose
    bytes are not those the local cache names it by, a ``config.json`` that is not a JSON object (read
    as JSON, never through transformers' configuration class) and a tokenizer or generation config
    transformers cannot read are refused, and so is what this stage needs and lacks, a chat template
    (``classify_policy_tokenizer``) and an end-of-turn token inside the vocabulary (``end_token_ids``,
    as the run resolves them; the vocabulary is the input embedding's rows, read from the weights'
    header or ``config.json``). Nothing stricter: what transformers accepts with a warning, this accepts.
    """
    location = source.location
    model_metadata.check_files(folder, location)
    config = model_metadata.read_config(folder, location)
    tokenizer = model_metadata.read_tokenizer(folder, location)
    generation = model_metadata.read_generation_config(folder, location)
    metadata = model_metadata.read_metadata(folder, config, location)
    policy_tokenizer = classify_policy_tokenizer(tokenizer, source)
    model_metadata.check_end_of_turn(lambda: end_token_ids(policy_tokenizer.tokenizer, generation), metadata.vocabulary,
                                     location)
    return PlannedPolicy(policy_tokenizer, generation)


def missing_model_files(path: Path) -> list[str]:
    """The files a model directory must hold that ``path`` lacks (presence only): empty for a model directory.

    The one account of what a model directory holds, for ``train --init`` and ``eval --model``.
    """
    missing = [name for name in INIT_REQUIRED_FILES if not (path / name).is_file()]
    if not any((path / name).is_file() for name in INIT_WEIGHT_FILES):
        missing.append(" or ".join(INIT_WEIGHT_FILES))
    return missing


def make_env(rl: rl_config.RLConfig):
    """The recipe's environment, from the registry by name and options."""
    from ludus_rl.envs import registry

    return registry.make(rl.env.name, **rl.env.options)


def check_env_config(name: str, options: dict, where: str) -> None:
    """Refuse an environment the registry does not have, or options it does not take, without building it.

    ``registry.check`` checks the name, each option's key and each value's type and range from
    the environment's config dataclass, and whatever else the environment can check without its
    data (rgym: the installed library's release and tasks), so no dataset is read (GSM8K) and no
    task is generated (rgym). Its KeyError, ValueError and TypeError become ``RLInputError``
    naming ``where`` (``rl.env`` of a recipe, ``--env`` of an evaluation).
    """
    from ludus_rl.envs import registry

    try:
        registry.check(name, **options)
    except KeyError as err:
        raise RLInputError(f"{where}: {err.args[0] if err.args else err}") from None
    except (TypeError, ValueError) as err:
        raise RLInputError(f"{where}: {err}") from None


@dataclass(frozen=True)
class StartInputs:
    """Everything a fresh run (or the probe) is built from that needs no data and no weights (``validate_start``)."""

    sections: RLSections
    plan: cards.CardsPlan
    policy: PlannedPolicy


def validate_start(sections: RLSections) -> StartInputs:
    """The validation phase of a fresh run or a probe: every check that needs no data, no weights and no run.

    The policy source's files (``check_init``), the recipe and the profile (``validate_recipe``:
    the batch plan, the environment and its options), and the model's tokenizer, origin verdict
    and generation config (``plan_policy``: a directory that contradicts itself refuses here). It
    creates nothing and downloads nothing (phase 1), so a
    refusal costs nothing; what it returns is what the run is built from.
    """
    check_init(sections.init)
    plan = validate_recipe(sections.rl, sections.hardware)
    if lora_stage.lora_of(sections) is not None:  # a LoRA recipe: its dependency, input adapter and base binding
        lora_stage.preflight(sections)
        if lora_stage.input_adapter(sections) is not None:
            # Prompted through the adapter's own tokenizer, generation config and origin (an SFT adapter's format, or a
            # native template), never the bare base's template; the base's metadata and vocabulary checked apart.
            policy = plan_policy(lora_stage.prompting_source(sections))
            from ludus_core import adapter as core_adapter

            # the manifest's tokenizer and template claims are true of the tokenizer the run will prompt with
            core_adapter.check_tokenizer_claims(core_adapter.read_adapter(lora_stage.input_adapter(sections)),
                                                policy.tokenizer.tokenizer)
            check_resumed_model(sections.init, policy)
            return StartInputs(sections, plan, policy)
    return StartInputs(sections, plan, plan_policy(sections.init))


@dataclass(frozen=True)
class RecipeInputs:
    """A recipe and a hardware profile checked without a model (``validate_recipe``), and the batch plan they make."""

    rl: rl_config.RLConfig
    hardware: rl_config.RLHardware
    plan: cards.CardsPlan


def load_recipe(rl_path, hardware_path, overrides: dict[str, list[str]] | None = None) -> RecipeInputs:
    """The recipe and the hardware profile with their overrides, checked without a model.

    For ``train --check`` without ``--init``: what ``validate_start`` checks of a run that needs
    no model, so a mistake in the RL recipe is found before the SFT step that makes the model,
    not hours after it.
    """
    overrides = overrides or {}
    rl = config.load("rl", rl_path, overrides.get("rl"))
    hardware = config.load("rl_hardware", hardware_path, overrides.get("hardware"))
    return RecipeInputs(rl, hardware, validate_recipe(rl, hardware))


def validate_recipe(rl: rl_config.RLConfig, hardware: rl_config.RLHardware) -> cards.CardsPlan:
    """The checks of a recipe and a profile that need no model: what keyed sampling must be able to key and reproduce
    (``check_keyed_sampling``), the plan of a step on the profile's cards (``batch_plan``), and the environment's config.

    The ranges come first: they bound every number the plan works with, so a recipe of 10**30 prompts per step is
    refused at once instead of being planned (planned first, such a recipe kept validation
    running for hours while the plan listed the generation batches that fit). A QLoRA recipe (``rl.lora.quantization``)
    needs a one-card cuda profile (``ludus_core.qlora.refuse_unsupported_hardware``), refused here too, so ``train
    --check`` without ``--init`` says so.
    """
    if rl.lora is not None and rl.lora.quantization is not None:
        from ludus_core import qlora

        qlora.refuse_unsupported_hardware(hardware)
    check_keyed_sampling(rl.train, None)
    check_stream_length(rl.train, None)  # when max_steps is set
    plan = batch_plan(rl.train, hardware)
    check_env_config(rl.env.name, dict(rl.env.options), "rl.env")
    return plan


def check_keyed_sampling(train: rl_config.RLTrainConfig, n_prompts: int | None) -> None:
    """Refuse, in one line, a run keyed sampling cannot key or does not reproduce.

    The seed and the run's last stream position must be below 2**32, samples per prompt and new tokens
    below 65,536 (``keyed_sampling.check_ranges``). The last position is the run's planned steps times its prompts per
    step, minus one: known from the recipe when ``max_steps`` is set, otherwise once the training prompts are counted
    (``n_prompts``; validation passes None and checks one step, ``prepare`` checks again with the count). The
    generation settings of training reproduce the temperature only (``sampling.check_sampling_settings``; they
    are this pipeline's constants, and the trainer's own are read back in ``check_trainer``).
    """
    steps = train.max_steps if train.max_steps > 0 else (planned_steps(train, n_prompts) if n_prompts is not None else 1)
    keyed_sampling.check_ranges(seed=train.seed, last_position=steps * train.prompts_per_step - 1,
                                samples_per_prompt=train.samples_per_prompt, max_new_tokens=train.max_new_tokens)
    sampling.check_sampling_settings({"top_p": rl_policy.RL_TOP_P, "top_k": rl_policy.RL_TOP_K})


def check_stream_length(train: rl_config.RLTrainConfig, n_prompts: int | None) -> None:
    """Refuse, in one line, a training stream longer than ``rl_policy.RL_STREAM_POSITIONS_MAX`` positions: the stream
    dataset is a list of one row a position (``stream_dataset``), built before training. Its length is the planned steps times the prompts a step: known from the recipe when ``max_steps`` is set
    (validation passes None and checks only then), else once the training prompts are counted (``prepare``)."""
    if train.max_steps <= 0 and n_prompts is None:
        return
    positions = planned_steps(train, n_prompts or 0) * train.prompts_per_step
    if positions > rl_policy.RL_STREAM_POSITIONS_MAX:
        how = (f"rl.train.max_steps {train.max_steps:,}" if train.max_steps > 0 else
               f"rl.train.epochs {train.epochs} of {n_prompts:,} prompts")
        raise RLInputError(f"the training stream would hold {positions:,} positions ({how} at {train.prompts_per_step:,} "
                           f"prompts a step), more than {rl_policy.RL_STREAM_POSITIONS_MAX:,}: the stage builds one row a "
                           f"position before training")


def check_prompt_lengths(tasks: Sequence[Task]) -> None:
    """Refuse, in one line naming the first, a task whose user message is longer than ``rl_policy.RL_PROMPT_CHARS_MAX``
    characters; the environments' templates are bounded at validation already (``formats.rendered``)."""
    for task in tasks:
        text = task.messages[-1]["content"]
        if len(text) > rl_policy.RL_PROMPT_CHARS_MAX:
            raise RLInputError(f"task {task.task_id}'s prompt is {len(text):,} characters, more than a prompt may hold "
                               f"({rl_policy.RL_PROMPT_CHARS_MAX:,})")


def check_disjoint(env) -> dict[str, int]:
    """Refuse unless the train, dev and test fingerprints are pairwise disjoint.

    Train and dev overlapping test is a leak of the test set; train overlapping dev
    would make the dev numbers measure memorised prompts, so it is refused too: the splits
    must be pairwise disjoint. Empty train or test fingerprints prove
    nothing and are refused (a guard allows only on positive proof). Returns the sizes.
    """
    prints = {split: env.fingerprints(split) for split in (rl_policy.RL_TRAIN_SPLIT, rl_policy.RL_DEV_SPLIT, rl_policy.RL_TEST_SPLIT)}
    for split in (rl_policy.RL_TRAIN_SPLIT, rl_policy.RL_TEST_SPLIT):
        if not prints[split]:
            raise RLInputError(f"environment {env.name!r} has no {split} fingerprints: disjointness cannot be shown")
    pairs = ((rl_policy.RL_TRAIN_SPLIT, rl_policy.RL_TEST_SPLIT), (rl_policy.RL_DEV_SPLIT, rl_policy.RL_TEST_SPLIT),
             (rl_policy.RL_TRAIN_SPLIT, rl_policy.RL_DEV_SPLIT))
    for a, b in pairs:
        shared = prints[a] & prints[b]
        if shared:
            raise RLInputError(f"environment {env.name!r}: {len(shared)} {a} prompt(s) share a fingerprint with {b}; "
                               f"refusing to train (leak)")
    return {split: len(fps) for split, fps in prints.items()}


def check_prompts(tokenizer, tasks: Sequence[Task], chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> int:
    """Refuse unless every task's template-tokenised prompt equals ``chat.encode_prompt``'s ids in ``chat_format``.

    Runs ``chat.assert_prompt_equivalent`` on each task in the
    model's format and names the first task that differs. Returns how many were checked.
    """
    for task in tasks:
        try:
            chat.assert_prompt_equivalent(tokenizer, task.messages, chat_format)
        except chat.ChatFormatError as err:
            raise RLInputError(f"task {task.task_id}: TRL would prompt with other ids than SFT encoded ({err})") from None
    return len(tasks)


def check_trainer_prompts(trainer, tokenizer, tasks: Sequence[Task], batch: int,
                          chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> int:
    """Run the prompt comparison again through TRL's own tokenising method, in batches.

    ``check_prompts`` reproduces TRL's call; this one IS TRL's call (``_tokenize_prompts``,
    trl 1.18.2), so any argument the trainer adds (a template override, template kwargs,
    tools) is covered too.
    """
    for start in range(0, len(tasks), batch):
        chunk = tasks[start : start + batch]
        theirs, _, _ = trainer._tokenize_prompts([task.messages for task in chunk])
        for task, ids in zip(chunk, theirs, strict=True):
            if list(ids) != chat.encode_prompt(tokenizer, task.messages, chat_format):
                raise RLInputError(f"task {task.task_id}: the trainer's prompt ids differ from chat.encode_prompt's")
    return len(tasks)


def dev_subset(tasks: Sequence[Task], size: int, seed: int) -> list[Task]:
    """A fixed seeded subset of dev tasks, in dev order; refuses a size larger than the split."""
    if size > len(tasks):
        raise RLInputError(f"dev subset of {size} asked for, but the environment has {len(tasks)} dev tasks")
    chosen = sorted(random.Random(seed).sample(range(len(tasks)), size))
    return [tasks[i] for i in chosen]


def task_rows(tasks: Sequence[Task]) -> list[dict]:
    """One row per training task, in task order: its chat messages (TRL's ``prompt``) and its id (for the reward)."""
    return [{rl_policy.RL_PROMPT_COLUMN: list(t.messages), rl_policy.RL_TASK_ID_COLUMN: t.task_id} for t in tasks]


def stream_dataset(tasks: Sequence[Task], *, seed: int, steps: int, prompts_per_step: int):
    """The training dataset: one row per position of the run's prompt stream, each with its position.

    Row ``i`` is the task the stream (``PromptStream``) puts at position ``i``, with ``rl_policy.STREAM_POSITION_COLUMN``
    holding ``i`` (``cards.stream_rows``), over the run's ``steps`` x ``prompts_per_step`` positions. So a row says where
    in the run it sits: what keys its completions' draws and what the trainer's sampler (``cards.ShareSampler``) orders,
    on any number of cards, a prompt that appears twice in a step at an epoch boundary holding two positions. The
    columns reach generation and the reward function as TRL passes every column (``remove_unused_columns`` is off;
    ``EnvReward`` reads the task id). A recipe whose training prompts cannot fill one step without repeating a prompt
    inside it is refused in one line.
    """
    from datasets import Dataset

    if len(tasks) < prompts_per_step:
        raise RLInputError(f"{len(tasks)} training prompts cannot fill one step of {prompts_per_step} without "
                           f"repeating a prompt inside it")
    rows = cards.stream_rows(task_rows(tasks), PromptStream(len(tasks), seed), steps=steps, prompts_per_step=prompts_per_step)
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------------------
# The reward
# ---------------------------------------------------------------------------------------


def end_token_ids(tokenizer, generation_config) -> list[int]:
    """The ids that end a completion, resolved exactly as TRL 1.18.2 resolves them.

    Every EOS the model's generation config declares, with the tokenizer's EOS first when
    the config does not list it (``GRPOTrainer.__init__``). ``check_trainer`` compares this
    with the trainer's own list, so the reward and the sampler agree on what "finished" is.
    """
    from ludus_core.generate import model_end_token_ids  # one home, shared with the evaluator

    return model_end_token_ids(tokenizer, generation_config)


def finished(ids: Sequence[int], end_ids: Sequence[int]) -> bool:
    """True when a completion's last id is an end token (it did not hit the token limit)."""
    return len(ids) > 0 and ids[-1] in end_ids


def completion_text(tokenizer, ids: Sequence[int]) -> str:
    """A completion's text as the evaluator decodes it: its ids with special tokens removed."""
    return tokenizer.decode(list(ids), skip_special_tokens=True)


def reward_metrics(scores: Sequence[Score], finished_flags: Sequence[bool]) -> dict[str, float]:
    """Shares over one batch of scored completions: each ``how``, correct, finished.

    Every ``how`` value is reported, zeros included, so the shares always sum to one.
    """
    n = len(scores)
    counts = Counter(score.how for score in scores)
    metrics = {f"env/how_{how}": counts.get(how, 0) / n for how in HOW_VALUES}
    metrics["env/correct"] = sum(score.correct for score in scores) / n
    metrics["env/finished"] = sum(finished_flags) / n
    return metrics


class EnvReward:
    """TRL reward function: each completion scored by the environment, nothing else.

    TRL calls it with every dataset column (``task_id`` among them) and the completions'
    token ids; the text is decoded here from those ids (``completion_text``), not taken from
    TRL's own decoding, so the reward reads exactly what the evaluator would. Shares of each
    ``how`` go to TRL's metric log (``log_metric``), which averages them per logging step.
    A reward outside 0..1 breaks the Env contract and stops the run.
    """

    __name__ = "env_reward"  # TRL logs per-function rewards under this name

    def __init__(self, env, tasks: Sequence[Task], tokenizer, end_ids: Sequence[int]):
        self.env = env
        self.tasks = {task.task_id: task for task in tasks}
        self.tokenizer = tokenizer
        self.end_ids = list(end_ids)

    def score(self, task_id: str, ids: Sequence[int]) -> tuple[Score, bool]:
        """One completion's score and whether it finished."""
        done = finished(ids, self.end_ids)
        result = self.env.score(self.tasks[task_id], completion_text(self.tokenizer, ids), finished=done)
        if not 0.0 <= result.reward <= 1.0:
            raise ValueError(f"environment {self.env.name!r} returned reward {result.reward!r} for {task_id}; the contract is 0..1")
        return result, done

    def __call__(self, prompts, completions, completion_ids, **columns) -> list[float]:
        task_ids = columns[rl_policy.RL_TASK_ID_COLUMN]
        scored = [self.score(task_id, ids) for task_id, ids in zip(task_ids, completion_ids, strict=True)]
        log_metric = columns.get("log_metric")
        if log_metric is not None:
            for name, value in reward_metrics([s for s, _ in scored], [f for _, f in scored]).items():
                log_metric(name, value)
        return [score.reward for score, _ in scored]


# ---------------------------------------------------------------------------------------
# Data order and the trainer
# ---------------------------------------------------------------------------------------


def planned_steps(train: rl_config.RLTrainConfig, n_prompts: int) -> int:
    """The run's optimizer steps: ``max_steps`` when set, else ceil(epochs x prompts / prompts per step).

    Nothing is dropped, so a recipe of e epochs runs
    exactly as many steps as its prompts fill, the last one completed from the next epoch's
    order. The arithmetic is exact, on the number as configured: ``Fraction(str(epochs))``
    (0.3 is 3/10, not the float 0.299999...), so 0.3 epochs of 10 prompts at 1 a step is 3
    steps, not 4, and no rounding constant can swallow a real fraction (1e-12 epochs is
    still 1 step; 0.50000000005 of 8 prompts at 4 a step is 2). A positive budget gives at
    least one step.
    """
    if train.max_steps > 0:
        return train.max_steps
    return max(1, math.ceil(Fraction(str(train.epochs)) * n_prompts / train.prompts_per_step))


class PromptStream:
    """The run's prompt order: a seeded permutation per epoch, the epochs one after another.

    Position ``i`` of the stream is prompt ``order(i // N)[i % N]`` (N prompts), where
    epoch ``e``'s order is ``randperm(N)`` seeded with ``seed * EPOCH_SEED_STRIDE + e``. So the
    stream is a function of the seed and the position only: a resumed run, in any epoch,
    reads exactly the prompts an uninterrupted run would, and a step that straddles an epoch
    boundary takes its last prompts from the next epoch's order. At such a step a
    prompt can appear twice (once from each epoch); every other step holds distinct prompts.
    """

    def __init__(self, n_prompts: int, seed: int):
        self.n_prompts = n_prompts
        self.seed = seed
        self._orders: dict[int, list[int]] = {}

    def epoch_order(self, epoch: int) -> list[int]:
        """One epoch's permutation of the prompt indices."""
        import torch

        if epoch not in self._orders:
            generator = torch.Generator().manual_seed(self.seed * policy.EPOCH_SEED_STRIDE + epoch)
            self._orders[epoch] = torch.randperm(self.n_prompts, generator=generator).tolist()
        return self._orders[epoch]

    def positions(self, start: int, count: int) -> list[int]:
        """The prompts at stream positions ``start`` .. ``start + count - 1``."""
        return [self.epoch_order(i // self.n_prompts)[i % self.n_prompts] for i in range(start, start + count)]


def grpo_arguments(rl: rl_config.RLConfig, hardware: rl_config.RLHardware, run: runs.Run, plan: cards.CardsPlan, steps: int):
    """TRL's GRPOConfig for this run: the shared run arguments plus the recipe, the plan and the step count.

    ``steps`` is ``planned_steps``: it is passed as ``max_steps``, so the Trainer runs the
    prompt stream as one epoch of exactly that many optimizer steps. The batch settings are the
    plan's (``CardsPlan.trl_arguments``): the micro-batch and the accumulation per card, the
    generation batch counted over every card, as TRL 1.18.2 counts it.

    Every GRPO setting the design fixes is passed explicitly, never left to a library default
    (TRL 1.18.2 defaults loss_type to "dapo", bf16 to on and activation checkpointing to on).
    """
    from trl import GRPOConfig

    train = rl.train
    return GRPOConfig(
        **common().run_arguments(hardware, run, seed=train.seed, log_every_steps=train.log_every_steps),
        **plan.trl_arguments(),
        num_train_epochs=1,  # the prompt stream spans every data epoch (stream_dataset, cards.ShareSampler)
        max_steps=steps,
        learning_rate=train.learning_rate,
        lr_scheduler_type=train.lr_scheduler,
        warmup_steps=train.warmup_ratio,  # transformers 5.23: a float in [0, 1) is a ratio
        weight_decay=train.weight_decay,
        max_grad_norm=train.max_grad_norm,
        temperature=train.temperature,
        top_p=rl_policy.RL_TOP_P,
        top_k=rl_policy.RL_TOP_K,
        max_completion_length=train.max_new_tokens,
        epsilon=train.clip,
        loss_type=train.loss_type,
        scale_rewards=train.scale_rewards,
        beta=rl_policy.RL_KL_COEF,
        num_iterations=rl_policy.RL_NUM_ITERATIONS,
        use_vllm=rl_policy.RL_USE_VLLM,
        mask_truncated_completions=False,  # a truncated completion scores 0 and is trained on as such
        remove_unused_columns=False,  # the reward function needs the task_id column
        shuffle_dataset=True,
        include_num_input_tokens_seen="no",  # TRL counts prompt and completion tokens itself
        log_completions=False,
        # The loss is watched (rl_policy.RL_WATCHED_LOG_KEYS): log a non-finite step's loss as it is, not as its window's
        # mean (a finite loss is added the same way either way).
        logging_nan_inf_filter=policy.LOG_NONFINITE_LOSS_FILTERED,
        # With several workers buffers are not broadcast (each keeps its own constant buffers); a model whose
        # buffers training changes is refused on several workers (check_buffers_on_cards, stage.refuse_changing_buffers).
        ddp_broadcast_buffers=rl_policy.RL_SEVERAL_WORKERS_BROADCAST_BUFFERS,
    )


def trainer_class():
    """The library's GRPO trainer class (built on first use: importing trl is slow and pulls in torch)."""
    global _TRAINER_CLASS
    if _TRAINER_CLASS is None:
        from trl import GRPOTrainer

        class LudusGRPOTrainer(common().StageTrainerMixin, GRPOTrainer):
            """GRPOTrainer with the library's stage mixin, the run's prompt order on any number of cards, keyed draws and no telemetry.

            ``ludus_core.stage.StageTrainerMixin`` first in the bases:
            every step's end agreed by all workers before the Trainer logs and saves, a worker whose checkpoint holds no
            random-state file of its own saying so on a resume, and stamp-safe saves. With one worker there is
            no other worker to agree with.

            The training dataset is the run's prompt stream by position (``stream_dataset``), and the
            sampler (``cards.ShareSampler``) yields its positions so that every worker is handed its
            ``step_share`` of every step: accelerate's ``BatchSamplerShard``, which the Trainer puts
            around the dataloader, gives worker ``w`` the ``w``-th of every N batches, and TRL's
            dataloader batch is one card's generation batch. With one worker it yields the stream's
            positions in order. The run is one Trainer epoch of ``max_steps`` optimizer steps, and
            a resume skips whole batches, which re-reads the same positions on any number of workers.
            TRL 1.18.2 sends a usage ping from its trainer's constructor; this library makes no external
            sends, so that method does nothing here. The logged spread of the rewards is the whole step's
            (``reward_spread``), not TRL's average over generate calls.
            """

            def __init__(self, *args, plan, token_sampler, **kwargs):
                self.plan = plan
                self.token_sampler = token_sampler  # how a generate call of training draws its tokens (ludus_rl.sampling)
                self._draw_keys = None  # the rows' keys of the generate call about to be made
                self._call_rewards = None  # the generate call's rewards, every process's (TRL gathers them)
                super().__init__(*args, **kwargs)
                self._reward_spread = reward_spread.StepRewardSpread(self.reward_func_names, self.reward_weights.tolist())

            def _send_telemetry(self):
                return None

            def _generate_and_score_completions(self, inputs):
                """Note each row's key (its stream position and sample index) for the generate call TRL makes now; then
                give the step's logged reward spread the whole step's rows."""
                self._call_rewards = None
                try:
                    self._draw_keys = sampling.row_keys(inputs)
                    sampling.check_whole_groups(self._draw_keys, self.num_generations)  # never a split group
                    output = super()._generate_and_score_completions(inputs)
                finally:
                    self._draw_keys = None
                if self.model.training and self._call_rewards is not None:
                    self._reward_spread.after_call(self.state.global_step, self._call_rewards.tolist(),
                                                   self._metrics["train"])
                self._call_rewards = None
                return output

            def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
                """TRL's rewards of a generate call, gathered from every process (trl 1.18.2 returns them gathered),
                kept for the step's logged spread."""
                rewards = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
                self._call_rewards = rewards.detach().float().cpu()
                return rewards

            def _generate_single_turn(self, prompt_ids, *args, **kwargs):
                """TRL's own generate call, made inside the run's sampler (``ludus_rl.sampling``: keyed in every run)."""
                keys = self._draw_keys
                if keys is None or len(keys) != len(prompt_ids):
                    raise RuntimeError(f"a generate call of {len(prompt_ids)} rows has {len(keys or ())} keys: TRL's "
                                       f"generation path is not the one this stage was built on (trl 1.18.2)")
                with self.token_sampler.drawing(self, keys):
                    return super()._generate_single_turn(prompt_ids, *args, **kwargs)

            def _get_train_sampler(self, dataset=None):
                return cards.ShareSampler(self.plan, steps=self.args.max_steps,
                                          repeat_count=self.num_iterations * self.args.steps_per_generation)

        _TRAINER_CLASS = LudusGRPOTrainer
    return _TRAINER_CLASS


_TRAINER_CLASS = None


def check_trainer(trainer, plan: cards.CardsPlan, rl: rl_config.RLConfig, end_ids: Sequence[int]) -> dict:
    """Read the built trainer's effective settings back and refuse any that differ from the plan.

    Returns them, for provenance. The end-token check matters most: TRL ends a completion at
    every EOS id the model's generation config declares, and "finished" must mean the same
    thing to TRL as to the reward.
    """
    args = trainer.args
    effective = {
        "eos_token_ids": list(trainer.eos_token_ids),
        "reference_model": trainer.ref_model is not None,
        "beta": trainer.beta,
        "loss_type": trainer.loss_type,
        "scale_rewards": trainer.scale_rewards,
        "epsilon_low": trainer.epsilon_low,
        "epsilon_high": trainer.epsilon_high,
        "num_iterations": trainer.num_iterations,
        "num_generations": trainer.num_generations,
        "use_vllm": trainer.use_vllm,
        "temperature": trainer.temperature,
        "top_p": trainer.top_p,
        "top_k": trainer.top_k,
        "max_completion_length": trainer.max_completion_length,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "generation_batch_size": args.generation_batch_size,
        "steps_per_generation": args.steps_per_generation,
        "bf16": args.bf16,
        "activation_checkpointing": args.activation_checkpointing,
    }
    expected = {
        "eos_token_ids": list(end_ids),
        "reference_model": False,
        "beta": rl_policy.RL_KL_COEF,
        "loss_type": rl.train.loss_type,
        "num_iterations": rl_policy.RL_NUM_ITERATIONS,
        "num_generations": rl.train.samples_per_prompt,
        "use_vllm": rl_policy.RL_USE_VLLM,
        "per_device_train_batch_size": plan.micro_batch,
        "gradient_accumulation_steps": plan.gradient_accumulation_steps,
        "generation_batch_size": plan.generation_batch * plan.workers,  # TRL's counts every card
        "steps_per_generation": plan.steps_per_generation,
    }
    wrong = {key: (effective[key], want) for key, want in expected.items() if effective[key] != want}
    if wrong:
        raise RLInputError(f"the trainer was built with other settings than planned: {wrong}")
    sampling.check_sampling_settings({"top_p": trainer.top_p, "top_k": trainer.top_k, "min_p": trainer.min_p,
                                      "repetition_penalty": trainer.repetition_penalty})  # what it would sample with
    return effective


# ---------------------------------------------------------------------------------------
# Dev monitoring
# ---------------------------------------------------------------------------------------


def dev_summary(step: int, scores: Sequence[Score], completions: Sequence) -> dict:
    """The dev record for one evaluation: accuracy, mean reward, the share of each ``how``, finish rate."""
    n = len(scores)
    counts = Counter(score.how for score in scores)
    return {
        "step": step,
        "n": n,
        "accuracy": sum(score.correct for score in scores) / n,
        "mean_reward": sum(score.reward for score in scores) / n,
        "how": {how: counts.get(how, 0) / n for how in HOW_VALUES},
        "unfinished": sum(not c.finished for c in completions) / n,
        "mean_tokens": sum(c.n_tokens for c in completions) / n,
    }


def resolve_generate() -> Callable:
    """``ludus_core.generate.generate_chat``, or a refusal saying it is not importable here."""
    try:
        from ludus_core.generate import generate_chat
    except ImportError as err:
        raise RLInputError(f"dev monitoring needs ludus_core.generate.generate_chat, which is not importable ({err}); "
                           f"set rl.dev.every_steps=0 to run without it") from None
    return generate_chat


def common():
    """``ludus_core.stage``, imported on first use (after admission: it imports torch)."""
    from ludus_core import stage as module

    return module


def dev_prompt_encoder(policy_tokenizer: PolicyTokenizer):
    """How dev monitoring prompts the model, chosen by its origin: this library's encoder in the model's format for a model
    in one of this library's formats (exactly SFT's ids), the model's own template for a foreign one."""
    if not policy_tokenizer.ludus:
        return chat.encode_with_own_template
    return format_encoder(policy_tokenizer.chat_format)


def format_encoder(chat_format: str):
    """``chat.encode_prompt`` in ``chat_format``, as ``generate_chat``'s ``encode_prompt(tokenizer, messages)`` takes it.

    For ChatML, the library's default format, ``chat.encode_prompt`` itself (looked up on ``chat``
    now), so a ChatML run is handed that very function. For another format, a
    ``functools.partial`` that keeps the encoder's own name, so what a caller records of the
    encoder it was handed still names ``encode_prompt``.
    """
    if chat_format == policy.DEFAULT_CHAT_FORMAT:
        return chat.encode_prompt
    return functools.update_wrapper(functools.partial(chat.encode_prompt, chat_format=chat_format), chat.encode_prompt)


def dev_score(env, task: Task, completion) -> Score:
    """A dev completion's score: the environment's, or nothing counting when its prompt was too long to generate."""
    verdict = env.score(task, completion.text, finished=completion.finished)
    if getattr(completion, "prompt_too_long", False):
        from ludus_rl.eval.run import not_scored

        return not_scored(verdict)
    return verdict


def make_dev_monitor(run, env, tasks, tokenizer, generate, rl: rl_config.RLConfig, batch_size: int, flags,
                     encode_prompt=None, end_ids=None):
    """The dev-monitoring callback (built on first use: TrainerCallback comes from transformers).

    ``flags`` is the run's ``ludus_core.stage.StepFlags``: what a step's end was agreed on (its stop) and where the dev
    plateau is raised (``rl_policy.RL_DEV_PLATEAU_FLAG``, registered by ``_train``).
    """
    from transformers import TrainerCallback

    class DevMonitor(TrainerCallback):
        """Greedy completions on the fixed dev subset, scored by the environment, into metrics.jsonl.

        Runs at step 0 of a fresh run, every ``dev.every_steps`` optimizer steps and at the
        last step, through ``generate_chat`` with the prompt encoder the model's origin calls
        for, the task ids (for seeding) and the same end tokens training uses. A step at which a stop was agreed is
        skipped (the stop must not wait for an evaluation) and evaluated when the run resumes there; with several
        workers the stop read is the one every worker agreed at the head of the step's end (``flags.agreed_stop``), so
        the evaluation's gather is entered by every worker or by none. With
        several workers the dev subset is shared out: each worker generates its contiguous block
        (``cards.dev_block``, a split that allows a remainder) with its card's generation batch, the blocks' records
        are gathered to every worker (``ludus_core.agree.gather``), and every worker then holds the whole evaluation in
        dev order, makes the same record and the same plateau verdict; the first writes it. Greedy decoding makes an
        item's result independent of where it runs, so the record and the per-item file are the same for every number
        of workers. Generation runs inside ``torch.random.fork_rng``, so monitoring never moves the RNG of the process.
        Each evaluation's per-item completions go to ``dev/step-<N>.jsonl``; the record
        also enters the Trainer's log history, which checkpoints carry. With ``dev.patience``
        above 0, an evaluation after an optimizer step that leaves the run on a dev plateau
        (``plateau.reached``) ends training there: the plateau flag is raised, and the library ends training at that
        step's agreement in every worker, with no checkpoint (a stage never sets the trainer's stop itself;
        the flag is registered without one, as the run goes on to ``final/``), and the run closes ``done``
        (``dev_plateau_stop``). With ``dev.patience`` 0 nothing here is different.
        """

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            step = state.global_step
            if (step == 0 or step % rl.dev.every_steps == 0) and not self.evaluated(state, step):
                self.evaluate(state, model)
            return control

        def on_step_end(self, args, state, control, model=None, **kwargs):
            step = state.global_step
            last = step >= state.max_steps
            if flags.agreed_stop is not None and not last:
                return control  # evaluated on resume (on_train_begin) instead of delaying the stop
            if step % rl.dev.every_steps == 0 or last:
                self.evaluate(state, model)
                if plateau.reached(plateau.dev_accuracies(state.log_history), rl.dev.patience, rl.dev.min_delta):
                    flags.raise_flag(rl_policy.RL_DEV_PLATEAU_FLAG)  # agreed at this step's end: training ends there
            return control

        @staticmethod
        def evaluated(state, step: int) -> bool:
            return any(entry.get("dev_step") == step for entry in state.log_history)

        def evaluate(self, state, model):
            import torch

            from ludus_core import agree, workers

            block = tasks[cards.dev_block(len(tasks), workers.worker_rank(), workers.worker_count())]
            device = next(model.parameters()).device
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            results = []
            if block:
                with torch.random.fork_rng(devices=devices):
                    results = generate(model, tokenizer, [task.messages for task in block], max_new_tokens=rl.dev.max_new_tokens,
                                       batch_size=batch_size, num_samples=1, temperature=0.0, seed=rl.dev.seed,
                                       ids=[task.task_id for task in block], encode_prompt=encode_prompt, end_ids=end_ids)
            mine = [samples[0] for samples in results]
            parts = agree.gather((mine, [dev_score(env, task, c) for task, c in zip(block, mine, strict=True)]))
            completions = [c for part, _ in parts for c in part]
            scores = [score for _, part in parts for score in part]
            record = dev_summary(state.global_step, scores, completions)
            if runs.is_writer():
                write_dev_items(run, state.global_step, tasks, completions, scores)
            state.log_history.append({"dev_step": state.global_step, "dev_accuracy": record["accuracy"],
                                      "dev_mean_reward": record["mean_reward"]})
            runs.append_metrics(run, {"kind": "dev", **record})

    return DevMonitor()


def write_dev_items(run: runs.Run, step: int, tasks, completions, scores) -> Path:
    """Per-item dev outputs of one evaluation, so every dev number can be recomputed (stays in runs/)."""
    folder = run.path / rl_policy.RL_DEV_DIR
    folder.mkdir(exist_ok=True)
    path = folder / f"step-{step:06d}.jsonl"
    with open(path, "w") as fh:
        for task, c, s in zip(tasks, completions, scores, strict=True):
            fh.write(json.dumps({"task_id": task.task_id, "text": c.text, "finished": c.finished, "n_tokens": c.n_tokens,
                                 "stop_reason": getattr(c, "stop_reason", None),
                                 "prompt_too_long": getattr(c, "prompt_too_long", False),
                                 "reward": s.reward, "correct": s.correct, "parsed": s.parsed, "how": s.how,
                                 "lenient_correct": s.lenient_correct, "lenient_how": s.lenient_how}) + "\n")
    return path


# ---------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------


@dataclass
class Injected:
    """What a caller may supply instead of the defaults: tests use these, the CLI never does."""

    env: object | None = None  # default: registry.make(recipe env)
    generate: Callable | None = None  # default: ludus_core.generate.generate_chat
    extra_callbacks: Sequence = field(default_factory=tuple)
    sampler: object | None = None  # default: sampling.for_run (keyed); a comparison hands sampling.LibrarySampling
    # The test-only seam for several workers on the cpu (never a profile key): the
    # cards the run is handed in place of admission's (ludus_core.testing.cpu_workers), the module each worker runs
    # (the default names a worker module this snapshot does not ship, so a run on several cards cannot start from it)
    # and what the workers' environment adds (the test's PYTHONPATH).
    cards: Sequence | None = None
    worker_module: str = "ludus_rl.worker"
    worker_env: dict = field(default_factory=dict)


def run_rl(
    sections: RLSections,
    name: str,
    *,
    runs_root: str | Path = "runs",
    results_root: str | Path = "results",
    injected: Injected | None = None,
    free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
    validated: StartInputs | None = None,
) -> RLOutcome:
    """Start a fresh RL run from a chat model and train it to the end or to a requested stop.

    ``validated`` is what the command's validation phase built from ``sections``
    (``validate_start``); a caller without one (a program calling the stage directly, a test) gets the same
    checks here, before anything is created. Then the run phase: admission, the run directory,
    and training from the validated tokenizer and verdict, which are not decided again.
    """
    lora_stage.refuse_unsupported_qlora(sections)  # a QLoRA recipe: one CUDA card, before validation's reads and admission
    validated = validated if validated is not None else validate_start(sections)
    injected = injected or Injected()
    cards_admitted = admit(sections.hardware, admission_path(runs_root), free_bytes, injected)
    if len(cards_admitted) == 1:  # one card: the stage runs here, in this process
        return start(sections, name, runs_root, results_root, injected, free_bytes, validated.policy, cards_admitted[0])
    batch_plan(sections.rl.train, sections.hardware, workers=len(cards_admitted))  # the seam's count, refused before anything
    check_buffers_on_cards(sections.init, len(cards_admitted))  # before any run exists
    prepared = prepare(sections, injected, policy=validated.policy)  # the command readies the data
    readied = Readied(input_fingerprints(sections, prepared), prepared.prompts_checked)
    run_id = runs.claim_run_id(STAGE, name, runs_root=runs_root)  # the command names the run
    handoff = Handoff(START, config.to_dict(sections.merged()), name, str(Path(runs_root).absolute()),
                      str(Path(results_root).absolute()), None, device_records(cards_admitted), readied.to_dict())
    return hand_off(cards_admitted, handoff, Path(runs_root) / run_id, injected)


def start(sections: RLSections, name: str, runs_root, results_root, injected: Injected, free_bytes,
          policy: PlannedPolicy | None, device, readied: "Readied | None" = None) -> RLOutcome:
    """Open a fresh run and train it, in this process: the one card's run, or one worker's part of a run on several.

    ``device`` is the card (or the cards, in a worker) provenance records. In a worker the run's name is the one the
    command handed it (``runs.handed_run_id``): the first worker creates the run, every other one waits for it and
    writes nothing (``runs.is_writer``); ``readied`` is what the command readied.
    """
    lora_stage.require_runtime(sections)  # after admission, before the run exists: a LoRA recipe's imports
    provenance = (runs.collect_provenance(sections.merged(), device=device, seed=sections.rl.train.seed, repo_dir=REPO_ROOT)
                  if runs.is_writer() else {})
    run = runs.new(STAGE, name, sections.merged(), runs_root=runs_root, provenance=provenance)
    with runs.lock(run.path):
        return _train(run, sections, None, results_root, injected, free_bytes, policy=policy, readied=readied)


def admit(hardware, path: Path, free_bytes, injected: "Injected") -> tuple:
    """Admit the run: every card its profile names, each by the guard's own rule.

    One card (or the cpu) is ``guards.admit_run``; several are ``guards.admit_cards``, in the
    command's own process before any worker or torch. A test hands the cards itself (``Injected.cards``),
    after the profile's own admission (the disk, for the cpu profile it runs on).
    """
    if injected.cards:
        guards.admit_run(hardware, path, free_bytes=free_bytes)
        return tuple(injected.cards)
    if config.worker_count(hardware) == 1:
        return (guards.admit_run(hardware, path, free_bytes=free_bytes),)
    return tuple(guards.admit_cards(hardware, path, free_bytes=free_bytes))


def device_records(cards_admitted: Sequence) -> list[dict]:
    """The admitted cards as plain records, in order: what the workers are handed and provenance keeps."""
    return [asdict(card) for card in cards_admitted]


def device_record(device) -> dict | list[dict]:
    """A segment's card as provenance keeps it: one record, or the list of every card a run on several holds, in order."""
    return device_records(device) if isinstance(device, (list, tuple)) else asdict(device)


START, RESUME = "start", "resume"  # the two kinds of hand-off


@dataclass(frozen=True)
class Readied:
    """What the command readied before any worker started.

    The fingerprints of the inputs it built and checked (``input_fingerprints``: the initial model's files, the
    tokenizer, its template and origin, the generation config, the environment's configuration, data and tasks) and
    how many training prompts it checked against SFT's encoding. A worker builds nothing new: it loads the same data
    and refuses when its inputs' fingerprints are not these (``prepare``).
    """

    fingerprints: dict
    prompts_checked: int | None

    def to_dict(self) -> dict:
        return {"fingerprints": self.fingerprints, "prompts_checked": self.prompts_checked}


@dataclass(frozen=True)
class Handoff:
    """What the command hands each of its workers, as one JSON argument to the worker module (not part of this snapshot).

    ``kind`` is ``START`` or ``RESUME``; ``sections`` the run's sections as its ``config.yaml`` holds them (for a
    resume, this segment's: the stored recipe and model with the segment's hardware profile); ``name``, ``runs_root``
    and ``results_root`` where it goes; ``run_dir`` the run a resume continues; ``cards`` the admitted cards, for
    provenance; ``readied`` what the command readied (``Readied.to_dict``).
    """

    kind: str
    sections: dict
    name: str | None
    runs_root: str
    results_root: str
    run_dir: str | None
    cards: list
    readied: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self))


@dataclass(frozen=True)
class Handed:
    """A worker's validated hand-off: the sections and the policy its validation rebuilt, and what was readied."""

    handoff: Handoff
    sections: RLSections
    policy: PlannedPolicy
    readied: Readied


@dataclass(frozen=True)
class OnWorkers:
    """A run handed to several workers: its directory and how they ended (``ludus_core.workers.WorkersEnded``).

    The command has said how they ended (``runs.record_workers_end``: a refusal's line once, from the record) and the
    first worker printed the run's line; ``exit_code`` is the command's.
    """

    run_dir: Path
    ended: object

    @property
    def exit_code(self) -> int:
        return self.ended.exit_code


def hand_off(cards_admitted: Sequence, handoff: Handoff, run_dir: Path, injected: "Injected") -> OnWorkers:
    """Start one worker per card on the run the command named and wait for them.

    ``ludus_core.workers.run_workers`` starts ``python -m <worker module> <hand-off>`` once per card under the
    refusal contract and ends every worker before it returns; ``runs.record_workers_end`` then says how they ended,
    once, and records it in the run when the first worker could not.
    """
    from ludus_core import workers

    env = {**runs.worker_environment(run_dir.name), **injected.worker_env}
    ended = workers.run_workers(cards_admitted, injected.worker_module, [handoff.to_json()], env=env, say=False)
    runs.record_workers_end(run_dir, ended)
    return OnWorkers(run_dir, ended)


def read_handoff(argv: Sequence[str]) -> Handed:
    """A worker's validation (phase 1, nothing created): its hand-off read, its sections and the model's policy rebuilt.

    The sections are rebuilt by the library's one builder, as a run's stored ``config.yaml`` is (``sections_from``);
    a fresh run's tokenizer, origin verdict and generation config are read from the model as the command's validation
    read them (``plan_policy``), a resume's from the run's own copies (``frozen_policy``).
    """
    if len(argv) != 1:
        raise RLInputError(f"a worker takes one argument, the command's hand-off, not {len(argv)}")
    raw = json.loads(argv[0])
    handoff = Handoff(**raw)
    sections = sections_from(handoff.sections, "the command's hand-off")
    policy = plan_policy(sections.init) if handoff.kind == START else frozen_policy(runs.Run(Path(handoff.run_dir).name,
                                                                                               Path(handoff.run_dir)))
    readied = Readied(handoff.readied["fingerprints"], handoff.readied["prompts_checked"])
    return Handed(handoff, sections, policy, readied)


def work(handed: Handed, injected: "Injected | None" = None) -> RLOutcome:
    """A worker's run (phase 2): the stage's own, on the run the command named (the worker module's entry point).

    A fresh run opens it (``start``: the first worker creates it); a resume continues it (``resume_locked``). Each
    worker loads the data the command readied and refuses when its inputs are not those.
    """
    handoff = handed.handoff
    injected = injected or Injected()
    cards_handed = [guards.DeviceInfo(**card) for card in handoff.cards]
    if handoff.kind == START:
        return start(handed.sections, handoff.name, handoff.runs_root, handoff.results_root, injected,
                     guards.free_disk_bytes, handed.policy, cards_handed, readied=handed.readied)
    run_dir = Path(handoff.run_dir)
    with runs.lock(run_dir):
        return resume_locked(run_dir, handed.sections, handed.policy, handoff.results_root, injected,
                             guards.free_disk_bytes, cards_handed, readied=handed.readied)


def admission_path(runs_root: str | Path) -> Path:
    """Where admission measures free disk for a run under ``runs_root``: the nearest part of it that exists.

    ``guards.admit_run`` makes the folder it measures, so given a runs root that does not exist
    yet, a refused admission (a GPU profile with no card in sight, too little disk) would leave
    that empty folder behind: scratch of a refused step. Its nearest existing ancestor
    is on the same filesystem (a folder that does not exist cannot be a mount point), so the
    measure is the same, and nothing is made until ``runs.new`` makes the run.
    """
    path = Path(runs_root).absolute()
    return next(p for p in (path, *path.parents) if p.exists())


def resume_rl(
    run_dir: str | Path,
    *,
    results_root: str | Path = "results",
    injected: Injected | None = None,
    free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes,
    validated: "ResumeInputs | None" = None,
) -> RLOutcome:
    """Continue a stopped or failed RL run from its newest stamped checkpoint, on its own frozen inputs.

    The run's config, its own tokenizer and generation config (``inputs/``) and the stamped
    checkpoint are what it continues from. Everything else it reads (the initial model
    directory, to build the model before the checkpoint's weights replace them, and the
    environment) is fingerprinted again and compared with what the start recorded; any
    difference is refused before the run is touched (``verify_frozen_inputs``). The resume
    then appends a record of itself to provenance and rewrites nothing the start recorded.

    ``validated`` is what the command's validation phase built (``validate_resume``: the stored
    configuration, the run's own tokenizer with its verdict, and every frozen input that needs no
    data, compared); a caller without one gets the run's stored sections read here. Either way the
    whole comparison runs again under the run's lock, the environment's part included.

    A resume refused in validation
    changes nothing (``validate_resume`` creates and changes nothing, so the run is left exactly
    as it was found, its status included, even a stale ``running`` left by a process that died).
    A resume refused later, in the run phase (a proof about the data fails), is a run the command
    was working on: it holds the lock while it works and records the refusal (a
    ``resume_refused`` record in ``metrics.jsonl``), as the contract's second phase says; the
    status is left as it was, since the run was never reopened.
    """
    run_dir = Path(run_dir)
    if validated is None:
        sections = run_sections(run_dir)
        runs.check_resumable(runs.Run(run_dir.name, run_dir))  # a done run is refused before its lock file is written
        check_init(sections.init)
        policy = None
    else:
        sections, policy = validated.sections, validated.policy
    lora_stage.refuse_unsupported_qlora(sections)  # a QLoRA run continues on one CUDA card too, before admission
    injected = injected or Injected()
    cards_admitted = admit(sections.hardware, run_dir.parent, free_bytes, injected)
    if len(cards_admitted) == 1:  # one card: the stage runs here, in this process
        with runs.lock(run_dir):  # before reopen: a live process must not be resumed under it
            return resume_locked(run_dir, sections, policy, results_root, injected, free_bytes, cards_admitted[0])
    batch_plan(sections.rl.train, sections.hardware, workers=len(cards_admitted))  # the seam's count, refused before anything
    check_buffers_on_cards(sections.init, len(cards_admitted))  # before the workers start
    with runs.lock(run_dir):  # the command readies the data, under the run's lock (a refusal is recorded)
        prepared = verified_for_resume(run_dir, sections, injected, policy)
    readied = Readied(input_fingerprints(sections, prepared), prepared.prompts_checked)
    handoff = Handoff(RESUME, config.to_dict(sections.merged()), None, str(run_dir.parent.absolute()),
                      str(Path(results_root).absolute()), str(run_dir.absolute()), device_records(cards_admitted),
                      readied.to_dict())
    return hand_off(cards_admitted, handoff, run_dir, injected)


def verified_for_resume(run_dir: Path, sections: RLSections, injected: "Injected", policy: "PlannedPolicy | None",
                        readied: "Readied | None" = None) -> "Prepared":
    """A run that may be resumed, its inputs prepared from its own copies and proved unchanged (``verify_frozen_inputs``).

    Called under the run's lock. A refusal here is in the run phase: it is recorded in the run as a
    ``resume_refused`` record, and the run's status is left as it was.
    """
    stopped = runs.Run(run_dir.name, run_dir)
    runs.check_resumable(stopped)
    try:
        return verify_frozen_inputs(stopped, sections, injected, policy=policy, readied=readied)
    except Refusal as err:
        runs.append_metrics(stopped, {"kind": "resume_refused", "reason": str(err)})
        raise


def resume_locked(run_dir: Path, sections: RLSections, policy: "PlannedPolicy | None", results_root, injected: "Injected",
                  free_bytes, device, readied: "Readied | None" = None) -> RLOutcome:
    """Continue the run from its newest stamped checkpoint, under its lock: the one card's resume, or one worker's part.

    The inputs are proved unchanged (``verified_for_resume``), the run reopened, the checkpoints it could not use and
    the resume itself recorded, and this segment appended to provenance with its cards: every write in
    the first worker only (``runs.is_writer``); then the stage trains from the checkpoint.
    """
    lora_stage.refuse_if_base_changed(run_dir, sections)  # a LoRA run's base: the bytes it recorded, before anything
    lora_stage.require_runtime(sections)  # after admission, before the run is touched: a LoRA recipe's imports
    plan = run_disk_plan(sections)  # the disk plan, checked again here
    checkpoint, rejected = disk_plan.choose_checkpoint(run_dir, plan, free_bytes)  # before anything of the run is touched
    prepared = verified_for_resume(run_dir, sections, injected, policy, readied)
    run = runs.reopen(run_dir)
    for path, reason in rejected:
        runs.append_metrics(run, {"kind": "checkpoint_rejected", "checkpoint": str(path), "reason": reason})
    runs.append_metrics(run, {"kind": "resume", "from_checkpoint": str(checkpoint) if checkpoint else None})
    runs.append_provenance(run, rl_policy.RL_RESUMES_KEY, resume_record(checkpoint, sections.hardware, device))
    return _train(run, sections, checkpoint, results_root, injected, free_bytes, prepared=prepared)


def resume_record(checkpoint: Path | None, hardware=None, device=None) -> dict:
    """What a resume appends to provenance: when, from which checkpoint, at which commit of the code, and this segment's
    hardware profile and cards (a run may continue on another number of cards)."""
    record = {
        "time": runs.utc_now().isoformat(),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "git": runs.git_state(REPO_ROOT),
    }
    if hardware is not None:
        record["hardware"] = config.to_dict(hardware)
        record["cards"] = device_record(device)
    return record


def frozen_dir(run: runs.Run) -> Path:
    """Where a run keeps its own copies of the tokenizer and the generation config."""
    return run.path / rl_policy.RL_INPUTS_DIR


def verify_frozen_inputs(run: runs.Run, sections: RLSections, injected: Injected,
                         policy: PlannedPolicy | None = None, readied: "Readied | None" = None) -> "Prepared":
    """Prepare a resume from the run's own copies and refuse unless every input fingerprint is unchanged.

    The start's record (``provenance.json`` ``rl.inputs``) is the reference. The tokenizer and
    the generation config come from ``inputs/`` (their fingerprints prove the copies were not
    edited); the initial model directory's files, the environment's configuration, data
    source and tasks are recomputed from outside. The refusal names every path that differs.
    ``policy`` is the run's own tokenizer and generation config as validation read them
    (``validate_resume``), used as they are; without it they are read from ``inputs/`` here.
    """
    recorded = recorded_inputs(run, sections)
    prepared = prepare(sections, injected, frozen=frozen_dir(run), policy=policy, readied=readied)
    changed = common().changed_inputs(recorded, prepared_fingerprints(sections, prepared))
    if changed:
        raise RLInputError(f"refusing to resume {run.path.name}: its inputs changed since it started: {', '.join(changed)}")
    return prepared


def recorded_inputs(run: runs.Run, sections: RLSections) -> dict:
    """The start's record of its inputs, after refusing a stored configuration that moved since the start.

    Read from ``provenance.json`` (``rl.config`` and ``rl.inputs``); a run without that record
    started before inputs were frozen, and a resume of it is refused: nothing proves it would
    continue the same run.
    """
    start = runs.read_json(run.path / "provenance.json").get("rl") or {}
    check_frozen_config(run, sections, start.get("config"))
    recorded = start.get("inputs")
    if not recorded:
        raise RLInputError(f"{run.path} has no record of its inputs (started before inputs were frozen); cannot prove "
                           f"a resume would continue the same run, so refusing")
    return recorded


@dataclass(frozen=True)
class ResumeInputs:
    """What a resume's validation built from the run directory alone (``validate_resume``)."""

    sections: RLSections
    policy: PlannedPolicy
    status: str  # the run's STATUS before the resume: stopped, failed, or running with no live process


def validate_resume(run_dir: str | Path, hardware: rl_config.RLHardware | None = None) -> ResumeInputs:
    """The validation phase of ``train --resume``: what the run directory proves without data, weights or its lock.

    ``hardware`` is this segment's profile when the resume names one (``train --resume --hardware``: another card or
    another number of cards), else the run's own stored one; the step on its cards is planned
    (``batch_plan``) and refused in one line if it cannot split, as for a fresh run.

    The stored configuration rebuilt (``run_sections``), a run that is not done
    (``runs.check_resumable``), the initial model's files present (``check_init``), the stored
    configuration unmoved since the start (``recorded_inputs``), and the run's own tokenizer and
    generation config read with the origin rule's verdict (``plan_policy`` of ``inputs/``). Then
    every frozen input that needs no data is fingerprinted again and compared with the start's
    record: the initial model's files, the tokenizer, its template and origin, the generation
    config (``changed_inputs_without_data``), and the initial model's configuration checked
    (``check_resumed_model``). The environment's part needs its data and is compared in
    the run, which also repeats all of this under the run's lock. Writes nothing: a resume refused
    here changes nothing, its status included, even a stale ``running``.
    """
    run_dir = Path(run_dir)
    sections = run_sections(run_dir)
    if hardware is not None:
        sections = RLSections(sections.init, sections.rl, hardware)
    lora_stage.refuse_unsupported_qlora(sections)  # a QLoRA run continues on one CUDA card (this segment's profile)
    run = runs.Run(run_dir.name, run_dir)
    runs.check_resumable(run)
    check_init(sections.init)
    batch_plan(sections.rl.train, sections.hardware)
    recorded = recorded_inputs(run, sections)
    lora_stage.refuse_if_base_changed(run_dir, sections)  # a LoRA run's base files, when they are on local disk
    policy = frozen_policy(run)
    changed = changed_inputs_without_data(recorded, sections, policy)
    if changed:
        raise RLInputError(f"refusing to resume {run.path.name}: its inputs changed since it started: {', '.join(changed)}")
    check_resumed_model(sections.init, policy)
    check_buffers_on_cards(sections.init, config.worker_count(sections.hardware))  # this segment's cards
    return ResumeInputs(sections, policy, runs.read_status(run))


def frozen_policy(run: runs.Run) -> PlannedPolicy:
    """A run's own copies of its tokenizer (with the origin rule's verdict) and generation config, from ``inputs/``."""
    frozen = frozen_dir(run)
    return PlannedPolicy(load_policy_tokenizer(PolicySource(path=str(frozen / rl_policy.RL_INPUTS_TOKENIZER))),
                         load_generation_config(frozen / rl_policy.RL_INPUTS_GENERATION))


def check_resumed_model(source: PolicySource, policy: PlannedPolicy) -> None:
    """A resume's model metadata: the initial model's metadata files against the hashes the
    local cache records, its configuration, which builds the model the checkpoint fills, read as JSON (no model is
    built), and the run's own end-of-turn tokens inside its vocabulary (the initial model's input embedding rows, from its weights' header or ``config.json``). A Hub repo the
    cache does not hold is left to the run (``policy_folder``: refused offline), whose weights load is a refusal when
    it fails."""
    folder = policy_folder(source)
    if folder is None:
        return
    model_metadata.check_files(folder, source.location)
    metadata = model_metadata.read_metadata(folder, model_metadata.read_config(folder, source.location), source.location)
    model_metadata.check_end_of_turn(lambda: end_token_ids(policy.tokenizer.tokenizer, policy.generation),
                                     metadata.vocabulary, source.location)


def check_buffers_on_cards(source: PolicySource, workers: int) -> None:
    """Refuse, before any run exists, a run on several cards of a model whose ``config.json`` names a rotary embedding
    that recomputes its frequencies from the length it sees.

    With several workers buffers are not broadcast (``grpo_arguments``' ``ddp_broadcast_buffers``), so each worker would
    keep its own copy of such an embedding's frequencies, changed by what it alone saw, and the steps would differ with
    the number of cards. The run refuses that once the model is built (``stage.refuse_changing_buffers`` in
    ``build_trainer``), after its run folder exists; what ``config.json`` shows (``model_metadata.rope_types``, decided
    by the library's own ``stage.changes_with_length``) is refused here instead, in the library's class and words, by
    the command at validation and again for the cards a run is admitted to. What it cannot show is left to the run's
    refusal: a layer that keeps running statistics is part of a model's code, not of its configuration, and a model the
    run fetches from the Hub has no local ``config.json`` yet. One card is never refused.
    """
    if workers <= 1:
        return
    folder = policy_folder(source)
    if folder is None:
        return
    kinds = model_metadata.rope_types(model_metadata.read_config(folder, source.location))
    changing = [kind for kind in kinds if common().changes_with_length(kind)]
    if changing:
        raise common().ChangingBuffersRefused(
            f"a run on {workers} workers needs a model whose buffers training does not change: "
            f"{source.location}'s config.json names a rotary embedding of type {changing[0]!r}, which recomputes its "
            f"frequencies from the length it sees; the workers do not share buffers, so each would keep its own and the "
            f"steps would differ with the number of cards: train it on one card")


def changed_inputs_without_data(recorded: dict, sections: RLSections, policy: PlannedPolicy) -> list[str]:
    """The paths of the start's input record that differ now, for every input but the environment (which needs data)."""
    current = static_fingerprints(sections, policy.tokenizer, policy.generation)
    return common().changed_inputs({key: recorded.get(key) for key in current}, current)


def check_frozen_config(run: runs.Run, sections: RLSections, recorded: dict | None) -> None:
    """Refuse a resume whose recipe or model no longer resolves to the one the run started with.

    The start records ``config.config_fingerprint`` of every section it reads (the initial
    model, the RL recipe with its environment and options, the hardware profile); here it is
    recomputed from the run's config.yaml and each changed key is named with its recorded and
    its present value. The hardware profile is not compared:
    a run may continue on another card or on another number of cards and takes the same steps on
    the same examples, so a resume compares the recipe, the model and the data, never the profile,
    and each segment's profile and cards are written to the run's provenance (``resume_record``).
    The rule and its message are shared with the SFT stage (``runs.frozen_config_refusal``); this
    stage raises its own error with it.
    """
    refusal = runs.frozen_config_refusal(run, without_hardware(sections.merged()), recorded_without_hardware(recorded))
    if refusal:
        raise RLInputError(refusal)


def without_hardware(merged: dict) -> dict:
    """A run's sections without its hardware profile: what a resume holds to the start's record."""
    return {key: value for key, value in merged.items() if key != "hardware"}


def recorded_without_hardware(recorded):
    """The start's configuration record without its hardware keys; a record of another shape is left as it is (refused)."""
    if not isinstance(recorded, dict) or not isinstance(recorded.get("values"), dict):
        return recorded
    return {**recorded, "values": {key: value for key, value in recorded["values"].items()
                                   if not key.startswith("hardware.")}}


@dataclass
class Prepared:
    """Everything the trainer needs that is not the model, built and checked before it loads."""

    policy_tokenizer: PolicyTokenizer
    env: object
    train_tasks: list
    dev_tasks: list
    generate: Callable | None
    fingerprint_sizes: dict
    prompts_checked: int | None  # None: skipped (a foreign template has no SFT encoding to match)
    generation_config: object = None  # the model's generation config, as the run froze it
    fingerprints: dict | None = None  # input_fingerprints, once computed (prepared_fingerprints)

    @property
    def tokenizer(self):
        return self.policy_tokenizer.tokenizer


def prepare(sections: RLSections, injected: Injected, frozen: Path | None = None,
            policy: PlannedPolicy | None = None, readied: "Readied | None" = None) -> Prepared:
    """Tokenizer, generation config, environment, tasks and the refusals, before any weights load.

    ``policy`` is the tokenizer (with its origin verdict) and generation config the validation
    phase read (``plan_policy``), used as they are, so the run does not decide the origin again.
    Without one, or when validation deferred them (a Hub repo not in the local cache), they are
    read here: a fresh run's from the model it starts from, a resume's (``frozen``, the run's
    ``inputs/``) from the run's own copies.

    In a worker of a run on several cards, ``readied`` is what the command readied before it started the workers:
    the worker loads the same data and builds nothing, its prompt set is the
    one the command checked (so it is not checked again), and its inputs must have the command's fingerprints, or
    it refuses in one line naming what differs.
    """
    rl = sections.rl
    if policy is not None and not policy.deferred:
        policy_tokenizer, generation = policy.tokenizer, policy.generation
    elif frozen is None:  # no validated policy, or a Hub repo validation left to the run: fetched now
        fetched = fetch_policy(lora_stage.prompting_source(sections))  # the input adapter's, with one
        policy_tokenizer, generation = fetched.tokenizer, fetched.generation
    else:
        policy_tokenizer = load_policy_tokenizer(PolicySource(path=str(frozen / rl_policy.RL_INPUTS_TOKENIZER)))
        generation = load_generation_config(frozen / rl_policy.RL_INPUTS_GENERATION)
    env = injected.env if injected.env is not None else make_env(rl)
    sizes = check_disjoint(env)
    train_tasks = env.tasks(rl_policy.RL_TRAIN_SPLIT)
    check_keyed_sampling(rl.train, len(train_tasks))  # the run's last stream position, now that the prompts are counted
    check_stream_length(rl.train, len(train_tasks))  # the epochs' steps now known
    check_prompt_lengths(train_tasks)  # every training prompt as rendered
    if readied is not None:  # the command checked this prompt set before it started the workers
        checked = readied.prompts_checked
    else:
        checked = (check_prompts(policy_tokenizer.tokenizer, train_tasks, policy_tokenizer.chat_format)
                   if policy_tokenizer.ludus else None)
    dev_tasks, generate = [], None
    if rl.dev.every_steps > 0:
        dev_tasks = dev_subset(env.tasks(rl_policy.RL_DEV_SPLIT), rl.dev.size, rl.dev.seed)
        check_prompt_lengths(dev_tasks)
        generate = injected.generate if injected.generate is not None else resolve_generate()
    prepared = Prepared(policy_tokenizer, env, train_tasks, dev_tasks, generate, sizes, checked, generation)
    if readied is not None:
        check_readied(sections, prepared, readied)
    return prepared


def check_readied(sections: RLSections, prepared: Prepared, readied: "Readied") -> None:
    """Refuse, in one line, a worker whose inputs are not the ones its command readied."""
    from ludus_core import workers

    changed = common().changed_inputs(readied.fingerprints, prepared_fingerprints(sections, prepared))
    if changed:
        raise RLInputError(f"worker {workers.worker_rank()} of {workers.worker_count()} built other inputs than its command "
                           f"readied ({', '.join(changed)}): a worker loads the data the command readied and builds none")


def prepared_fingerprints(sections: RLSections, prepared: Prepared) -> dict:
    """``input_fingerprints`` of ``prepared``, computed once (hashing the initial model's files is not free)."""
    if prepared.fingerprints is None:
        prepared.fingerprints = input_fingerprints(sections, prepared)
    return prepared.fingerprints


def load_generation_config(folder: str | Path):
    """A model's generation config (``generation_config.json``) in ``folder``, read locally only.

    ``folder`` is a model directory, a Hub repo's snapshot (``policy_folder``) or a run's own copy.
    """
    from transformers import GenerationConfig

    return GenerationConfig.from_pretrained(str(folder), local_files_only=True)


def freeze_inputs(run: runs.Run, prepared: Prepared, model_config: Path | None = None) -> None:
    """Keep the run's own copies of its tokenizer (with the model's origin record and configuration) and generation config.

    A resume reads these, never the initial model's copies, so an edit to the model
    directory after the start cannot change the run. ``model_config`` is the
    initial model's ``config.json``, copied beside the tokenizer: transformers 5.23 decides the
    class it builds a tokenizer as from it, and OLMo 2's tokenizer files loaded without it
    encode otherwise, so a resume reads the tokenizer the
    start read. None when there is none to copy.
    """
    folder = frozen_dir(run)
    tokenizer_folder = folder / rl_policy.RL_INPUTS_TOKENIZER
    prepared.tokenizer.save_pretrained(str(tokenizer_folder))
    if model_config is not None and model_config.is_file():
        shutil.copyfile(model_config, tokenizer_folder / model_config.name)
    if prepared.policy_tokenizer.origin is not None:
        common().write_model_origin(tokenizer_folder, prepared.policy_tokenizer.origin)
    prepared.generation_config.save_pretrained(str(folder / rl_policy.RL_INPUTS_GENERATION))


def model_config_file(source: PolicySource) -> Path | None:
    """The initial model's ``config.json``: in its directory, or in its Hub snapshot in the local cache; None when absent."""
    folder = policy_folder(source)
    return folder / "config.json" if folder is not None else None


def input_fingerprints(sections: RLSections, prepared: Prepared) -> dict:
    """A fingerprint of every input the run depends on, as the start records it and a resume recomputes it.

    The initial model (a directory: every file's size and SHA-256; a Hub repo: its pinned
    commit), the tokenizer's real encoding state (``chat.tokenizer_fingerprint``, template
    included), the template's kind and hash, the model's origin record, the generation
    config, and the environment (``env_fingerprint``).
    """
    return {**static_fingerprints(sections, prepared.policy_tokenizer, prepared.generation_config),
            "env": env_fingerprint(prepared.env, prepared.train_tasks)}


def static_fingerprints(sections: RLSections, pt: PolicyTokenizer, generation_config) -> dict:
    """The part of ``input_fingerprints`` that needs no data: the initial model, tokenizer, template, origin, generation config."""
    source = sections.init
    return {
        "init": {**source.as_config(), "files": common().fingerprint_files(source.path) if source.path else None},
        "tokenizer": chat.tokenizer_fingerprint(pt.tokenizer, pt.encoding_format),
        "template": {"kind": pt.template, "sha256": pt.template_sha256},
        "origin": pt.origin,
        "generation_config": common().fingerprint_value(generation_config.to_dict()),
        # An input adapter's every file (a LoRA run started from one): frozen and compared on resume like the initial
        # model's; absent otherwise, so a run without one has no adapter key in its fingerprints.
        **({"adapter": lora_stage.adapter_fingerprint(sections)} if lora_stage.input_adapter(sections) else {}),
    }


def env_fingerprint(env, train_tasks: Sequence[Task]) -> dict:
    """The environment as data: its name, its config (options with defaults), its data source and its tasks.

    The training tasks are hashed whole (ids, messages, targets); the dev and test splits
    by their fingerprints only, so no test task is ever asked for.
    """
    env_config = getattr(env, "config", None)
    return {
        "name": env.name,
        "config": config.to_dict(env_config) if env_config is not None else None,
        "source": config.to_dict(getattr(env, "source", None)),
        "train_tasks": common().fingerprint_value([[t.task_id, t.messages, t.target] for t in train_tasks]),
        "split_fingerprints": {split: common().fingerprint_value(sorted(env.fingerprints(split)))
                               for split in (rl_policy.RL_DEV_SPLIT, rl_policy.RL_TEST_SPLIT)},
    }


def _train(run, sections: RLSections, checkpoint, results_root, injected: Injected, free_bytes,
           prepared: Prepared | None = None, policy: PlannedPolicy | None = None,
           readied: "Readied | None" = None) -> RLOutcome:
    """Load, check, train and close the run. Shared by a fresh start and a resume.

    A fresh start prepares its inputs here, keeps its own copies of them and records their
    fingerprints in provenance once (``rl.inputs``, then the rest of ``rl`` when the trainer
    exists). A resume arrives with ``prepared`` already verified against that record and
    writes nothing into it.

    With several workers no worker acts on a stop of its own before the
    workers' group exists: a stop pending while the data and the model load is agreed right after the trainer exists
    (``stage.agree_start``), so no worker trains and the first records the run as stopped before its first step. With
    one worker a stop pending before the model loads ends the run there. The dev plateau is a flag
    of the step's agreement (``rl_policy.RL_DEV_PLATEAU_FLAG``), so a plateau stops every worker at the same step.
    """
    from ludus_core import workers

    plan = run_disk_plan(sections)  # the library's plan (a LoRA run's: its adapter's)
    callbacks = disk_plan.callbacks_for(run, sections.hardware, plan, free_bytes)  # its guard, retention and room
    callbacks.flags.register(rl_policy.RL_DEV_PLATEAU_FLAG)  # the dev plateau, agreed at every step's end
    callbacks.graceful.arm()
    fresh = prepared is None
    several = workers.worker_count() > 1
    try:
        if fresh:
            prepared = prepare(sections, injected, policy=policy, readied=readied)
            if runs.is_writer():  # one writer of the run
                freeze_inputs(run, prepared, model_config_file(sections.init))
                runs.add_provenance(run, {"rl": {"config": config.config_fingerprint(sections.merged()),
                                                 "inputs": prepared_fingerprints(sections, prepared)}})
        if not several and callbacks.graceful.pending():  # stopped while loading: nothing trained, nothing to save
            return _close(run, "stopped", 0, -1, callbacks.stop.reason, results_root, sections, prepared)
        trainer, effective = build_trainer(run, sections, prepared, callbacks, injected,
                                           watchers=(common().NonFiniteStop(rl_policy.RL_WATCHED_LOG_KEYS),),
                                           free_bytes=free_bytes)
        if several:  # across workers: every worker built the same inputs (the group exists now)
            from ludus_core import agree

            agree.same_inputs(prepared_fingerprints(sections, prepared))
        if several:  # a stop pending from set-up is agreed once the group exists, before the first step
            start_stop = common().agree_start(callbacks)
            if start_stop is not None:  # no worker trains; the first records the run as stopped
                return _close(run, "stopped", 0, -1, start_stop, results_root, sections, prepared)
        if fresh and runs.is_writer():  # the start's record, completed once the trainer exists; a resume never touches it
            start = runs.read_json(run.path / "provenance.json")["rl"]
            runs.add_provenance(run, {"rl": {**start, **rl_provenance(sections, prepared, effective),
                                             **training_record(trainer, sections)}})
        elif runs.is_writer() and lora_stage.lora_of(sections) is not None and lora_stage.recorded(run.path) is None:
            start = runs.read_json(run.path / "provenance.json")["rl"]  # a resumed LoRA run whose start never got here
            runs.add_provenance(run, {"rl": {**start, **training_record(trainer, sections)}})
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        step, max_steps = trainer.state.global_step, trainer.state.max_steps
        stopped = common().stop_after_training(trainer, callbacks)  # every worker, before anything else
        if stopped is not None:  # a stop the run's end must answer: its checkpoint is saved, final/ is not written
            return _close(run, "stopped", step, max_steps, stopped, results_root, sections, prepared, trainer)
        common().refuse_non_finite_weights(trainer.model, step=step)  # never stamp one that is not finite
        write_final(trainer, prepared, run)
        stop_reason = dev_plateau_stop(sections.rl.dev, trainer, step, max_steps) or callbacks.stop.reason
        return _close(run, "done", step, max_steps, stop_reason, results_root, sections, prepared, trainer)
    except Refusal as refused:  # the run phase refused on purpose: the run says why, and is not running
        record_refusal(run, refused)
        runs.finish(run, "failed", results_root=results_root)
        raise
    except BaseException:
        runs.finish(run, "failed", results_root=results_root)
        raise
    finally:
        callbacks.graceful.disarm()


def dev_plateau_stop(dev: rl_config.RLDevConfig, trainer, step: int, max_steps: int) -> str | None:
    """``rl_policy.RL_STOP_DEV_PLATEAU`` when training ended before its last step because the dev monitor found a plateau.

    The dev monitor ends training at the evaluation that leaves the run on a plateau (``plateau.reached``
    on the log history's dev accuracies); a run that reached its last step anyway keeps its own
    stop reason. None with ``dev.patience`` 0 (off), so such a run keeps its own stop reason too.
    """
    if dev.patience <= 0 or step >= max_steps:
        return None
    accuracies = plateau.dev_accuracies(trainer.state.log_history)
    return rl_policy.RL_STOP_DEV_PLATEAU if plateau.reached(accuracies, dev.patience, dev.min_delta) else None


def build_trainer(run, sections: RLSections, prepared: Prepared, callbacks, injected: Injected,
                  watchers: Sequence = (), free_bytes: Callable[[str | Path], int] = guards.free_disk_bytes):
    """The model, the GRPO trainer around it, and the read-back checks; returns (trainer, settings).

    ``watchers`` are callbacks that run after the stage's own (a training run's guard that stops
    on a value that is not a number, ``ludus_core.stage.NonFiniteStop``, which must see a step after
    the metrics log has recorded it); the probe passes none.
    """
    rl, hardware = sections.rl, sections.hardware
    plan = run_plan(sections)
    lora = lora_stage.lora_of(sections)
    # A LoRA run compares, around its weights' load, the base's bytes read now and the input adapter it froze (the
    # run's input fingerprints, recorded before anything loaded) with what is there after.
    base_before = lora_stage.base_files_now(sections) if lora is not None else None
    adapter_before = prepared_fingerprints(sections, prepared).get("adapter") if lora is not None else None
    quantization = lora_stage.quantization_of(sections)  # QLoRA: packed as it loads; any other load's call is unchanged
    model = policy_weights(sections.init, hardware.weights_dtype,
                           **({"quantization": quantization} if quantization is not None else {}))
    lora_policy = None
    if lora is None:
        # The loaded policy itself trains in full (no adapter, nothing quantized or frozen), proved before the trainer
        # and its optimizer exist; TRL's reference model (none in this stage) is never examined.
        common().full_parameter_record(model)
    else:
        # A LoRA recipe: the base wrapped once as its adapter policy, proved by identity before the trainer exists
        # (lora_stage.prepare), its base's bytes compared with what the run recorded, and the run's exact disk plan
        # installed from the adapter it holds. TRL is handed the wrapped model with peft_config=None.
        lora_policy = lora_stage.prepare(model, sections, adapter_before=adapter_before, base_before=base_before)
        lora_stage.refuse_if_base_changed(run.path, sections, current=lora_policy.base_files)
        model = lora_policy.model
        from ludus_core import lora as core_lora

        common().install_disk_plan(callbacks, run, disk.lora_plan_for_hardware(hardware, core_lora.adapter_count(model)),
                                   free_bytes=free_bytes)
    common().refuse_random_layers(model)  # on several workers a dropout above zero breaks the equality; one card refuses nothing
    common().refuse_changing_buffers(model)  # nor a part whose buffers training changes (what config.json cannot show)
    if prepared.generation_config is not None:  # the run's own copy, not the model directory's
        # (a LoRA policy's on its base, which PEFT's generate reads; the wrapper reads it from there too)
        (model.get_base_model() if lora_policy is not None else model).generation_config = copy.deepcopy(
            prepared.generation_config)
    end_ids = end_token_ids(prepared.tokenizer, model.generation_config)
    if prepared.policy_tokenizer.ludus:  # a model in one of this library's formats ends at its format's end tokens (the library's one rule)
        fmt = prepared.policy_tokenizer.chat_format
        from ludus_core import generate as core_generate

        ours = core_generate.end_token_ids(prepared.tokenizer, fmt)
        if end_ids != ours:
            raise RLInputError(f"a model in this library's template in the {fmt} chat format must end generation at "
                               f"{chat.end_tokens(fmt)} (ids {ours}); its generation config ends at ids {end_ids}: "
                               f"write its final/ again with ludus_core.stage.write_final")
    reward = EnvReward(prepared.env, prepared.train_tasks, prepared.tokenizer, end_ids)
    stage_callbacks = [*injected.extra_callbacks, *callbacks.all(), *watchers]
    if lora_policy is not None:  # its optimizer must hold the adapter alone, proved as training begins
        from ludus_core import lora as core_lora

        stage_callbacks.append(core_lora.adapter_only_optimizer(model))
    if prepared.generate is not None:
        stage_callbacks.append(make_dev_monitor(run, prepared.env, prepared.dev_tasks, prepared.tokenizer, prepared.generate,
                                                rl, plan.generation_batch, callbacks.flags,
                                                encode_prompt=dev_prompt_encoder(prepared.policy_tokenizer), end_ids=end_ids))
    steps = planned_steps(rl.train, len(prepared.train_tasks))
    # A QLoRA policy's adapter as proved, snapshotted just before the constructor (independent float32 clones bound to
    # its parameters): TRL's constructor casts a quantized model's trainable weights to bfloat16, and
    # lora_stage.restore_adapter_after_trainer puts the exact proved values back before any optimizer exists.
    proved = lora_stage.snapshot_adapter(model) if lora is not None and lora.quantization is not None else None
    trainer = trainer_class()(
        model=model,
        reward_funcs=[reward],
        args=grpo_arguments(rl, hardware, run, plan, steps),
        train_dataset=stream_dataset(prepared.train_tasks, seed=rl.train.seed, steps=steps,
                                     prompts_per_step=plan.prompts_per_step),
        processing_class=prepared.tokenizer,
        callbacks=stage_callbacks,
        plan=plan,
        token_sampler=token_sampler(rl, injected),
    )
    if proved is not None:  # right after the constructor: no optimizer yet, the same adapter and base, then restore
        lora_stage.restore_adapter_after_trainer(trainer, proved)
        lora_stage.refuse_unvalidated_generation(trainer)  # the keyed standard-generation path only
    effective = check_trainer(trainer, plan, rl, end_ids)
    if lora_policy is not None:  # the trainer holds the policy as it was proved, with no reference model or adapter
        from ludus_core import lora as core_lora

        core_lora.lora_record(trainer.model, lora, resolved=lora_policy.resolved)
        if trainer.ref_model is not None or trainer.beta != 0.0 or "ref" in trainer.model.peft_config:
            raise RLInputError("a LoRA run trains without a reference model (beta 0); the trainer built one")
        trainer.lora_policy = lora_policy  # what write_final and the records read of it
    if prepared.policy_tokenizer.ludus:
        check_trainer_prompts(trainer, prepared.tokenizer, prepared.train_tasks, plan.generation_batch,
                              prepared.policy_tokenizer.chat_format)
    return trainer, effective


def token_sampler(rl: rl_config.RLConfig, injected: "Injected"):
    """How the trainer's generate calls draw their tokens: keyed by the run's seed at the recipe's temperature
    (``sampling.for_run``, every run), unless a caller hands another through the same interface (a comparison does:
    ``sampling.LibrarySampling``, TRL's own draw, which keyed sampling replaces)."""
    return injected.sampler if injected.sampler is not None else sampling.for_run(rl.train.seed, rl.train.temperature)


def policy_weights(source: PolicySource, weights_dtype: str, *, quantization=None):
    """The policy's weights, a directory's or a Hub repo's, refused when they cannot be had or loaded.

    Through ``sources.load_weights``: a corrupt file, or one the model library cannot map onto the
    architecture, ends the run with the one line naming the file and the library's reason, and
    the run is left failed with it recorded (``_train``'s refusal path). ``quantization`` (a QLoRA
    recipe's) loads the original weights packed to 4 bits onto the admitted card (``sources.load_weights``).
    """
    from ludus_core import hub

    described = sources.directory_weights(source.path) if source.path is not None else hub.weights_source(source.as_model())
    return sources.load_weights(described, source.location, weights_dtype, revision=source.revision,
                                quantization=quantization)


def write_final(trainer, prepared: Prepared, run: runs.Run) -> None:
    """Write the trained policy: SFT's ``final/`` shape for a model in one of this library's formats, the model's own format otherwise.

    For a model in one of this library's formats, ``final/`` carries ``ludus_model.json`` (pipeline "rl"). A foreign model
    keeps its template and generation config exactly as they came in, so the next consumer
    prompts it as the model expects; the template is re-checked by hash, and no
    ``ludus_model.json`` is written (that file says "this library's chat format", which a foreign
    model does not speak; the run's provenance records where it came from).
    """
    final_dir = run.final
    lora_policy = getattr(trainer, "lora_policy", None)
    if lora_policy is not None:  # a LoRA run: the base-bound adapter alone (ludus_core.adapter), never the base's weights
        write_lora_final(trainer, prepared, run, lora_policy)
        return
    if prepared.policy_tokenizer.ludus:
        common().write_final(trainer, prepared.tokenizer, run, pipeline=STAGE)  # the first worker writes (the library)
        return
    trainer.save_model(str(final_dir))  # weights, config, the model's generation config (the Trainer saves on the first)
    if not runs.is_writer():
        return
    prepared.tokenizer.save_pretrained(str(final_dir))
    if template_sha256(prepared.tokenizer.chat_template) != prepared.policy_tokenizer.template_sha256:
        raise RuntimeError("final/ would be written with another chat template than the model came with")


def write_lora_final(trainer, prepared: Prepared, run: runs.Run, lora_policy) -> None:
    """A LoRA run's ``final/``: the adapter, base-bound, with the tokenizer and generation config it was prompted with.

    A model in one of this library's formats keeps its format's origin file and the format's generation config (as ``stage.write_final`` writes
    them); a native-template model keeps its own template and generation config and gets no origin file (the template
    is re-checked by hash, as a full run's native ``final/`` is). The first worker writes.
    """
    from ludus_core import adapter

    if not runs.is_writer():
        return
    pt = prepared.policy_tokenizer
    if pt.ludus:
        generation, chat_format = common().generation_config(prepared.tokenizer), pt.chat_format
    else:
        if template_sha256(prepared.tokenizer.chat_template) != pt.template_sha256:
            raise RuntimeError("final/ would be written with another chat template than the model came with")
        generation, chat_format = prepared.generation_config, None
    adapter.write_adapter_final(trainer.model, prepared.tokenizer, generation, run.final,
                                lora=lora_stage.lora_of(sections_of(run)), resolved=lora_policy.resolved,
                                base=lora_stage.base_model(sections_of(run).init), base_files=lora_policy.base_files,
                                pipeline=STAGE, run=run, chat_format=chat_format,
                                input_adapter=lora_stage.input_adapter(sections_of(run)), proof=lora_policy.proof)


def sections_of(run: runs.Run) -> RLSections:
    """A run's sections as its config.yaml stores them (the writer's own record of what it trains)."""
    return run_sections(run.path)


def training_record(trainer, sections: RLSections) -> dict:
    """What provenance and the summary say of what trains: the full-parameter proof, or a LoRA run's own (never both)."""
    lora_policy = getattr(trainer, "lora_policy", None)
    if lora_policy is None:
        return {rl_policy.RL_FULL_PARAMETER_KEY: full_parameter(trainer)}
    return {rl_policy.RL_LORA_KEY: lora_stage.record(lora_policy, sections)}


def run_disk_plan(sections: RLSections):
    """The run's disk plan before the policy is built: a full run's from the policy's header, a LoRA run's from the
    adapter count off the base's header (``lora_stage.lora_count``); None when the header is not here yet."""
    lora = lora_stage.lora_of(sections)
    if lora is None:
        return disk_plan.plan_for(sections.hardware, policy_count(sections.init))
    return disk_plan.plan_for(sections.hardware, lora_stage.lora_count(sections), lora=lora)


def prompted(prepared: Prepared) -> str:
    """How this run prompts the policy, in words: the template kind it took by the origin rule (training has no other path)."""
    return origin_rule.prompting(prepared.policy_tokenizer.template, chat_format=prepared.policy_tokenizer.chat_format)


def template_record(prepared: Prepared) -> dict:
    """What provenance keeps of the policy's chat format: the template's kind and hash, the origin record, and the
    origin rule's whole verdict with how this run prompted the model (a training run's and the probe's alike)."""
    pt = prepared.policy_tokenizer
    return {"kind": pt.template, "sha256": pt.template_sha256, "origin": pt.origin,
            "verdict": origin_rule.provenance_record(pt.verdict, prompted(prepared))}


def full_parameter(trainer) -> dict:
    """The record of the policy's full-parameter proof (``ludus_core.stage.full_parameter_record``), for provenance and the summary.

    ``build_trainer`` enforced it on the loaded policy before the trainer existed; this reads the same function on the
    trainer's policy (never its reference model), which raises only if the policy stopped training in full since.
    """
    return common().full_parameter_record(trainer.model)


def rl_provenance(sections: RLSections, prepared: Prepared, effective: dict) -> dict:
    """The rest of the start's record, once the trainer exists: template, env, plan, TRL's effective settings."""
    env_config = getattr(prepared.env, "config", None)
    return {
        "template": template_record(prepared),
        "env": {"name": prepared.env.name, "config": config.to_dict(env_config) if env_config is not None else None},
        "batch_plan": asdict(run_plan(sections)),
        "trl_effective": effective,
        "fingerprints": prepared.fingerprint_sizes,
        "prompts_checked": prepared.prompts_checked,
        "dev_subset": [task.task_id for task in prepared.dev_tasks],
    }


def _close(run, status, step, max_steps, stop_reason, results_root, sections, prepared, trainer=None) -> RLOutcome:
    """Write the run summary, set the final STATUS and export the evidence (the first worker writes)."""
    if runs.is_writer():
        runs.write_json(run.path / SUMMARY_FILE, summary(status, step, max_steps, stop_reason, sections, prepared, trainer))
    results = runs.finish(run, status, results_root=results_root)
    if prepared is None:
        return RLOutcome(run, status, step, max_steps, stop_reason, results)
    verdict, how = prepared.policy_tokenizer.verdict, prompted(prepared)
    return RLOutcome(run, status, step, max_steps, stop_reason, results, origin_rule.note_for(verdict, sections.init.location, how),
                     origin_rule.summary_record(verdict, how))


def summary(status, step, max_steps, stop_reason, sections: RLSections, prepared: Prepared, trainer) -> dict:
    """The small record of what a session did, exported with the run's evidence."""
    history = trainer.state.log_history if trainer is not None else []
    rewards = [(h["step"], h["reward"]) for h in history if "reward" in h and "step" in h]
    devs = [(h["dev_step"], h["dev_accuracy"]) for h in history if "dev_step" in h]
    return {
        "status": status,
        "global_step": step,
        "max_steps": max_steps,
        "stop_reason": stop_reason,
        "init": sections.init.as_config(),
        "template": prepared.policy_tokenizer.template if prepared is not None else None,
        "model_origin": (origin_rule.summary_record(prepared.policy_tokenizer.verdict, prompted(prepared))
                         if prepared is not None else None),
        "env": prepared.env.name if prepared is not None else None,
        "batch_plan": asdict(run_plan(sections)),
        "train_tasks": len(prepared.train_tasks) if prepared is not None else None,
        "dev_tasks": len(prepared.dev_tasks) if prepared is not None else None,
        "first_train_reward": rewards[0][1] if rewards else None,
        "last_train_reward": rewards[-1][1] if rewards else None,
        "dev": [{"step": s, "accuracy": a} for s, a in devs],
        "tokens_seen": trainer.state.num_input_tokens_seen if trainer is not None else 0,
        **(training_record(trainer, sections) if trainer is not None else
           {(rl_policy.RL_LORA_KEY if lora_stage.lora_of(sections) is not None else rl_policy.RL_FULL_PARAMETER_KEY): None}),
        **best_dev_record(sections.rl.dev, devs),
    }


def best_dev_record(dev: rl_config.RLDevConfig, devs: list[tuple[int, float]]) -> dict:
    """With a plateau rule on (``dev.patience`` above 0): the best strict dev accuracy and its step, for the summary.

    Empty with ``dev.patience`` 0, so the summary of such a run holds no plateau fields. The
    best is the highest accuracy of every dev evaluation of the run, the earliest of equals
    (``plateau.best``); None for both without an evaluation.
    """
    if dev.patience <= 0:
        return {}
    found = plateau.best(devs)
    return {"best_dev_accuracy": found[1] if found else None, "best_dev_step": found[0] if found else None}
