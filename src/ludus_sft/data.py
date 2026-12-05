"""SFT data: load, filter, decontaminate, tokenise, cache and split.

The decontamination source is named by benchmark in the recipe and resolved through
``ludus_core.benchmarks`` (``ludus_sft.config.DecontamConfig``); the cache key hashes what it
resolves to (``decontam_identity``), so a moved pin moves the key.

The pipeline, in order::

    load rows (pinned revision)
      -> row filters, each counted: dropped source, empty assistant turn, malformed row,
         GSM8K test question in any turn (decontamination: exact, contained, or sharing
         a run of decontam.ngram_words words)
      -> optional seeded subset (the recipe's ``subset``)
      -> tokenise with chat.encode_turns / chat.fit_turns at max_len; drop and count the
         examples whose first assistant turn does not fit. With the recipe's optional
         ``supervise_last_turn_only``, a row of a named source supervises its last assistant
         turn only: its earlier assistant turns are context (``context_only_earlier_turns``)
      -> seeded holdout split for validation loss
      -> saved under data_cache/sft-<name>-<key>/ with a manifest of every count

A large source is filtered and tokenised in worker processes. Before any of that work, a
temporary directory too long for their socket is refused (``ludus_sft.worker_sockets``), and
the stage checks the same before it creates a run (``refuse_unless_workers_can_start``).

The cache key covers everything that changes the result: dataset revision, filters,
decontamination source, subset, holdout, max length, the chat template hash, the tokenizer
revision and its real encoding state (``chat.tokenizer_fingerprint``), and the cache format
version. The manifest is written last, so a directory without
one is an interrupted build and is rebuilt. It records the largest token id the splits hold
(``largest_token_id``), for the vocabulary check
(``ludus_sft/vocabulary.py``); for a cache built before that record it is computed from the
stored splits (``largest_token_id_in``), and the cache is neither rebuilt nor written.

What the recipe names and the data does not have (a split, a column, the benchmark's field) is
refused where it is first read (``load_rows``, ``require_columns``), and a refused build removes
the directories it made (in the command's ``execute`` phase).

Pure pieces (normalisation, matching, drop reasons, encoding of a batch, statistics) take
their inputs as arguments; Hub reads and disk writes stay in the ``load_*`` and
``build_or_load`` functions and ``report``, the ``ludus-sft data`` command's work
(``python -m ludus_sft.data`` is that command).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ludus_core import chat, hub
from ludus_core import policy as core_policy
from ludus_core.config import DatasetSource, ModelConfig, to_dict
from ludus_core.text import normalize_text  # the one home of text normalisation, shared code
from ludus_sft import REPO_ROOT, policy, refusals, sources, worker_sockets
from ludus_sft.config import DecontamConfig, SampleConfig, SFTConfig, SFTFilters
from ludus_sft.refusals import InputRefused, TempDirTooLong

DEFAULT_CACHE_ROOT = REPO_ROOT / "data_cache"

KEPT = ""  # the drop_reason of a row that survives every filter
DECONTAM_PRECEDENCE = ("exact", "contained", "ngram")  # strongest first, for counting


# ---------------------------------------------------------------------------------------
# Decontamination (pure)
# ---------------------------------------------------------------------------------------


class Decontaminator:
    """Finds benchmark questions in text, after ``normalize_text`` on both sides.

    Three rules, checked in order, each reported under its own name:

    * ``exact``: the text is a question.
    * ``contained``: the text holds a whole question. Candidates come from one interior
      word shingle per question (words that must appear whole in any text containing the
      question) and are confirmed with an exact substring test, so the index only makes
      the search fast and never changes which texts match.
    * ``ngram``: the text shares a run of ``ngram_words`` consecutive words with some
      question. This catches near-verbatim quotes that containment misses (one changed
      word or character is enough to defeat containment).
    """

    def __init__(
        self,
        questions: Iterable[str],
        ngram_words: int,
        shingle_words: int = policy.DECONTAM_SHINGLE_WORDS,
    ):
        self.questions = sorted({normalize_text(q) for q in questions if q.strip()})
        self.exact = frozenset(self.questions)
        self.ngram_words = ngram_words
        self.index: dict[int, dict[tuple[str, ...], list[int]]] = {}
        self.unindexed: list[int] = []
        ngrams: set[tuple[str, ...]] = set()
        for qi, question in enumerate(self.questions):
            words = question.split(" ")
            interior = words[1:-1][:shingle_words]  # first and last word may be partial in a text
            if interior:
                self.index.setdefault(len(interior), {}).setdefault(tuple(interior), []).append(qi)
            else:
                self.unindexed.append(qi)
            ngrams.update(word_ngrams(words, ngram_words))
        self.ngrams = frozenset(ngrams)

    def match(self, text: str) -> str | None:
        """Return "exact", "contained" or "ngram" for the first rule the text breaks, else None."""
        norm = normalize_text(text)
        if norm in self.exact:
            return "exact"
        words = norm.split(" ")
        if self._contains_question(norm, words):
            return "contained"
        if not self.ngrams.isdisjoint(word_ngrams(words, self.ngram_words)):
            return "ngram"
        return None

    def _contains_question(self, norm: str, words: list[str]) -> bool:
        """True when the normalised text holds a whole normalised question."""
        for size, table in self.index.items():
            for start in range(len(words) - size + 1):
                for qi in table.get(tuple(words[start : start + size]), ()):
                    if self.questions[qi] in norm:
                        return True
        return any(self.questions[qi] in norm for qi in self.unindexed)


def word_ngrams(words: Sequence[str], n: int) -> Iterator[tuple[str, ...]]:
    """Every run of ``n`` consecutive words, as tuples (none when there are fewer words)."""
    return (tuple(words[i : i + n]) for i in range(len(words) - n + 1))


# ---------------------------------------------------------------------------------------
# Row filters (pure)
# ---------------------------------------------------------------------------------------


def drop_reason(row: dict, filters: SFTFilters, decontam: Decontaminator,
                chat_format: str = core_policy.DEFAULT_CHAT_FORMAT) -> str:
    """Name the first filter that drops a row, or ``KEPT``. One row counts under one rule.

    A conversation is malformed when its chat format (``chat_format``, the model config's) cannot
    render it (``chat.validate_messages``): a role the format lacks, a field of the wrong type.

    Order: dropped source, malformed conversation, empty assistant turn, GSM8K test
    question in any turn. Decontamination reads every turn (system, user and assistant):
    a test question as a supervised reply is the worst leak of all. When several turns
    match, the row is counted under the strongest rule found (``gsm8k_test_exact``, then
    ``_contained``, then ``_ngram``).
    """
    if row["source"] in filters.drop_sources:
        return f"source:{row['source']}"
    messages = row["messages"]
    try:
        chat.validate_messages(messages, chat_format)
    except chat.ChatFormatError:
        return "malformed"
    if filters.drop_empty_assistant and any(
        m["role"] == core_policy.SUPERVISED_ROLE and not m["content"].strip() for m in messages
    ):
        return "empty_assistant"
    found = {decontam.match(m["content"]) for m in messages} - {None}
    for how in DECONTAM_PRECEDENCE:
        if how in found:
            return f"gsm8k_test_{how}"
    return KEPT


def drop_reasons_batch(batch: dict, filters: SFTFilters, decontam: Decontaminator,
                       chat_format: str = core_policy.DEFAULT_CHAT_FORMAT) -> dict:
    """``datasets.map`` adapter: the drop reason of every row in a batch."""
    rows = ({"source": s, "messages": m} for s, m in zip(batch["source"], batch["messages"]))
    return {"drop_reason": [drop_reason(row, filters, decontam, chat_format) for row in rows]}


def seeded_sample(n_rows: int, sample: SampleConfig) -> list[int]:
    """Sorted indices of a seeded sample of ``sample.size`` rows out of ``n_rows``; refused when there are too few."""
    if sample.size > n_rows:
        raise InputRefused(f"cannot sample {sample.size} of {n_rows} rows")
    rng = np.random.default_rng(sample.seed)
    return sorted(rng.choice(n_rows, size=sample.size, replace=False).tolist())


# ---------------------------------------------------------------------------------------
# Tokenisation (pure, per batch)
# ---------------------------------------------------------------------------------------


def context_only_earlier_turns(turns: Sequence[chat.EncodedTurn]) -> tuple[list[chat.EncodedTurn], int]:
    """Every assistant turn but the LAST keeps its tokens and loses its labels; returns (turns, labels removed).

    The planted earlier turn of a generated row (an event's partial or flawed solution) is then context the model
    reads, never a target it learns to write. Turns of other roles carry no labels and are returned as they are; a
    conversation with one assistant turn or none is returned unchanged with 0 removed.
    """
    replies = [i for i, t in enumerate(turns) if t.role == core_policy.SUPERVISED_ROLE]
    if len(replies) < 2:
        return list(turns), 0
    out, removed = [], 0
    for i, turn in enumerate(turns):
        if i in replies[:-1] and turn.n_supervised:
            removed += turn.n_supervised
            turn = dataclasses.replace(turn, labels=(core_policy.IGNORE_INDEX,) * len(turn.labels))
        out.append(turn)
    return out, removed


def encode_batch(batch: dict, tokenizer, max_len: int, chat_format: str = core_policy.DEFAULT_CHAT_FORMAT,
                 last_turn_only: Sequence[str] | None = None) -> dict:
    """``datasets.map`` adapter: encode each conversation in ``chat_format`` and record how it was cut.

    The format's own encoder makes the ids and the loss mask (``chat.encode_turns``), for any format of
    ``core_policy.CHAT_FORMATS`` (``tulu``'s ids, for one, are the Allen Institute's own token for token).
    A conversation too long is cut after its last whole turn that fits (``chat.fit_turns``),
    never inside a turn.

    ``last_turn_only`` (a recipe's ``supervise_last_turn_only``): rows whose ``source`` is one of these keep
    labels on their last assistant turn only (``context_only_earlier_turns``), before the cut. Unset, nothing of
    this runs and the columns are exactly the ones below.

    Columns produced: input_ids, labels, length (kept tokens), n_supervised, full_length
    (tokens before truncation), truncated (trailing turns were dropped), and token_drop
    ("" when kept, "too_long" when the first assistant turn does not fit, "no_assistant"); with
    ``last_turn_only`` set, also context_labels (the labels removed from the row, 0 for a row not named).
    """
    columns = ("input_ids", "labels", "length", "n_supervised", "full_length", "truncated", "token_drop")
    named = frozenset(last_turn_only) if last_turn_only is not None else None
    out: dict[str, list] = {k: [] for k in columns + (("context_labels",) if named is not None else ())}
    sources = batch["source"] if named is not None else [None] * len(batch["messages"])
    for messages, source in zip(batch["messages"], sources):
        turns = chat.encode_turns(tokenizer, messages, chat_format)
        if named is not None:
            removed = 0
            if source in named:
                turns, removed = context_only_earlier_turns(turns)
            out["context_labels"].append(removed)
        full_length = sum(len(t.input_ids) for t in turns)
        kept = chat.fit_turns(turns, max_len)
        if kept is None:
            has_reply = any(t.role == core_policy.SUPERVISED_ROLE and t.n_supervised for t in turns)
            example, reason = {"input_ids": [], "labels": []}, ("too_long" if has_reply else "no_assistant")
        else:
            example, reason = chat.join_turns(kept), ""
        out["input_ids"].append(example["input_ids"])
        out["labels"].append(example["labels"])
        out["length"].append(len(example["input_ids"]))
        out["n_supervised"].append(sum(1 for x in example["labels"] if x != core_policy.IGNORE_INDEX))
        out["full_length"].append(full_length)
        out["truncated"].append(kept is not None and len(kept) < len(turns))
        out["token_drop"].append(reason)
    return out


def token_features(kept_columns, last_turn_only: bool = False):
    """Arrow schema of the tokenised dataset: the kept source columns plus int32 token columns.

    int32 halves the cache against datasets' default int64 (token ids fit easily: int32 holds
    ids up to about 2.1 billion).
    """
    from datasets import Features, List, Value

    return Features(
        {
            **kept_columns,
            "input_ids": List(Value("int32")),
            "labels": List(Value("int32")),
            "length": Value("int32"),
            "n_supervised": Value("int32"),
            "full_length": Value("int32"),
            "truncated": Value("bool"),
            "token_drop": Value("string"),
            **({"context_labels": Value("int32")} if last_turn_only else {}),
        }
    )


# ---------------------------------------------------------------------------------------
# Statistics (pure)
# ---------------------------------------------------------------------------------------


def last_turn_only_record(named: Sequence[str], sources: Sequence, removed: Sequence[int]) -> dict:
    """The ``supervise_last_turn_only`` account of the kept examples: for every named source, its rows, how many lost earlier-turn labels and
    how many labels they lost; and the labels removed in all. A named source with no row shows 0 rows, so a recipe
    that names a source the data does not hold says so in its manifest rather than silently."""
    rows, changed, labels = Counter(), Counter(), Counter()
    for source, n in zip(sources, removed):
        if source in named:
            rows[source] += 1
            changed[source] += int(n > 0)
            labels[source] += int(n)
    return {"sources": list(named),
            "by_source": {s: {"rows": rows[s], "rows_changed": changed[s], "labels_removed": labels[s]} for s in named},
            "labels_removed": int(sum(labels.values()))}


def length_summary(lengths: Sequence[int]) -> dict:
    """Mean, quantiles and max of a list of token lengths."""
    arr = np.asarray(lengths, dtype=np.int64)
    if arr.size == 0:
        return {"n": 0}
    summary = {"n": int(arr.size), "mean": round(float(arr.mean()), 1)}
    for q in policy.SFT_LENGTH_QUANTILES:
        summary[f"p{round(q * 100)}"] = float(np.quantile(arr, q))
    summary["max"] = int(arr.max())
    return summary


def token_totals(lengths: Sequence[int], supervised: Sequence[int]) -> dict:
    """Total and supervised token counts of a split."""
    return {"examples": len(lengths), "tokens": int(np.sum(lengths, dtype=np.int64)), "supervised_tokens": int(np.sum(supervised, dtype=np.int64))}


# ---------------------------------------------------------------------------------------
# Cache identity
# ---------------------------------------------------------------------------------------


def decontam_identity(decontam: DecontamConfig) -> dict:
    """What the decontamination contributes to the cache key: the resolved source and the rule's settings.

    The recipe names the benchmark and ``ludus_core.benchmarks`` pins it. The key hashes what that resolves to (repository, revision, split, configuration),
    never the name alone, so a moved pin moves the key and a stale cache is never reused.
    """
    return {
        "source": to_dict(decontam.source),
        "field": decontam.field,
        "expected_rows": decontam.expected_rows,
        "ngram_words": decontam.ngram_words,
    }


def encoding_state(tokenizer, model: ModelConfig) -> str:
    """The tokenizer's real encoding state in the model's chat format (``chat.tokenizer_fingerprint``): one home for the key's input.

    The format is part of the state for every format but ChatML, whose fingerprint is the one
    it always was; so formats never share a cache, and every ChatML cache keeps its key.
    """
    return chat.tokenizer_fingerprint(tokenizer, model.chat_format)


def cache_key(sft: SFTConfig, model: ModelConfig, tokenizer_state: str) -> str:
    """Hash of everything that changes the tokenised result (but not the training recipe).

    ``tokenizer_state`` is ``encoding_state(tokenizer, model)`` of the tokenizer actually used;
    it sits beside the declared source, which records what was meant: a Hub model's repository and
    revision, exactly the mapping it always was (``hub.model_source_record``), or a local model's
    directory. The template's hash is the model's chat format's (``chat.template_hash``); ChatML's
    is the one it always was.
    """
    material = {
        "dataset": to_dict(sft.dataset),
        "filters": to_dict(sft.filters),
        "decontam": decontam_identity(sft.decontam),
        "subset": to_dict(sft.subset),
        "holdout": to_dict(sft.holdout),
        "max_len": sft.max_len,
        "template_hash": chat.template_hash(model.chat_format),
        "tokenizer": {**hub.model_source_record(model), "state": tokenizer_state},  # a Hub model's: {repo, revision, state}
        "format_version": policy.SFT_CACHE_FORMAT_VERSION,
    }
    if sft.supervise_last_turn_only is not None:  # only when set, so a recipe without it keeps its key
        material["supervise_last_turn_only"] = sorted(sft.supervise_last_turn_only)
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def cache_dir(sft: SFTConfig, model: ModelConfig, tokenizer_state: str, cache_root: Path = DEFAULT_CACHE_ROOT) -> Path:
    """Where the tokenised cache for this recipe, model and tokenizer state lives."""
    return cache_dir_for_key(sft, cache_key(sft, model, tokenizer_state), cache_root)


def cache_dir_for_key(sft: SFTConfig, key: str, cache_root: Path = DEFAULT_CACHE_ROOT) -> Path:
    """The cache directory of a recipe and a cache key (a resume knows the key its run recorded)."""
    return Path(cache_root) / f"sft-{sft.name}-{key[:16]}"


def is_built(target: Path) -> bool:
    """True when the cache directory holds a complete build (its manifest is written last)."""
    return (Path(target) / policy.SFT_CACHE_MANIFEST).is_file()


def worker_processes(n_rows: int, num_proc: int) -> int | None:
    """The ``num_proc`` the row filters and the tokeniser run with on ``n_rows`` rows: None (this process) for a small source."""
    return num_proc if n_rows >= policy.MIN_ROWS_FOR_WORKER_PROCS else None


def expected_worker_processes(rows, num_proc: int) -> int | None:
    """The ``num_proc`` a build would use, decided before its source is read.

    For rows handed in, their count decides (``worker_processes``). A source on the Hub is
    counted only by reading it, and reading it is the work a refusal must come before (it
    prints the datasets library's notices), so such a build is taken to start workers.
    """
    return num_proc if rows is None else worker_processes(len(rows), num_proc)


# ---------------------------------------------------------------------------------------
# Hub reads (side effects)
# ---------------------------------------------------------------------------------------


def load_rows(source: DatasetSource):
    """Load a pinned dataset split, refusing data that does not come from that revision or has no such split.

    A split that cannot be had at all (a repository that does not exist, or is not in the cache
    when the Hub cannot be reached) is refused naming it: ``hub.load_dataset_at`` goes through the
    library's ``hub.fetching``.

    A split the dataset does not have is something the configuration names and the data does
    not hold, so it is refused on purpose here, where it is first used (``InputRefused``, one
    line naming the split and the ones there are), not left as datasets' ValueError. The
    library's words for it are ``policy.DATASETS_UNKNOWN_SPLIT_PREFIX``; any other ValueError of
    a load is not a refusal and propagates.
    """
    try:
        return hub.load_dataset_at(source)
    except ValueError as err:
        if not str(err).startswith(policy.DATASETS_UNKNOWN_SPLIT_PREFIX.format(split=source.split)):
            raise
        raise InputRefused(f"{source.repo} ({source.config or 'default'}) has no split {source.split!r}: {err}") from None


def require_columns(rows, columns: Sequence[str], what: str, named_by: str | None = None) -> None:
    """Refuse (``InputRefused``) data without a column it is about to be read by, naming the ones it has.

    Called where the data path first reads a column (``build_or_load`` for the source's,
    ``load_decontam_questions`` for the benchmark's question field), so a configuration that
    names a column the data does not have, or a source without the columns every SFT row needs
    (``policy.SFT_REQUIRED_COLUMNS``), is a refusal raised on purpose and not a KeyError or
    datasets' ValueError several steps later. ``named_by`` is the configuration key that named
    the column, when one did.
    """
    have = list(rows.column_names)
    missing = [name for name in columns if name not in have]
    if missing:
        named = f" (named by {named_by})" if named_by else ""
        raise InputRefused(f"{what} has no column {', '.join(repr(m) for m in missing)}{named}; its columns: "
                           f"{', '.join(have) or 'none'}")


def load_decontam_questions(cfg: DecontamConfig, rows=None) -> list[str]:
    """Read the benchmark questions to decontaminate against, asserting the expected count.

    Only the question text is read (for hashing); answers are never touched here. Another
    count than the recipe expects is refused: the split is not the one the recipe was written for.
    """
    rows = rows if rows is not None else load_rows(cfg.source)
    if len(rows) != cfg.expected_rows:
        raise InputRefused(f"{cfg.source.repo} {cfg.source.split}: expected {cfg.expected_rows} rows, found {len(rows)}")
    require_columns(rows, (cfg.field,), f"{cfg.source.repo} {cfg.source.split}", named_by="decontam.field")
    return list(rows[cfg.field])


# ---------------------------------------------------------------------------------------
# Build or load the cache (side effects)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedSFT:
    """A tokenised SFT dataset ready for training: train and validation splits plus counts."""

    train: object
    validation: object
    manifest: dict
    path: Path


def load_prepared(sft: SFTConfig, model: ModelConfig, tokenizer, *, cache_root: Path, cache_key: str) -> PreparedSFT:
    """A worker's tokenised data: the cache its command built or verified, loaded; refused when absent or another.

    On several workers the command builds or verifies the cache once, in its own process, before it
    starts any worker, and hands each worker its key. A worker
    never builds data: it computes where its own sections and tokenizer put the cache, and refuses
    (``InputRefused``, one line) when no complete cache is there, or when that cache's key is not the
    one the command handed it (its inputs would not be the command's).
    """
    from datasets import load_from_disk

    target = cache_dir(sft, model, encoding_state(tokenizer, model), cache_root)
    if not is_built(target):
        raise InputRefused(f"the tokenised data the command prepared is not at {target}: a worker only loads the cache "
                           f"its command built, and this worker's inputs name another, or none was built")
    manifest = json.loads((target / policy.SFT_CACHE_MANIFEST).read_text())
    if manifest.get("cache_key") != cache_key:
        raise InputRefused(f"the tokenised data at {target} has key {str(manifest.get('cache_key'))[:16]}, not the "
                           f"{cache_key[:16]} the command prepared: this worker would train on other data")
    splits = load_from_disk(str(target / "splits"))
    return PreparedSFT(splits["train"], splits["validation"], manifest, target)


def build_or_load(
    sft: SFTConfig,
    model: ModelConfig,
    tokenizer,
    *,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    num_proc: int = policy.MAX_TOKENIZE_PROCS,
    rows=None,
    decontam_rows=None,
) -> PreparedSFT:
    """Return the tokenised train/validation splits, building and caching them if needed.

    ``rows`` and ``decontam_rows`` replace the Hub reads (tests pass small in-memory
    datasets). The tokenizer must already have the chat format installed. A build that refuses
    on purpose (a source or benchmark split that is not what the recipe says) removes the cache
    directory it made, and the cache root too when the build made it
    (``refusals.removed_on_refusal``), so a refused build leaves no scratch.
    """
    from datasets import load_from_disk

    from ludus_sft import local_source

    local_source.refuse_outputs_inside_source(model, cache_root=cache_root)  # never a cache inside a local source
    if not chat.has_ludus_template(tokenizer, model.chat_format):
        raise ValueError(f"tokenizer lacks this library's {model.chat_format} chat template; load it with chat.load_tokenizer")
    num_proc = min(num_proc, policy.MAX_TOKENIZE_PROCS)
    state = encoding_state(tokenizer, model)
    target = cache_dir(sft, model, state, cache_root)
    manifest_path = target / policy.SFT_CACHE_MANIFEST
    if is_built(target):
        splits = load_from_disk(str(target / "splits"))
        manifest = json.loads(manifest_path.read_text())
        return PreparedSFT(splits["train"], splits["validation"], manifest, target)

    started = time.time()
    # Before any work (the source not read, no scratch, no filter, no tokeniser): refuse a
    # temporary directory too long for the worker processes' socket, which would otherwise fail
    # later as a bare EOFError.
    worker_sockets.refuse_unless_workers_can_start(expected_worker_processes(rows, num_proc))
    rows = rows if rows is not None else load_rows(sft.dataset)
    require_columns(rows, policy.SFT_REQUIRED_COLUMNS, f"{sft.dataset.repo} {sft.dataset.split}")
    procs = worker_processes(len(rows), num_proc)
    if target.exists():  # an interrupted build of this exact key: ours to replace
        shutil.rmtree(target)
    with refusals.removed_on_refusal(target):
        return _build(target, sft, model, tokenizer, state, rows, decontam_rows, procs, started)


def _build(target: Path, sft: SFTConfig, model: ModelConfig, tokenizer, tokenizer_state: str, rows, decontam_rows,
           procs: int | None, started: float) -> PreparedSFT:
    """Build the cache into the empty directory ``target``: filter, decontaminate, tokenise, split, write the manifest last.

    ``build_or_load``'s work once it has decided to build; ``procs`` is the worker count it
    decided (None: this process) and ``started`` when it began, for the manifest's
    ``build_seconds``.
    """
    from datasets import DatasetDict

    scratch = target / "scratch"
    scratch.mkdir()
    manifest_path = target / policy.SFT_CACHE_MANIFEST

    decontam = Decontaminator(load_decontam_questions(sft.decontam, decontam_rows), sft.decontam.ngram_words)

    reasons = rows.map(
        drop_reasons_batch,
        batched=True,
        batch_size=policy.TOKENIZE_BATCH_SIZE,
        fn_kwargs={"filters": sft.filters, "decontam": decontam, **format_kwargs(model)},
        remove_columns=rows.column_names,
        num_proc=procs,
        cache_file_name=str(scratch / "reasons.arrow"),
        desc="row filters",
    )["drop_reason"]
    row_drops = Counter(r for r in reasons if r != KEPT)
    kept_rows = rows.select([i for i, r in enumerate(reasons) if r == KEPT], keep_in_memory=True)
    if sft.subset is not None:
        kept_rows = kept_rows.select(seeded_sample(len(kept_rows), sft.subset), keep_in_memory=True)

    last_turn_only = sft.supervise_last_turn_only   # None leaves the map's arguments as they always were
    if last_turn_only is not None:
        require_columns(kept_rows, ("source",), "rows", "supervise_last_turn_only")
    encoded = kept_rows.map(
        encode_batch,
        batched=True,
        batch_size=policy.TOKENIZE_BATCH_SIZE,
        fn_kwargs={"tokenizer": tokenizer, "max_len": sft.max_len, **format_kwargs(model),
                   **({"last_turn_only": list(last_turn_only)} if last_turn_only is not None else {})},
        remove_columns=["messages"],
        features=token_features({k: v for k, v in kept_rows.features.items() if k != "messages"},
                                last_turn_only is not None),
        num_proc=procs,
        cache_file_name=str(scratch / "encoded.arrow"),
        desc="tokenise",
    )
    token_drop = encoded["token_drop"]
    token_drops = Counter(r for r in token_drop if r)
    full_lengths = encoded["full_length"]
    truncated = encoded["truncated"]
    examples = encoded.select([i for i, r in enumerate(token_drop) if not r], keep_in_memory=True)
    examples = examples.remove_columns(["token_drop"])
    context = None
    if last_turn_only is not None:   # what the setting removed, counted on the kept examples; the column is then removed
        context = last_turn_only_record(last_turn_only, examples["source"], examples["context_labels"])
        examples = examples.remove_columns(["context_labels"])

    holdout = set(seeded_sample(len(examples), sft.holdout))
    splits = DatasetDict(
        {
            "train": examples.select([i for i in range(len(examples)) if i not in holdout], keep_in_memory=True),
            "validation": examples.select(sorted(holdout), keep_in_memory=True),
        }
    )
    splits.save_to_disk(str(target / "splits"))
    shutil.rmtree(scratch)
    largest = largest_of(stored_splits(target))  # from the splits as saved, as a later read finds them

    lengths = examples["length"]
    manifest = {
        "cache_key": cache_key(sft, model, tokenizer_state),
        "recipe": sft.name,
        "dataset": to_dict(sft.dataset),
        "tokenizer": hub.model_source_record(model),
        "template_hash": chat.template_hash(model.chat_format),
        "tokenizer_state": tokenizer_state,
        "max_len": sft.max_len,
        "rows_loaded": len(rows),
        "rows_dropped_by_filter": dict(sorted(row_drops.items())),
        "rows_after_filters": len(reasons) - sum(row_drops.values()),
        **({"supervise_last_turn_only": context} if context is not None else {}),  # only a recipe with supervise_last_turn_only set
        "rows_tokenised": len(token_drop),
        "rows_dropped_by_tokeniser": dict(sorted(token_drops.items())),
        "examples_kept": len(examples),
        "examples_truncated_at_turn_boundary": int(sum(t for t, d in zip(truncated, token_drop) if not d)),
        "share_cut_by_max_len": round(
            (sum(t for t, d in zip(truncated, token_drop) if not d) + token_drops.get("too_long", 0)) / max(len(token_drop), 1), 6
        ),
        "splits": {
            "train": token_totals(splits["train"]["length"], splits["train"]["n_supervised"]),
            "validation": token_totals(splits["validation"]["length"], splits["validation"]["n_supervised"]),
        },
        "all_kept": token_totals(lengths, examples["n_supervised"]),
        "length_kept": length_summary(lengths),
        "length_before_truncation": length_summary(full_lengths),
        "build_seconds": round(time.time() - started, 1),
        "num_proc": procs or 1,
        policy.SFT_LARGEST_TOKEN_ID_KEY: largest,
        **chat_format_record(model),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return PreparedSFT(splits["train"], splits["validation"], manifest, target)


def stored_splits(target: Path) -> list:
    """The splits of the cache at ``target`` as saved (memory-mapped from its files, no index mapping)."""
    from datasets import load_from_disk

    splits = load_from_disk(str(Path(target) / "splits"))
    return [splits[name] for name in splits]


def format_kwargs(model: ModelConfig) -> dict:
    """The ``chat_format`` keyword the data path's ``datasets.map`` calls get: none for ChatML, the name for any other format.

    datasets hashes a map call's keyword arguments into the fingerprint it stores in each split's
    ``state.json``; passing ChatML's name would change that file in every ChatML cache built from now
    on (the arrow data the same), so a rebuilt cache would not match the fingerprint a run froze of
    one built before (measured: only ``_fingerprint`` differed). The functions default to ChatML.
    """
    return {} if model.chat_format == core_policy.DEFAULT_CHAT_FORMAT else {"chat_format": model.chat_format}


def chat_format_record(model: ModelConfig) -> dict:
    """``{"chat_format": name}`` for a model in a format other than ChatML, else nothing: what a manifest or summary adds.

    Named as the library's origin record names it: a ChatML record is written exactly as before
    formats had names, so every ChatML cache, run and summary keeps its bytes, and any other
    format says itself.
    """
    if model.chat_format == core_policy.DEFAULT_CHAT_FORMAT:
        return {}
    return {"chat_format": model.chat_format}


def refuse_unless_workers_can_start(
    sft: SFTConfig, model: ModelConfig, *, cache_root: Path = DEFAULT_CACHE_ROOT, num_proc: int = policy.MAX_TOKENIZE_PROCS
) -> None:
    """Refuse, first, a build that would start worker processes the temporary directory cannot hold.

    The stage calls this before admission, as each command's validation does, so a long ``TMPDIR`` is refused before
    anything is created (not even the runs root) and before any dataset is touched, as the
    command's only line (``build_or_load`` checks again where it would start its workers, for
    every other caller). Under a temporary directory that fits (the usual case) it costs nothing
    and loads nothing. Under one that does not, it loads the tokenizer for the cache's key (a
    built cache starts no workers) and nothing else: a build reads its source from the Hub,
    and is taken to start workers (``expected_worker_processes``). The tokenizer is read from the
    local Hugging Face cache only: when it is not there,
    whether the cache is built cannot be told, and the long directory is refused saying so.
    """
    if worker_sockets.fits():
        return
    try:  # validation never downloads: the local cache only, and refuse when it cannot tell
        tokenizer = sources.load_tokenizer(model, local_only=True)
    except hub.SourceUnavailable as err:
        raise TempDirTooLong(cannot_tell_if_built(err)) from None
    refuse_unless_built_or_workers_fit(cache_dir(sft, model, encoding_state(tokenizer, model), cache_root), num_proc)


def cannot_tell_if_built(why: Exception) -> str:
    """Why a long temporary directory is refused when the tokenizer is not in the local cache: a built cache would need
    no workers, but whether the cache is built cannot be told without the tokenizer, and validation never downloads."""
    import tempfile

    return (f"{worker_sockets.refusal_message(tempfile.gettempdir())}; a data cache already built would need no "
            f"workers, but whether it is cannot be told without downloading: {why}")


def refuse_unless_built_or_workers_fit(target: Path, num_proc: int = policy.MAX_TOKENIZE_PROCS) -> None:
    """Refuse when ``target`` is not built and building it from the Hub would start workers the temporary directory cannot hold."""
    if not is_built(target):
        worker_sockets.refuse_unless_workers_can_start(expected_worker_processes(None, min(num_proc, policy.MAX_TOKENIZE_PROCS)))


# ---------------------------------------------------------------------------------------
# The largest token id a cache holds
# ---------------------------------------------------------------------------------------


def largest_in(dataset) -> int | None:
    """The largest token id in a split's ``input_ids``; None when it holds no token.

    Read as one Arrow column (``with_format("arrow")``: the split's rows, an index mapping
    applied), the maximum taken by pyarrow, never row by row (the split is memory-mapped and only read).
    """
    import pyarrow.compute as pc

    column = dataset.with_format("arrow")[:]["input_ids"]
    return pc.max(pc.list_flatten(column)).as_py()


def largest_of(splits) -> int | None:
    """The largest token id over every split (``train`` and ``validation``: the run trains on one and evaluates on the other)."""
    found = [largest for largest in (largest_in(split) for split in splits) if largest is not None]
    return max(found) if found else None


def largest_token_id(prepared: PreparedSFT) -> int | None:
    """The largest token id of a prepared dataset: its manifest's record, or computed from its splits for a cache that predates it."""
    recorded = prepared.manifest.get(policy.SFT_LARGEST_TOKEN_ID_KEY)
    if recorded is not None:
        return recorded
    return largest_of((prepared.train, prepared.validation))


def largest_token_id_in(target: Path) -> int | None:
    """The largest token id of the built cache at ``target``, read without changing it; ``largest_token_id`` for a directory.

    For validation, which reads the cache and writes nothing.
    A computed value is remembered while the manifest is the same file, so a process that
    validates often computes it once.
    """
    manifest_path = Path(target) / policy.SFT_CACHE_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    recorded = manifest.get(policy.SFT_LARGEST_TOKEN_ID_KEY)
    if recorded is not None:
        return recorded
    info = manifest_path.stat()
    return _largest_stored(str(Path(target).absolute()), info.st_size, info.st_mtime_ns)


@functools.lru_cache(maxsize=policy.LARGEST_IDS_REMEMBERED)
def _largest_stored(target: str, size: int, mtime_ns: int) -> int | None:
    """The largest token id of a cache's stored splits, remembered per cache and its manifest's identity (the key only)."""
    del size, mtime_ns
    return largest_of(stored_splits(Path(target)))


def disk_bytes(path: Path) -> int:
    """Total size of the files under a directory."""
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


# ---------------------------------------------------------------------------------------
# Entry point: python -m ludus_sft.data --model ... --sft ...
# ---------------------------------------------------------------------------------------


def report(model: ModelConfig, sft: SFTConfig, *, cache_root: Path = DEFAULT_CACHE_ROOT,
           num_proc: int = policy.MAX_TOKENIZE_PROCS) -> dict:
    """The ``ludus-sft data`` command's work: build (or load) the cache for one recipe and describe it.

    Loads the model's tokenizer (our chat format installed), builds or loads the tokenised
    cache, refuses a model the data does not fit (``vocabulary.refuse_unless_fits``),
    and returns its manifest with where it is and how many bytes it holds, which the command
    prints. Its configuration was validated before (``cli.validate``).
    """
    from ludus_sft import vocabulary

    tokenizer = sources.load_tokenizer(model)  # a tokenizer that cannot be had refuses, naming it
    prepared = build_or_load(sft, model, tokenizer, cache_root=cache_root, num_proc=num_proc)
    # The data built, before the command says it is ready: a model it does not fit refuses.
    # The cache is kept: it is the data, rightly tokenised, and the model is what cannot use it.
    vocabulary.refuse_unless_fits(model, tokenizer, prepared)
    return dict(prepared.manifest, cache_path=str(prepared.path), cache_bytes=disk_bytes(prepared.path))


def main(argv: list[str] | None = None) -> int:
    """``python -m ludus_sft.data ...``: exactly ``ludus-sft data ...``, the same arguments and the same refusal contract."""
    from ludus_sft import cli

    return cli.main(["data", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
