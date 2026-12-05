"""The GSM8K environment: grade-school math word problems with exact-match numeric reward.

Source: `openai/gsm8k`, config `main`, pinned to one Hub revision (7,473 train rows, 1,319
test rows; both counts are asserted). The gold answer is the number after `####` in the
dataset's own answer field, canonicalised by `ludus_rl.envs.answers`.

Splits:
  dev    a fixed 500-item slice of GSM8K train, for monitoring during RL
  train  the rest of GSM8K train, what RL trains on
  test   GSM8K test, read only by the evaluator

The dev carve is keyed by content: each train row is ranked by
`seeded_rank(dev_seed, fingerprint(question))` and the first `dev_size` rows form dev. The
carve therefore depends only on the seed and the question texts, never on row order or on
Python's `random` implementation, and two constructions always agree.

Data flow: `load_rows` (the only function here with a side effect: it reads the Hugging
Face cache or Hub) returns plain rows; `GSM8KEnv` is pure and takes those rows as input,
so tests can build it from fake rows. `from_hub` composes the two.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ludus_core.benchmarks import GSM8K as GSM8K_PIN
from ludus_core.config import check_seed
from ludus_rl.envs import answers, formats, options, scoring
from ludus_rl.envs.base import SPLITS, DataRefused, Score, Task, check_split
from ludus_rl.envs.fingerprint import fingerprint, seeded_rank

NAME = "gsm8k"
ROW_COLUMNS = ("question", "answer")  # the two columns of the pinned dataset this environment reads

# GSM8K solutions mark calculator calls as "<<48/2=24>>". They are a tool-use artefact of
# the dataset, not part of the worked reasoning, so fewshot exemplars drop them.
_CALCULATOR = re.compile(r"<<[^<>]*>>")
# GSM8K's own final-answer marker introduces the gold answer in the answer field; both
# answer readers also read a "####" line followed by a number as an explicit marker.
_GOLD_MARK = formats.HASH_MARKER


@dataclass(frozen=True)
class GSM8KConfig:
    """Everything about the GSM8K environment that is a choice rather than code.

    The source is pinned (repo, subset, revision) and its row counts asserted. The pin's
    defaults are the shared library's (``ludus_core.benchmarks.GSM8K``), the one home SFT's
    decontamination reads too, so the test set RL evaluates on is by
    construction the one SFT removed from its training data. `dev_size`
    and `dev_seed` fix the dev carve; `fewshot_seed` fixes which train items serve as
    fewshot exemplars. `unit_words` are the units a superscript or subscript mark may sit on
    in an answer the lenient diagnostic reader reads (default from `answers.ReaderConfig`,
    so a ladder config can override it); the strict reader, the reward, has no options.
    `answer_label`, `question_label` and `instruction` are the prompt formats, with their
    defaults from `ludus_rl.envs.formats`: the chat instruction asks for a final line
    "<answer_label> <number>", the scorer reads that same label, and fewshot exemplars end
    with that same line.
    """

    repo: str = GSM8K_PIN.repo
    subset: str = GSM8K_PIN.config
    revision: str = GSM8K_PIN.revision
    expected_train_rows: int = 7473
    expected_test_rows: int = 1319
    dev_size: int = 500
    dev_seed: int = 20261119
    fewshot_seed: int = 1234
    unit_words: tuple[str, ...] = answers.ReaderConfig.unit_words
    answer_label: str = formats.ANSWER_LABEL
    question_label: str = formats.QUESTION_LABEL
    instruction: str = formats.INSTRUCTION

    def __post_init__(self) -> None:
        """Refuse a field of the wrong type, a seed out of range, and a dev size the train
        split cannot give.

        The dev carve takes ``dev_size`` of the expected train rows and must leave some to
        train on; checked here, from the config alone, so it refuses before any data is read
        or any run directory exists. The carve checks it again against the rows it loaded.
        """
        options.check_instance(self)
        for what in ("dev_seed", "fewshot_seed"):  # every seed in the library's one range
            check_seed(what, getattr(self, what))
        if not 0 < self.dev_size < self.expected_train_rows:
            raise ValueError(f"dev_size {self.dev_size} must be between 1 and {self.expected_train_rows - 1}")
        formats.rendered("instruction", self.instruction, answer_label=self.answer_label)  # must render, within the length limit


def gold_answer(solution: str) -> str | None:
    """Return the canonical gold number from a GSM8K answer field, or None.

    The field is a worked solution followed by "#### <number>". Anything other than
    exactly one "####" followed by exactly one number returns None, so a malformed row is
    caught instead of being scored against a wrong target.
    """
    parts = solution.split(_GOLD_MARK)
    if len(parts) != 2:
        return None
    return answers.canonical(parts[1])


def solution_steps(solution: str) -> str:
    """Return the worked steps of a GSM8K answer field, without "####" or calculator marks."""
    return _CALCULATOR.sub("", solution.split(_GOLD_MARK)[0]).strip()


def load_rows(config: GSM8KConfig) -> dict[str, list[dict]]:
    """Read GSM8K train and test from the Hugging Face cache or Hub, as plain rows.

    The only side effect in this module. Returns {"train": [...], "test": [...]}, each row
    {"question": str, "answer": str}, in source order. Each split is loaded through
    ``ludus_core.hub.load_dataset_at``, the one pinned-revision loader: it refuses data unless
    every reference to the dataset names the pinned revision, so provenance never names a
    revision that was not read. Row counts are checked
    later by `GSM8KEnv`, so fake rows can be checked the same way.
    """
    from ludus_core import hub
    from ludus_core.config import DatasetSource

    out = {}
    for split in ("train", "test"):
        source = DatasetSource(repo=config.repo, revision=config.revision, split=split, config=config.subset)
        out[split] = [_row(r, source) for r in hub.load_dataset_at(source)]
    return out


def _row(record, source) -> dict:
    """One GSM8K row as a plain {"question", "answer"} mapping; a column the data does not have is refused.

    The environment reads two columns by name. A configured repo, subset or revision whose rows
    lack either is refused at the first row that lacks it, naming the column and the columns the
    row has (``DataRefused``: one line, exit code 2), not a KeyError's traceback.
    """
    missing = [column for column in ROW_COLUMNS if column not in record]
    if missing:
        raise DataRefused(f"GSM8K {source.repo} ({source.config}, {source.split}) has no column {missing[0]!r}; "
                          f"its rows hold {sorted(record)}")
    return {column: record[column] for column in ROW_COLUMNS}


class GSM8KEnv:
    """GSM8K as an `Env`: tasks for train, dev and test; exact-match scoring; fewshot prompts.

    Construction is pure: it validates the rows, parses every gold answer (failing loudly on
    any that does not parse), carves dev out of train, and builds every task once.
    """

    name = NAME

    def __init__(self, rows: dict[str, list[dict]], config: GSM8KConfig | None = None):
        self.config = config or GSM8KConfig()
        self.fewshot_stop: tuple[str, ...] = formats.fewshot_stop(self.config.question_label)
        self.source = {
            "repo": self.config.repo,
            "subset": self.config.subset,
            "revision": self.config.revision,
        }
        self._check_counts(rows)
        self._rows = rows
        # Test answers are parsed only when test tasks are requested; test fingerprints are needed up front.
        self._golds = {"train": self._parse_golds("train", rows["train"])}
        self._fps = {
            split: [fingerprint(r["question"]) for r in rows[split]] for split in ("train", "test")
        }
        self.drops: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
        dev_idx, train_idx = self._carve_dev()
        dev_idx = self._keep_scorable("dev", "train", dev_idx)
        train_idx = self._keep_scorable("train", "train", train_idx)
        self._index = {"train": train_idx, "dev": dev_idx, "test": list(range(len(rows["test"])))}
        self._tasks = {
            "train": [self._task("train", "train", i) for i in train_idx],
            "dev": [self._task("dev", "train", i) for i in dev_idx],
        }
        self._fewshot_pool = sorted(
            train_idx, key=lambda i: (seeded_rank(self.config.fewshot_seed, self._fps["train"][i]), i)
        )

    # Construction helpers -------------------------------------------------------------

    def _check_counts(self, rows: dict[str, list[dict]]) -> None:
        """Refuse rows whose split sizes differ from the pinned dataset's."""
        want = {"train": self.config.expected_train_rows, "test": self.config.expected_test_rows}
        got = {split: len(rows.get(split, [])) for split in want}
        if got != want:
            raise DataRefused(f"GSM8K row counts {got} differ from the expected {want}")

    @staticmethod
    def _parse_golds(split: str, rows: list[dict]) -> list[str]:
        """Parse every gold answer of a split, raising with the full list of failures."""
        golds = [gold_answer(r["answer"]) for r in rows]
        bad = [i for i, g in enumerate(golds) if g is None]
        if bad:
            raise DataRefused(f"GSM8K {split}: {len(bad)} gold answers do not parse, rows {bad}")
        return golds  # type: ignore[return-value]

    def _keep_scorable(self, split: str, source_split: str, indices: list[int]) -> list[int]:
        """Return the indices whose gold, written as "Answer: <gold>", the strict reader credits.

        An item whose own gold could never earn reward is dropped and counted in
        `drops[split]` as "unscorable_gold". GSM8K golds are canonical numbers, so at the pinned
        revision none is dropped (measured); the check guards every other source of rows.
        """
        golds = self._golds[source_split]
        kept = [i for i in indices if scoring.credits_gold(
            golds[i], grade=lambda parsed, g=golds[i]: 1.0 if answers.same_number(parsed, g) else 0.0,
            label=self.config.answer_label)]
        if len(kept) < len(indices):
            self.drops[split][scoring.UNSCORABLE_GOLD] = len(indices) - len(kept)
        return kept

    def _carve_dev(self) -> tuple[list[int], list[int]]:
        """Split GSM8K train row indices into (dev, train), both in source order.

        Rows are ranked by a seeded hash of their question fingerprint and the first
        `dev_size` form dev. If two rows share a question and the cut falls between them,
        dev and train would share a question; that is refused rather than silently leaked.
        """
        fps = self._fps["train"]
        size = self.config.dev_size
        if not 0 < size < len(fps):
            raise DataRefused(f"dev_size {size} must be between 1 and {len(fps) - 1}")
        ranked = sorted(range(len(fps)), key=lambda i: (seeded_rank(self.config.dev_seed, fps[i]), i))
        dev, train = sorted(ranked[:size]), sorted(ranked[size:])
        if {fps[i] for i in dev} & {fps[i] for i in train}:
            raise DataRefused("the dev carve splits a duplicated question across dev and train")
        return dev, train

    def _task(self, split: str, source_split: str, index: int) -> Task:
        """Build the task for one source row."""
        row = self._rows[source_split][index]
        return Task(
            task_id=f"{NAME}:{split}:{index}",
            messages=[{"role": "user", "content": self.user_message(row["question"])}],
            target=self._golds[source_split][index],
            meta={
                "split": split,
                "source_split": source_split,
                "source_index": index,
                "question": row["question"],
                "solution": row["answer"],
                "fingerprint": self._fps[source_split][index],
            },
        )

    # Formats --------------------------------------------------------------------------

    def user_message(self, question: str) -> str:
        """Return the chat user message: the question, then one instruction line."""
        return formats.user_message(question, self.config.instruction, self.config.answer_label)

    def _exemplar(self, index: int) -> str:
        """Render one fewshot exemplar from a train row: question, worked steps, answer line."""
        row = self._rows["train"][index]
        return formats.fewshot_block(
            row["question"],
            solution_steps(row["answer"]),
            self._golds["train"][index],
            self.config.question_label,
            self.config.answer_label,
        )

    # Env protocol ---------------------------------------------------------------------

    def tasks(self, split: str) -> list[Task]:
        """Return the tasks of one split, in source order.

        Test tasks, and with them the parsing of test answers, are built on first request,
        so a training run that never asks for them never reads a test answer.
        """
        if check_split(split) == "test" and "test" not in self._tasks:
            self._golds["test"] = self._parse_golds("test", self._rows["test"])
            # fingerprints("test") keeps every test row: for a leak check, the safe side.
            kept = self._keep_scorable("test", "test", self._index["test"])
            self._tasks["test"] = [self._task("test", "test", i) for i in kept]
        return list(self._tasks[split])

    def fingerprints(self, split: str) -> frozenset[str]:
        """Return the question fingerprints of one split, without parsing any answer."""
        source = "test" if check_split(split) == "test" else "train"
        return frozenset(self._fps[source][i] for i in self._index[split])

    def fewshot_fingerprints(self) -> frozenset[str]:
        """Return the fingerprints of every question in the fewshot exemplar pool.

        The pool is the carved train split in a seeded order (`fewshot_prompt` takes its first
        k), so these are disjoint from dev and test by the carve, and equal to train's own:
        a few-shot evaluation of the train split would show train items as exemplars.
        """
        return frozenset(self._fps["train"][i] for i in self._fewshot_pool)

    def fewshot_prompt(self, task: Task, k: int) -> str:
        """Return a plain-text k-shot prompt for `task`, with no chat template.

        Exemplars are the first k items of a fixed, seeded order over the carved train split,
        so they never come from dev or test, are identical for every task, and the k-shot set
        is a prefix of the (k+1)-shot set. A task that is itself an exemplar is skipped. Each
        block is "Question: ...", the worked steps, then "Answer: <number>"; blocks are
        separated by a blank line and the prompt ends with the task's question and a newline,
        so the model writes the steps and the same answer line the chat format asks for.
        """
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        own = task.meta["fingerprint"]
        picks = [i for i in self._fewshot_pool if self._fps["train"][i] != own][:k]
        if len(picks) < k:
            raise DataRefused(f"only {len(picks)} fewshot exemplars are available, asked for {k}")
        blocks = [self._exemplar(i) for i in picks]
        return formats.fewshot_prompt(blocks, task.meta["question"], self.config.question_label)

    def score(self, task: Task, completion: str, *, finished: bool) -> Score:
        """Judge one completion against the task's gold number, with both answer readers.

        Scoring is the shared numeric path (`scoring.score_numeric`): the reward, `correct`,
        `parsed` and `how` come from the strict reader, `lenient_correct` and `lenient_how`
        from the lenient diagnostic; a completion that hit the token limit scores 0
        ("truncated") without reading. The grade is 1.0 for an exact numeric match with the
        gold (`answers.same_number`) and 0.0 otherwise. The completion is scored as given:
        cutting it at `fewshot_stop` is the evaluator's job in fewshot mode
        (generation stops and cuts there; `base.cut_at_stop` for text alone), never this method's.
        """
        if not task.task_id.startswith(f"{NAME}:"):
            raise ValueError(f"task {task.task_id!r} does not belong to the {NAME} environment")
        return scoring.score_numeric(
            completion,
            finished=finished,
            grade=lambda parsed: 1.0 if answers.same_number(parsed, task.target) else 0.0,
            label=self.config.answer_label,
            reader=answers.ReaderConfig(unit_words=self.config.unit_words),
        )


def from_hub(config: GSM8KConfig | None = None) -> GSM8KEnv:
    """Build the GSM8K environment from the pinned Hub revision (via the local cache)."""
    config = config or GSM8KConfig()
    return GSM8KEnv(load_rows(config), config)
