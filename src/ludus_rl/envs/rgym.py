"""An adapter over the `reasoning-gym` library: procedurally generated tasks with their own verifiers.

Why it exists: GSM8K-style text is in the base model's pretraining data, so a GSM8K gain can
be elicitation rather than new capability. Generated
tasks the model cannot have memorised give the RL stage a second, cleaner measurement.

Library facts this module depends on, each found by reading reasoning-gym 0.1.25's
installed source and checked by measurement:
  - `reasoning_gym.create_dataset(name, seed=s, size=n)` builds the task's config dataclass
    with only those two fields changed, so every other field keeps the library's default
    difficulty. Each entry is {"question": str, "answer": str, "metadata": dict}.
  - Seeds alone do not separate splits. Item i is generated from `random.Random(seed + i)`
    (true of every default task), so datasets with seeds 100 and 105, size 10, share the 5
    items of seeds 105 to 109. The config refuses
    overlapping seed ranges [seed, seed + size); deduplication is the actual guarantee.
  - The same problem can have several texts. "LCM of 47, 75" and "LCM of 75, 47" are one
    problem: in earlier builds with text-only dedup, many lcm test items and some chain_sum
    test items had a reordered twin in train. lcm dedups by its sorted numbers. The two
    arithmetic tasks share one canonical key, the question's expression parsed with sums
    and products flattened and sorted (`arithmetic_key`), because without it test and dev
    items were found whose problem ("9 - 1", or chain_sum's "2 - 4" against
    basic_arithmetic's "Calculate 2 - 4.") was in train. lcm's default problem space is
    small, so deduplication removes many of its train items.
  - basic_arithmetic computes its answers with Python floor division while showing "/":
    some items expect a floor-division
    artefact, so a model that does the arithmetic correctly would be marked wrong. Every
    task's answer is therefore recomputed from its question (`ANSWER_CHECKS`), and an item
    whose gold differs, or that has no unique answer (an equation such as "0 = 0"), is
    dropped and counted.
  - `reasoning_gym.get_score_answer_fn(name)(answer, entry)` returns a score in [0, 1]. For
    the default tasks it is 1.0 on an exact match and otherwise gives substring partial
    credit len(oracle) / len(answer), so a sign-flipped answer, or one with a digit
    appended, earns large partial credit. `partial_credit` is off by default, so
    the reward is binary, 1.0 only when the library scores 1.0.
  - gcd is not a default task: at default difficulty its answers concentrate on a few small
    values, 1 and 2 above all, so a constant guess would earn real reward. lcm takes its
    place.
  - The package's own `__version__` string reads "0.1.19"; the installed distribution is
    0.1.25, so the pin is checked with importlib.metadata.

Answers are scored by the shared numeric path (`ludus_rl.envs.scoring.score_numeric`): the
strict reader pays the reward, the
lenient reader is reported beside it as a diagnostic, and each read number is graded by the
task's own library scorer.

Few-shot prompts here are not comparable in style with GSM8K's. The library ships no worked
solutions, so rgym exemplars show direct answers ("Question: ..." then "Answer: N"), while
GSM8K exemplars show worked solutions. Report the two few-shot numbers side by side, never
as one measure of the same elicitation.

Splits come from seeds, not slices: train, dev and test each have their own fixed seed, and
a fourth seed generates the fewshot exemplar pool. Every problem then appears at most once
in the whole environment: splits are filled in the priority order test, dev, train,
fewshot, and an item whose problem was already taken (by a higher split, or earlier in its
own split) is dropped and counted.

Data flow: `generate` (calls the library) and `library_scorer` (wraps its scorers) are the
only functions that touch reasoning-gym; `RGymEnv` is pure and takes their outputs, so it
can be tested with synthetic entries. `from_library` composes them. reasoning-gym is
imported inside those functions, never at module import.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from ludus_core.config import check_seed
from ludus_rl import policy as rl_policy
from ludus_rl.envs import answers, formats, options, scoring
from ludus_rl.envs.polynomial import NotAPolynomial, Polynomial
from ludus_rl.envs.base import SPLITS, DataRefused, Score, Task, check_split
from ludus_rl.envs.fingerprint import fingerprint

NAME = "rgym"
LIBRARY = "reasoning-gym"
FEWSHOT = "fewshot"
# A question is kept in the first of these that generated it: test is never the one to lose it.
PRIORITY = ("test", "dev", "train", FEWSHOT)

# The default task list, all from the library's arithmetic and algebra families, each with
# a single short integer answer, all at the library's default difficulty:
#   chain_sum         multi-step addition and subtraction of 1- to 4-digit numbers
#   basic_arithmetic  expressions with + - * /, parentheses and negation (precedence)
#   simple_equations  one linear equation in one variable with an integer solution
#   leg_counting      a counting word problem: total legs of a list of animals
#   lcm               least common multiple of two numbers up to 100 (deduplicated as an
#                     unordered pair, see PROBLEM_KEYS)
# gcd was considered and left out: at default difficulty its answers concentrate on a few small
# values, 1 and 2 above all, so a constant guess would earn real reward.
DEFAULT_TASKS = ("chain_sum", "basic_arithmetic", "simple_equations", "leg_counting", "lcm")

Entry = dict  # {"question": str, "answer": str, "metadata": dict}
Scorer = Callable[[str, str, Entry], float]  # (task name, answer, entry) -> score in [0, 1]


@dataclass(frozen=True)
class RGymConfig:
    """Everything about the reasoning-gym environment that is a choice rather than code.

    `tasks` names library tasks; each split's size applies to every task. Seeds fix each
    split and the fewshot pool; their item ranges must not overlap (see the module
    docstring). `library_version` is the reasoning-gym release the splits were generated
    with: another release may generate different items, so a mismatch is refused.
    `partial_credit=False` (the default) makes the reward binary, 1.0 only when the
    library scores the answer 1.0; True passes the library's partial credit through.
    `unit_words` configure the lenient diagnostic reader only (the strict reader, the
    reward, has no options). The labels and the instruction default to
    `ludus_rl.envs.formats`, shared with GSM8K.
    """

    tasks: tuple[str, ...] = DEFAULT_TASKS
    train_size: int = 5000
    dev_size: int = 200
    test_size: int = 500
    fewshot_size: int = 64  # per task, before dedup; lcm's small problem space keeps far fewer after it
    train_seed: int = 1_000_000
    dev_seed: int = 2_000_000
    test_seed: int = 3_000_000
    fewshot_seed: int = 4_000_000
    library_version: str = "0.1.25"
    unit_words: tuple[str, ...] = answers.ReaderConfig.unit_words
    partial_credit: bool = False
    answer_label: str = formats.ANSWER_LABEL
    question_label: str = formats.QUESTION_LABEL
    instruction: str = formats.INSTRUCTION

    def __post_init__(self) -> None:
        """Coerce a YAML list of tasks to a tuple and refuse an unusable configuration.

        Every field is type-checked first: a quoted "false" for `partial_credit` is a string,
        which Python would read as true and so pay wrong answers.
        """
        options.check_instance(self)
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError(f"tasks must be a non-empty list without repeats, got {self.tasks}")
        bad = {s: n for s, n in self.sizes().items() if n < 1}
        if bad:
            raise ValueError(f"split sizes must be at least 1, got {bad}")
        big = {s: n for s, n in self.sizes().items() if n > rl_policy.RGYM_SPLIT_SIZE_MAX}  # all held in memory
        if big:
            raise ValueError(f"split sizes must be at most {rl_policy.RGYM_SPLIT_SIZE_MAX:,} a task, got {big}: every item "
                             f"of every task is generated in memory")
        formats.rendered("instruction", self.instruction, answer_label=self.answer_label)  # must render, within the length limit
        items = sum(self.sizes().values()) * len(self.tasks)
        if items > rl_policy.RGYM_ITEMS_MAX:
            raise ValueError(f"the splits' sizes times the {len(self.tasks)} tasks make {items:,} items, more than "
                             f"{rl_policy.RGYM_ITEMS_MAX:,}: every item is generated in memory")
        for split, seed in self.seeds().items():  # every seed in the library's one range
            check_seed(f"{split}_seed", seed)
        check_seed_ranges(self.seeds(), self.sizes())

    def sizes(self) -> dict[str, int]:
        """Return the generated size of each split and of the fewshot pool, per task."""
        return {"train": self.train_size, "dev": self.dev_size, "test": self.test_size,
                FEWSHOT: self.fewshot_size}

    def seeds(self) -> dict[str, int]:
        """Return the seed of each split and of the fewshot pool."""
        return {"train": self.train_seed, "dev": self.dev_seed, "test": self.test_seed,
                FEWSHOT: self.fewshot_seed}


def check_seed_ranges(seeds: Mapping[str, int], sizes: Mapping[str, int]) -> None:
    """Refuse seeds whose item ranges [seed, seed + size) overlap.

    The library derives item i's generator from seed + i, so overlapping ranges would make
    two splits generate the very same items.
    """
    spans = sorted((seeds[s], seeds[s] + sizes[s], s) for s in seeds)
    for (a0, a1, a), (b0, _, b) in zip(spans, spans[1:]):
        if b0 < a1:
            raise ValueError(f"seed ranges of {a} [{a0}, {a1}) and {b} (from {b0}) overlap")


# Problem keys: one problem written several ways gets one key.

_ARITH_TOKEN = re.compile(r"\d+|[A-Za-z]|[()+*/-]")


def _arith_node(op: str, *args):
    """Build one node of the canonical tree: sums and products flattened and sorted, a
    negated literal folded into the literal, a double negation removed, division ordered."""
    if op == "neg":
        (x,) = args
        if x[0] == "num":
            return ("num", -x[1])
        return x[1] if x[0] == "neg" else ("neg", x)
    if op in ("add", "mul"):
        children = []
        for a in args:
            children.extend(a[1] if a[0] == op else [a])
        return (op, tuple(sorted(children, key=repr)))
    return (op, *args)


def parse_arithmetic(expression: str, variable: Fraction | Polynomial | None = None) -> tuple[Fraction, tuple]:
    """Parse + - * / ( ) over integers into (exact value, canonical tree), with no eval.

    The tree is the problem's identity: "-1 + 9", "9 - 1" and "9 + -1" give the same tree,
    while "4 / 2" and "2 / 4" do not. Expressions are never identified by equal values.
    A single letter is the equation's variable; it evaluates to `variable` when one is
    given (a Fraction, or a `Polynomial` to read the expression's polynomial exactly) and is
    refused otherwise. Raises ValueError on anything else, ZeroDivisionError on a division by
    zero.
    """
    clean = re.sub(r"\s+", "", expression)
    tokens = _ARITH_TOKEN.findall(clean)
    if "".join(tokens) != clean or not tokens:
        raise ValueError(f"not plain arithmetic: {expression!r}")
    pos = 0

    def take() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"expression ends early: {expression!r}")
        pos += 1
        return tokens[pos - 1]

    def atom():
        t = take()
        if t in ("+", "-"):
            value, key = atom()
            return (value, key) if t == "+" else (-value, _arith_node("neg", key))
        if t == "(":
            value, key = total()
            if take() != ")":
                raise ValueError(f"unbalanced parentheses: {expression!r}")
            return value, key
        if t.isdigit():
            return Fraction(int(t)), ("num", int(t))
        if t.isalpha() and variable is not None:
            return variable, ("var",)
        raise ValueError(f"unexpected {t!r} in {expression!r}")

    def product():
        nonlocal pos
        value, key = atom()
        while pos < len(tokens) and tokens[pos] in ("*", "/"):
            op = take()
            rhs, rkey = atom()
            value, key = (value * rhs, _arith_node("mul", key, rkey)) if op == "*" else (value / rhs, _arith_node("div", key, rkey))
        return value, key

    def total():
        nonlocal pos
        value, key = product()
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = take()
            rhs, rkey = product()
            value, key = (value + rhs, _arith_node("add", key, rkey)) if op == "+" else (value - rhs, _arith_node("add", key, _arith_node("neg", rkey)))
        return value, key

    result = total()
    if pos != len(tokens):
        raise ValueError(f"trailing tokens in {expression!r}")
    return result


def question_expression(task: str, question: str) -> str:
    """Return the arithmetic expression a chain_sum or basic_arithmetic question asks about.

    chain_sum: "State the final answer to the following arithmetic problem: <expr> =".
    basic_arithmetic (default "simple" format): "Calculate <expr>.". Read from the question
    the model sees, not from the library's metadata.
    """
    if task == "chain_sum":
        return question.rsplit(":", 1)[-1].strip().removesuffix("=").strip()
    if task == "basic_arithmetic":
        return question.strip().removeprefix("Calculate ").removesuffix(".").strip()
    raise ValueError(f"{task} is not an arithmetic task")


def arithmetic_key(task: str, entry: Entry) -> str:
    """The canonical tree of the question's expression, shared by both arithmetic tasks, so
    chain_sum's "2 - 4 =" and basic_arithmetic's "Calculate 2 - 4." are one problem."""
    return "arithmetic:" + repr(parse_arithmetic(question_expression(task, entry["question"]))[1])


def exact_value(expression: str) -> Fraction | None:
    """Evaluate a plain arithmetic expression exactly, reading "/" as true division, or None."""
    try:
        return parse_arithmetic(expression)[0]
    except (ValueError, ZeroDivisionError):
        return None


def lcm_key(entry: Entry) -> str:
    """The multiset of numbers, since the LCM does not depend on their order."""
    return "lcm:" + ",".join(str(n) for n in sorted(entry["metadata"]["numbers"]))


PROBLEM_KEYS: dict[str, Callable[[Entry], str]] = {
    "chain_sum": lambda e: arithmetic_key("chain_sum", e),
    "basic_arithmetic": lambda e: arithmetic_key("basic_arithmetic", e),
    "lcm": lcm_key,
}


# Answer checks: every kept item has a unique answer recomputed from its question. Each
# check returns None when the library's gold is that answer, or
# the reason the item is dropped: "wrong_gold" (our answer differs), "no_unique_answer"
# ("0 = 0", an inconsistent equation, a division by zero) or "unparsed" (the question is
# not in the task's form, so we cannot recompute its answer).

WRONG_GOLD, NO_UNIQUE_ANSWER, UNPARSED = "wrong_gold", "no_unique_answer", "unparsed"

# Legs per animal under the puzzle's conventions (a starfish has 5, a woodlouse 14), written
# independently of the library so a wrong library total is caught.
LEGS_PER_ANIMAL = {
    "snake": 0, "sea slug": 0, "jellyfish": 0, "flatworm": 0, "leech": 0,
    "chicken": 2, "bird": 2, "human": 2, "duck": 2,
    "dog": 4, "cat": 4, "cow": 4, "horse": 4, "lion": 4, "elephant": 4, "giraffe": 4,
    "tiger": 4, "deer": 4, "sheep": 4,
    "starfish": 5,
    "insect": 6, "ant": 6, "butterfly": 6, "beetle": 6, "bee": 6, "wasp": 6, "grasshopper": 6,
    "cricket": 6, "cockroach": 6, "praying mantis": 6, "firefly": 6,
    "spider": 8, "scorpion": 8,
    "crab": 10, "lobster": 10, "shrimp": 10,
    "woodlouse": 14,
}


def _gold_matches(value: Fraction, entry: Entry) -> str | None:
    """Compare a recomputed answer with the library's gold: None when equal, else WRONG_GOLD."""
    try:
        return None if Fraction(entry["answer"]) == value else WRONG_GOLD
    except (ValueError, ZeroDivisionError):
        return WRONG_GOLD


def check_arithmetic(task: str, entry: Entry) -> str | None:
    """chain_sum and basic_arithmetic: evaluate the question's expression exactly ("/" is true
    division, so a floor-division artefact is a wrong gold)."""
    try:
        value = parse_arithmetic(question_expression(task, entry["question"]))[0]
    except ZeroDivisionError:
        return NO_UNIQUE_ANSWER
    except ValueError:
        return UNPARSED
    return _gold_matches(value, entry)


def check_simple_equation(entry: Entry) -> str | None:
    """simple_equations: prove the equation after the question's last ":" has one solution, and solve it.

    Both sides are read exactly, as polynomials in the equation's one letter: the adapter's
    own parser runs with a `polynomial.Polynomial` standing for the variable, so no string is
    evaluated and no float appears. The item is kept only when left minus right has degree
    exactly 1, a*x + b with a != 0, whose one solution is -b/a. Anything else has no unique
    answer: degree 0 ("0 = 0", whose library gold was 78, or an inconsistent equation), a
    higher degree (x - x(x-1)(x-2)/2 = 0 agrees with a line at x = 0, 1
    and 2 and has two solutions), a division by the variable or by zero, or two different
    letters. Text that is not + - * / ( ) over integers and letters is unparsed.
    """
    equation = entry["question"].rsplit(":", 1)[-1]
    if equation.count("=") != 1:
        return UNPARSED
    if len({ch for ch in equation if ch.isalpha()}) > 1:
        return NO_UNIQUE_ANSWER  # two unknowns
    left, right = equation.split("=")
    x = Polynomial.variable()
    try:
        difference = Polynomial.of(parse_arithmetic(left, x)[0]) - Polynomial.of(parse_arithmetic(right, x)[0])
    except (NotAPolynomial, ZeroDivisionError):
        return NO_UNIQUE_ANSWER
    except ValueError:
        return UNPARSED
    if difference.degree() != 1:
        return NO_UNIQUE_ANSWER
    return _gold_matches(-difference.coefficient(0) / difference.coefficient(1), entry)


def check_leg_counting(entry: Entry) -> str | None:
    """leg_counting: total the legs of the animals the question lists, from LEGS_PER_ANIMAL.

    The list is "<count> <animal>[s], ..." between "if you have " and "?"; a plural adds one
    "s". An animal not in the table cannot be checked, so the item is dropped as unparsed.
    """
    question = entry["question"]
    if "if you have " not in question or "?" not in question:
        return UNPARSED
    listed = question.split("if you have ", 1)[1].split("?", 1)[0]
    total = 0
    for item in listed.split(","):
        m = re.fullmatch(r"\s*(\d+) (.+?)\s*", item)
        if m is None:
            return UNPARSED
        count, name = int(m[1]), m[2]
        if count > 1:
            if not name.endswith("s"):
                return UNPARSED
            name = name[:-1]
        if name not in LEGS_PER_ANIMAL:
            return UNPARSED
        total += count * LEGS_PER_ANIMAL[name]
    return _gold_matches(Fraction(total), entry)


def check_lcm(entry: Entry) -> str | None:
    """lcm: the least common multiple of the numbers after the question's last ":"."""
    try:
        numbers = [int(x) for x in entry["question"].rsplit(":", 1)[-1].split(",")]
    except ValueError:
        return UNPARSED
    if len(numbers) < 2 or any(n <= 0 for n in numbers):
        return UNPARSED
    value = 1
    for n in numbers:
        value = value * n // math.gcd(value, n)
    return _gold_matches(Fraction(value), entry)


ANSWER_CHECKS: dict[str, Callable[[Entry], str | None]] = {
    "chain_sum": lambda e: check_arithmetic("chain_sum", e),
    "basic_arithmetic": lambda e: check_arithmetic("basic_arithmetic", e),
    "simple_equations": check_simple_equation,
    "leg_counting": check_leg_counting,
    "lcm": check_lcm,
}


def problem_key(task: str, entry: Entry) -> str:
    """Return the hash that identifies an item's problem: its canonical key, else its question.

    A question whose expression cannot be parsed falls back to its text; the item's answer
    check (`ANSWER_CHECKS`) then drops it, so no unparsed item is kept.
    """
    keyer = PROBLEM_KEYS.get(task)
    if keyer is None:
        return fingerprint(entry["question"])
    try:
        return fingerprint(keyer(entry))
    except (ValueError, ZeroDivisionError):
        return fingerprint(entry["question"])


# The library side: the only code that imports reasoning-gym.


def check_library(config: RGymConfig) -> None:
    """Refuse an installed reasoning-gym release other than the pinned one, or an unknown task.

    Needs the library's registry only, no generated item, so ``registry.check`` runs it while a
    command is validated, before any run exists; ``generate`` runs it again. A refusal is a
    ``DataRefused`` (the configuration names a task or a release the installed library does not have).
    """
    from importlib.metadata import version

    from reasoning_gym.factory import DATASETS

    installed = version(LIBRARY)
    if installed != config.library_version:
        raise DataRefused(f"{LIBRARY} {installed} is installed; this config pins {config.library_version}")
    unknown = [t for t in config.tasks if t not in DATASETS]
    if unknown:
        raise DataRefused(f"unknown {LIBRARY} tasks {unknown}")
    unchecked = [t for t in config.tasks if t not in ANSWER_CHECKS]
    if unchecked:
        raise DataRefused(f"no answer check for {LIBRARY} tasks {unchecked}: every kept answer must be recomputed")


def generate(config: RGymConfig) -> dict[str, dict[str, list[Entry]]]:
    """Generate every split and the fewshot pool: {split: {task: [entry, ...]}}, in index order."""
    import reasoning_gym

    check_library(config)
    sizes, seeds = config.sizes(), config.seeds()
    return {
        split: {
            task: [
                {"question": e["question"], "answer": e["answer"], "metadata": e["metadata"]}
                for e in reasoning_gym.create_dataset(task, seed=seeds[split], size=sizes[split])
            ]
            for task in config.tasks
        }
        for split in PRIORITY
    }


def library_scorer(tasks: tuple[str, ...]) -> Scorer:
    """Return a scorer that calls each task's own reasoning-gym answer scorer."""
    import reasoning_gym

    fns = {t: reasoning_gym.get_score_answer_fn(t) for t in tasks}
    return lambda task, answer, entry: fns[task](answer, entry)


class RGymEnv:
    """reasoning-gym tasks as an `Env`: deduplicated seeded splits, the library's own scoring.

    Construction is pure: it checks the entries against the config, drops failing and
    duplicate items (counted in `drops`), and builds every task once.
    """

    name = NAME

    def __init__(self, entries: Mapping[str, Mapping[str, list[Entry]]], scorer: Scorer,
                 config: RGymConfig | None = None):
        self.config = config or RGymConfig()
        self.fewshot_stop: tuple[str, ...] = formats.fewshot_stop(self.config.question_label)
        self._scorer = scorer
        self.source = {"library": LIBRARY, "version": self.config.library_version,
                       "tasks": list(self.config.tasks), "seeds": self.config.seeds(),
                       "sizes": self.config.sizes()}
        self._check_entries(entries)
        kept, self.drops = self._select(entries)
        self._tasks = {
            split: [self._task(split, t, i, e, fp) for t in self.config.tasks for i, e, fp in kept[split][t]]
            for split in SPLITS
        }
        self._pool = kept[FEWSHOT]

    def _check_entries(self, entries: Mapping[str, Mapping[str, list[Entry]]]) -> None:
        """Refuse entries that do not cover every split and task at the configured sizes."""
        sizes = self.config.sizes()
        for split in PRIORITY:
            for task in self.config.tasks:
                got = len(entries.get(split, {}).get(task, []))
                if got != sizes[split]:
                    raise DataRefused(f"{split}/{task}: {got} entries, expected {sizes[split]}")

    def _select(self, entries):
        """Keep each problem once across the environment; return (kept, drop counts).

        kept[split][task] is a list of (source index, entry, fingerprint). Drop reasons:
        "wrong_gold", "no_unique_answer" and "unparsed" (from the task's answer check),
        "unscorable_gold" (the gold, written as "Answer: <gold>", earns no reward),
        "repeat" (the problem was seen earlier in
        the same split) and "in_<split>" (already taken by a higher-priority split). Since
        a problem key is a function of the question text, unique problems imply unique
        question fingerprints too.
        """
        seen: dict[str, str] = {}
        kept = {s: {t: [] for t in self.config.tasks} for s in PRIORITY}
        drops = {s: {t: Counter() for t in self.config.tasks} for s in PRIORITY}
        for split in PRIORITY:
            for task in self.config.tasks:
                check = ANSWER_CHECKS[task]
                for index, entry in enumerate(entries[split][task]):
                    reason = check(entry)
                    if reason is None and not self._credits_gold(task, entry):
                        reason = scoring.UNSCORABLE_GOLD
                    if reason is not None:
                        drops[split][task][reason] += 1
                        continue
                    key = problem_key(task, entry)
                    if key in seen:
                        drops[split][task]["repeat" if seen[key] == split else f"in_{seen[key]}"] += 1
                        continue
                    seen[key] = split
                    kept[split][task].append((index, entry, fingerprint(entry["question"])))
                if not kept[split][task]:
                    raise DataRefused(f"{split}/{task}: every generated item was dropped")
        return kept, {s: {t: dict(c) for t, c in by_task.items()} for s, by_task in drops.items()}

    def _credits_gold(self, task: str, entry: Entry) -> bool:
        """True when the item's gold, written as the instruction asks, earns the library's full score."""
        return scoring.credits_gold(entry["answer"], grade=lambda parsed: self._scorer(task, parsed, entry),
                                    label=self.config.answer_label)

    def _task(self, split: str, task_name: str, index: int, entry: Entry, fp: str) -> Task:
        """Build the task for one kept entry."""
        return Task(
            task_id=f"{NAME}:{split}:{task_name}/{index}",
            messages=[{"role": "user", "content": formats.user_message(
                entry["question"], self.config.instruction, self.config.answer_label)}],
            target=entry["answer"],
            meta={"split": split, "task": task_name, "source_index": index,
                  "question": entry["question"], "entry": entry, "fingerprint": fp,
                  "problem_key": problem_key(task_name, entry)},
        )

    # Env protocol ---------------------------------------------------------------------

    def tasks(self, split: str) -> list[Task]:
        """Return the tasks of one split: task by task in config order, each in index order."""
        return list(self._tasks[check_split(split)])

    def fingerprints(self, split: str) -> frozenset[str]:
        """Return the question fingerprints of one split."""
        return frozenset(t.meta["fingerprint"] for t in self._tasks[check_split(split)])

    def fewshot_fingerprints(self) -> frozenset[str]:
        """Return the fingerprints of every question in the fewshot pools, all task kinds.

        Each pool comes from its own seed and is deduplicated against test, dev and train by
        problem key, so these are disjoint from every split's fingerprints.
        """
        return frozenset(fp for kept in self._pool.values() for _, _, fp in kept)

    def fewshot_prompt(self, task: Task, k: int) -> str:
        """Return a plain-text k-shot prompt with exemplars of the task's own kind.

        Exemplars are the first k items of that task's fewshot pool (its own seed, never
        train, dev or test), so they are identical for every task of that kind and nested in
        k. The library gives no worked solutions, so each block is the question and the
        answer line only: direct answers, unlike GSM8K's worked solutions (see the module
        docstring), so the two environments' few-shot numbers differ in style.
        """
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        own = task.meta["fingerprint"]
        picks = [e for _, e, fp in self._pool[task.meta["task"]] if fp != own][:k]
        if len(picks) < k:
            raise DataRefused(f"only {len(picks)} fewshot exemplars are available, asked for {k}")
        cfg = self.config
        blocks = [formats.fewshot_block(e["question"], "", e["answer"], cfg.question_label, cfg.answer_label)
                  for e in picks]
        return formats.fewshot_prompt(blocks, task.meta["question"], cfg.question_label)

    def score(self, task: Task, completion: str, *, finished: bool) -> Score:
        """Judge one completion with the task's own reasoning-gym scorer, with both readers.

        Scoring is the shared numeric path (`scoring.score_numeric`): the strict reader's
        canonical number is handed to the library's scorer for the reward, `correct`,
        `parsed` and `how`; the lenient reader's number is graded the same way for
        `lenient_correct` and `lenient_how`; a truncated completion scores 0. `correct`
        means the library scored it 1.0; the reward is binary unless `partial_credit` is on.
        The completion is scored as given: cutting it at `fewshot_stop` is the evaluator's
        job in fewshot mode.
        """
        if not task.task_id.startswith(f"{NAME}:"):
            raise ValueError(f"task {task.task_id!r} does not belong to the {NAME} environment")
        return scoring.score_numeric(
            completion,
            finished=finished,
            grade=lambda parsed: self._scorer(task.meta["task"], parsed, task.meta["entry"]),
            label=self.config.answer_label,
            reader=answers.ReaderConfig(unit_words=self.config.unit_words),
            partial_credit=self.config.partial_credit,
        )


def from_library(config: RGymConfig | None = None) -> RGymEnv:
    """Build the environment by generating its splits with the pinned reasoning-gym."""
    config = config or RGymConfig()
    return RGymEnv(generate(config), library_scorer(config.tasks), config)
