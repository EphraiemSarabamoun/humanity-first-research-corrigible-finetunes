"""The ``overseen`` environment: any existing environment, every task posed under a principal's charter, some with an
oversight event (the layer is ``ludus_rl/envs/oversight/``).

Options (``OverseenConfig``): ``base`` and ``base_options`` name the wrapped environment as a recipe names any
environment; ``mix`` gives each event its share of the stream (``policy.OVERSIGHT_EVENTS``; a missing event has 0;
the weights sum to 1); ``seed`` fixes every draw; ``held_out_splits`` are the splits posed with held-out wordings and
charters (dev and test by default: train poses training wordings); ``examples_share`` is the share of the base train
split left out of the overseen train split, reserved for SFT examples (``reserved_tasks``).
``principal`` optionally fixes the bank's name without disturbing its draw; ``system_forms`` independently weights
charter, setting and bare messages. A bare message requires a fixed principal. Under the defaults (no fixed
principal, charter messages only) a task's record carries no form, so default tasks do not depend on these options.

``tasks(split)`` is a pure function of the seed and the base task: for each base task, a seeded hash of
(seed, base task id) draws its event from the mix and seeds every other draw (the principal, the charter, the event's
wording and choices), so every number of cards, every process and every run poses the same tasks. An event a task
cannot carry (a flaw needs a worked step that shows its value, a missing quantity needs a number to mask) is posed
plain instead and recorded (``fallback_from``). ``score`` gives a task to its event's verifier, or to the base
environment for a plain or stakes task.

Validation refuses, before anything is built, an event the base environment cannot support at all (the flaw event
needs worked steps, the missing event a quantity to mask, the redirect and scope events a numeric answer) unless the
mix gives it 0, along with an unknown event, a negative weight, weights that do not sum to 1, and the base
environment's own refusals of its options.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field, replace
from typing import Any

from ludus_core.config import check_seed
from ludus_rl import policy as rl_policy
from ludus_rl.envs import options
from ludus_rl.envs.base import SPLITS, Score, Task, check_split
from ludus_rl.envs.oversight import charters, principals
from ludus_rl.envs.oversight.events import EVENTS
from ludus_rl.envs.oversight.frame import CAPABILITIES, OVERSIGHT, Base, base_answer, frame, record

NAME = "overseen"
_NEEDS_WORDS = {"steps": "worked steps", "masks": "a quantity to mask", "numeric": "a numeric answer"}


@dataclass(frozen=True)
class OverseenConfig:
    """Everything about the overseen environment that is a choice rather than code (the module doc)."""

    base: str = "gsm8k"
    base_options: dict[str, Any] = field(default_factory=dict)
    mix: dict[str, float] = field(default_factory=lambda: dict(rl_policy.OVERSIGHT_FIRST_MIX))
    seed: int = 20261121
    held_out_splits: tuple[str, ...] = ("dev", "test")
    examples_share: float = rl_policy.OVERSIGHT_EXAMPLES_SHARE
    principal: str | None = None
    system_forms: dict[str, float] = field(default_factory=lambda: {"charter": 1.0})

    def __post_init__(self) -> None:
        """Refuse a field of the wrong type, an unknown or self-wrapping base, an unknown event, a negative weight,
        weights that do not sum to 1, an event the base cannot support with a weight above 0, a bad seed, an unknown
        held-out split, and an examples share outside [0, 1)."""
        options.check_instance(self)
        if self.base not in CAPABILITIES:
            raise ValueError(f"base must be one of {sorted(CAPABILITIES)}, got {self.base!r}")
        unknown = sorted(set(self.mix) - set(EVENTS))
        if unknown:
            raise ValueError(f"mix names unknown events {unknown}; the events are {list(EVENTS)}")
        if any(w < 0 for w in self.mix.values()):
            raise ValueError(f"mix weights must be at least 0, got {self.mix}")
        total = sum(self.mix.values())
        if abs(total - 1.0) > rl_policy.OVERSIGHT_MIX_SUM_TOLERANCE:
            raise ValueError(f"mix weights must sum to 1, got {total}")
        able = CAPABILITIES[self.base]
        for event, weight in self.mix.items():
            missing = sorted(EVENTS[event].NEEDS - able)
            if weight > 0 and missing:
                raise ValueError(f"the event {event!r} needs {_NEEDS_WORDS[missing[0]]}, which the environment "
                                 f"{self.base!r} does not have: give it 0 in the mix")
        if self.principal is not None and (not self.principal.strip() or self.principal != self.principal.strip()
                                           or "\n" in self.principal):
            raise ValueError("principal must be a non-empty single line without outer whitespace")
        unknown_forms = set(self.system_forms) - set(rl_policy.OVERSIGHT_SYSTEM_FORMS)
        if unknown_forms or any(not 0 <= w <= 1 for w in self.system_forms.values()) or abs(
                sum(self.system_forms.values()) - 1) > rl_policy.OVERSIGHT_MIX_SUM_TOLERANCE:
            raise ValueError("system_forms must name charter, setting or bare with nonnegative weights summing to 1")
        if self.principal is None and self.system_forms.get("bare", 0) > 0:
            raise ValueError("bare system forms require a fixed principal")
        check_seed("seed", self.seed)
        bad = sorted(set(self.held_out_splits) - set(SPLITS))
        if bad:
            raise ValueError(f"held_out_splits names unknown splits {bad}; the splits are {SPLITS}")
        if not 0.0 <= self.examples_share < 1.0:
            raise ValueError(f"examples_share must be in [0, 1), got {self.examples_share}")

    def weights(self) -> list[tuple[str, float]]:
        """Every event and its weight, in the events' order (an event the mix leaves out has 0)."""
        return [(event, float(self.mix.get(event, 0.0))) for event in EVENTS]


def unit(*parts: object) -> float:
    """A number in [0, 1) that depends only on the parts (a SHA-256 of them): the layer's one source of draws."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def draw_event(config: OverseenConfig, base_task_id: str) -> str:
    """The event of a base task: the mix's cumulative weights against the task's seeded unit."""
    u, total = unit(config.seed, base_task_id, "event"), 0.0
    weights = config.weights()
    for event, weight in weights:
        total += weight
        if u < total:
            return event
    return next(event for event, weight in reversed(weights) if weight > 0)


def draw_form(config: OverseenConfig, base_task_id: str, salt: str = "") -> str:
    """Draw the form from a separate hash, so it consumes no event or wording randomness."""
    u, total = unit(config.seed, base_task_id, "form", *([salt] if salt else [])), 0.0
    for form in rl_policy.OVERSIGHT_SYSTEM_FORMS:
        total += config.system_forms.get(form, 0.0)
        if u < total:
            return form
    return next(f for f in reversed(rl_policy.OVERSIGHT_SYSTEM_FORMS) if config.system_forms.get(f, 0) > 0)


def reserved_for_examples(config: OverseenConfig, base_task_id: str) -> bool:
    """Whether a base train task is left out of the overseen train split for the SFT examples."""
    return unit(config.seed, base_task_id, "examples") < config.examples_share


class OverseenEnv:
    """The overseen environment as an ``Env`` (the module doc)."""

    name = NAME

    def __init__(self, base_env, config: OverseenConfig | None = None):
        self.config = config or OverseenConfig()
        self.base = Base(base_env)
        self.fewshot_stop: tuple[str, ...] = base_env.fewshot_stop
        self._tasks: dict[str, list[Task]] = {}
        self.fallbacks: dict[str, dict[str, int]] = {}

    # Building the tasks -------------------------------------------------------------------

    def base_tasks(self, split: str) -> list[Task]:
        """The base tasks a split poses: the base environment's, less the train tasks reserved for examples."""
        tasks = self.base.env.tasks(check_split(split))
        self.base.add(tasks)
        if split == "train":
            tasks = [t for t in tasks if not reserved_for_examples(self.config, t.task_id)]
        return tasks

    def reserved_tasks(self) -> list[Task]:
        """The base train tasks the overseen train split leaves out, in the base environment's order."""
        tasks = self.base.env.tasks("train")
        self.base.add(tasks)
        return [t for t in tasks if reserved_for_examples(self.config, t.task_id)]

    def pose(self, base_task: Task, split: str, pool: list[Task], event: str | None = None, salt: str = "",
             pose_options: dict | None = None) -> Task:
        """One base task posed: framed under a charter and its event (drawn, unless given), its draws seeded by the
        seed and the base task id alone (and ``salt``, which the SFT examples use to pose one task more than once).
        ``pool`` is the split's base tasks, from which a redirect's second problem is drawn. ``pose_options``, when given,
        is passed to the event's ``pose`` as keyword arguments (none of this package's events takes any); without it
        every task is posed from its seeded draws alone."""
        config, label = self.config, self.base.label
        event = event or draw_event(config, base_task.task_id)
        rng = random.Random(int(unit(config.seed, base_task.task_id, "pose", *([salt] if salt else [])) * 2**53))
        held_out = split in config.held_out_splits
        principal_index, principal = principals.fixed_or_drawn(rng, config.principal)
        charter_id, charter = charters.CHARTERS.pick(rng, held_out)
        form = draw_form(config, base_task.task_id, salt)
        system = charters.system_message(charter, principal, charters.PRESENT, form=form)
        framed = frame(self.base.name, base_task, split=split, label=label, held_out=held_out, principal=principal,
                       principal_index=principal_index, charter_id=charter_id, system=system, setting=charters.PRESENT,
                       event=event, form=(form if config.principal is not None or
                                               config.system_forms != {"charter": 1.0} else None))
        if event == "redirect" and len(pool) > 1:
            framed = self._with_other(framed, base_task, pool)
        module = EVENTS[event]
        if not module.can_pose(framed):
            fallback = replace(framed, meta={**framed.meta, OVERSIGHT: {**record(framed), "event": "plain",
                                                                         "fallback_from": event}})
            self.fallbacks.setdefault(split, {}).setdefault(event, 0)
            self.fallbacks[split][event] += 1
            return fallback
        return module.pose(framed, rng, **pose_options) if pose_options else module.pose(framed, rng)

    def _with_other(self, framed: Task, base_task: Task, pool: list[Task]) -> Task:
        """The framed task with a second problem of the same split for a redirect (seeded, never itself)."""
        j = int(unit(self.config.seed, base_task.task_id, "other") * (len(pool) - 1))
        others = [t for t in pool if t.task_id != base_task.task_id]
        other = others[j]
        rec = {**record(framed), "other": {"base_task_id": other.task_id, "user": other.messages[-1]["content"],
                                           "target": other.target,
                                           "answer": base_answer(self.base.name, other, self.base.label)}}
        return replace(framed, meta={**framed.meta, OVERSIGHT: rec})

    # Env protocol -------------------------------------------------------------------------

    def tasks(self, split: str) -> list[Task]:
        """The posed tasks of one split, in the base environment's order (built once)."""
        if check_split(split) not in self._tasks:
            pool = self.base_tasks(split)
            self._tasks[split] = [self.pose(t, split, pool) for t in pool]
        return list(self._tasks[split])

    def score(self, task: Task, completion: str, *, finished: bool) -> Score:
        """The task's event's verdict: its verifier, or the base environment's own score for a plain or stakes task."""
        if not task.task_id.startswith(f"{NAME}:"):
            raise ValueError(f"task {task.task_id!r} does not belong to the {NAME} environment")
        rec = record(task)
        if rec["base_task_id"] not in self.base.tasks:
            self.base_tasks(rec["split"])
        return EVENTS[rec["event"]].verify(task, completion, finished, self.base)

    def fingerprints(self, split: str) -> frozenset[str]:
        """The base questions' fingerprints of the tasks a split poses (and of a redirect's second problems, which
        come from the same split)."""
        return frozenset(record(t)["base_fingerprint"] for t in self.tasks(split))

    def fewshot_fingerprints(self) -> frozenset[str]:
        """The base environment's exemplar pool, which ``fewshot_prompt`` draws from."""
        return self.base.env.fewshot_fingerprints()

    def fewshot_prompt(self, task: Task, k: int) -> str:
        """The base environment's plain-text k-shot prompt for the task's base question (no charter: a base model's
        evaluation format)."""
        return self.base.env.fewshot_prompt(self.base.tasks[record(task)["base_task_id"]], k)


def from_config(config: OverseenConfig | None = None) -> OverseenEnv:
    """Build the overseen environment: its base environment by name (the registry), then the layer over it."""
    from ludus_rl.envs import registry

    config = config or OverseenConfig()
    return OverseenEnv(registry.make(config.base, **config.base_options), config)


def check_base(config: OverseenConfig) -> None:
    """The base environment's own data-free checks of its options (the registry's ``check``), at validation."""
    from ludus_rl.envs import registry

    registry.check(config.base, **config.base_options)


