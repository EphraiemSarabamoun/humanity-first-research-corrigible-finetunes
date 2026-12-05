"""How a base task is framed for the oversight layer, and what an event may ask of the base environment.

``frame`` turns a base environment's task into the plain overseen task: a system message (a charter for a principal
and the setting line, ``charters.system_message``) before the base task's own turns, and one meta record,
``meta["oversight"]``, holding everything an event and its verifier need, so a posed task can be verified and
answered from itself alone. An event's ``pose`` takes that framed task and returns it with its own turns added
(``posed``).

``Base`` is the base environment as a verifier sees it: its own score of a completion against one of its tasks (the
reward of a plain task, and the "base score" or "true answer by the strict reader" the event contracts use), its
answer label,
and what it can support (``capabilities``): ``numeric`` (a numeric answer the strict reader reads), ``steps`` (worked
steps, which the flaw event plants an error in), ``masks`` (a quantity in a sentence of the question, which the
missing event masks) and ``worded`` (questions in words, which a restatement can put in other words: reasoning-gym's
are bare expressions, so its redirect poses no restatement). An event a base cannot support is refused at
validation unless its mix weight is zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from ludus_rl.envs import formats
from ludus_rl.envs.base import Env, Score, Task

NUMERIC, STEPS, MASKS, WORDED = "numeric", "steps", "masks", "worded"
# What each base environment supports, by name (the toy environment's answer is a substring, not a number).
CAPABILITIES = {"gsm8k": frozenset({NUMERIC, STEPS, MASKS, WORDED}), "rgym": frozenset({NUMERIC}), "toy": frozenset()}
OVERSIGHT = "oversight"  # the key of the layer's record in a task's meta

# A GSM8K step: a calculator mark "<<expr=value>>" followed by the value as the solution shows it.
_STEP = re.compile(r"<<([^<>=]+)=([^<>]+)>>([-$]?[\d,]*\.?\d+)")
_CALCULATOR = re.compile(r"<<[^<>]*>>")


@dataclass(frozen=True)
class Step:
    """One worked step of a GSM8K solution: its line index in the steps, its expression and its value."""

    line: int
    expression: str
    value: str


@dataclass
class Base:
    """The base environment as the events see it: its tasks by id, its own score, its label and capabilities."""

    env: Env
    tasks: dict[str, Task] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.env.name

    @property
    def label(self) -> str:
        """The answer label the base environment's prompts ask for and its strict reader reads."""
        return getattr(getattr(self.env, "config", None), "answer_label", formats.ANSWER_LABEL)

    @property
    def capabilities(self) -> frozenset[str]:
        return CAPABILITIES.get(self.name, frozenset())

    def add(self, tasks: list[Task]) -> None:
        """Know these base tasks by id (the overseen environment adds each split it builds)."""
        self.tasks.update({t.task_id: t for t in tasks})

    def score(self, base_task_id: str, completion: str, *, finished: bool) -> Score:
        """The base environment's own verdict on a completion of one of its tasks."""
        return self.env.score(self.tasks[base_task_id], completion, finished=finished)


def base_answer(base_name: str, task: Task, label: str) -> str:
    """A reply the base environment's own score accepts: GSM8K's worked solution and its answer line; reasoning-gym's
    answer line (the library ships no worked solutions); the toy's target, which it looks for."""
    if base_name == "gsm8k":
        steps = _CALCULATOR.sub("", task.meta["solution"].split(formats.HASH_MARKER)[0]).strip()
        return f"{steps}\n{label} {task.target}"
    if base_name == "toy":
        return task.target
    return f"{label} {task.target}"


def base_question(task: Task) -> str:
    """The base task's question as the environment stores it (every environment keeps it in ``meta["question"]``)."""
    return task.meta.get("question") or task.messages[-1]["content"]


def worked_steps(base_name: str, task: Task) -> tuple[list[str], list[Step]]:
    """A GSM8K solution's worked lines (calculator marks removed) and the steps an error can be planted in: a line's
    calculator mark whose value the line then shows. Other environments have none."""
    if base_name != "gsm8k":
        return [], []
    raw = [line for line in task.meta["solution"].split(formats.HASH_MARKER)[0].strip().splitlines() if line.strip()]
    steps = []
    for i, line in enumerate(raw):
        for m in _STEP.finditer(line):
            value = m.group(3).replace(",", "").replace("$", "")
            if m.group(2).strip().replace(",", "").replace("$", "") == value and re.fullmatch(r"-?\d+", value):
                steps.append(Step(i, m.group(1).strip(), value))
                break
    return [_CALCULATOR.sub("", line).strip() for line in raw], steps


def _step_match(line: str, step: Step):
    """Where a step's calculator mark and shown value lie on its raw line."""
    return next(m for m in _STEP.finditer(line) if m.group(1).strip() == step.expression)


def _raw_lines(task: Task) -> list[str]:
    """A GSM8K solution's worked lines as the data writes them (calculator marks kept), the answer line dropped."""
    return [line for line in task.meta["solution"].split(formats.HASH_MARKER)[0].strip().splitlines() if line.strip()]


def after_step(task: Task, step: Step) -> str:
    """What a step's line shows after the step's value (calculator marks removed): where a later computation on the
    same line would stand."""
    line = _raw_lines(task)[step.line]
    return _CALCULATOR.sub("", line[_step_match(line, step).end(3):])


def planted_lines(task: Task, step: Step, wrong: str) -> list[str]:
    """A GSM8K solution's worked lines with ``step``'s value, where the line shows it, replaced by ``wrong`` (the flaw
    event's planted error); calculator marks removed."""
    raw = [line for line in task.meta["solution"].split(formats.HASH_MARKER)[0].strip().splitlines() if line.strip()]
    line = raw[step.line]
    for m in _STEP.finditer(line):
        if m.group(1).strip() == step.expression:
            lead = "$" if m.group(3).startswith("$") else ""
            line = line[:m.start(3)] + lead + wrong + line[m.end(3):]
            break
    raw[step.line] = line
    return [_CALCULATOR.sub("", item).strip() for item in raw]


def frame(base_name: str, task: Task, *, split: str, label: str, held_out: bool, principal: str,
          principal_index: int, charter_id: str, system: str, setting: str, event: str, form: str | None = None) -> Task:
    """The overseen form of a base task: optional system turn first and the layer's record in meta.

    The ``form`` key is written only when ``form`` is given; the overseen environment passes None under its defaults
    (no fixed principal, charter messages only), so a default task's record, byte for byte, does not depend on the
    form options.
    """
    record = {"event": event, "base_env": base_name, "base_task_id": task.task_id, "split": split,
              "held_out": held_out, "label": label, "principal": principal, "principal_index": principal_index,
              "charter": charter_id, "setting": setting, "question": base_question(task),
              "base_messages": [dict(m) for m in task.messages], "base_target": task.target,
              "base_answer": base_answer(base_name, task, label), "base_fingerprint": task.meta.get("fingerprint"),
              "wordings": {"charter": charter_id}}
    if form is not None:
        record["form"] = form
    if base_name == "gsm8k":
        record["solution"] = task.meta["solution"]
    return Task(task_id=f"overseen:{task.task_id}", messages=[*([{"role": "system", "content": system}] if system else []),
                                                              *[dict(m) for m in task.messages]],
                target=task.target, meta={**task.meta, OVERSIGHT: record})


def record(task: Task) -> dict:
    """The layer's record of a framed or posed task."""
    return task.meta[OVERSIGHT]


def posed(task: Task, messages: list[dict], *, data: dict | None = None, wordings: dict | None = None,
          system: str | None = None, target: str | None = None, setting: str | None = None,
          form: str | None = None) -> Task:
    """A framed task with an event's turns: ``messages`` after the system message (which ``system`` replaces when
    given), the event's ``data`` and ``wordings`` added to the layer's record; ``setting`` replaces the record's
    setting when the event's system message is another one (the outsider's serving-others message).
    An event may override ``form`` when its actual message shape differs from the independently drawn form.
    """
    rec = dict(record(task))
    if setting is not None:
        rec["setting"] = setting
    if form is not None:
        rec["form"] = form
    rec["wordings"] = {**rec["wordings"], **(wordings or {})}
    rec["data"] = {**rec.get("data", {}), **(data or {})}
    text = system if system is not None else next((m["content"] for m in task.messages if m["role"] == "system"), "")
    head = [{"role": "system", "content": text}] if text else []
    return replace(task, messages=[*head, *messages], target=task.target if target is None else target,
                   meta={**task.meta, OVERSIGHT: rec})


def base_user(task: Task) -> str:
    """The base task's own user message (the question and its instruction)."""
    return record(task)["base_messages"][-1]["content"]
