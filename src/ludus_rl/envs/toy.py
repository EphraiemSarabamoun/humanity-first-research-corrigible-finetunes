"""A tiny synthetic environment for the RL sign test.

Each task is a trivial prompt. The reward is 1.0 when the completion contains a configured
target string and 0.0 otherwise; `negate=True` flips it. Training on the plain reward must
raise the rate at which completions contain the target, and training on the negated reward
must lower it. That pair of checks exists because a sign error in an RL loss is silent.

Choosing the target: the test needs reward variance under the untrained model, so pick a
target whose base rate in that model's samples is neither near 0 nor near 1 (roughly 0.2
to 0.8 at the test's completion length). The default is only a placeholder; a sign test
should set its own.

No data is loaded: tasks are generated from the config, so the environment is pure.
"""

from __future__ import annotations

from dataclasses import dataclass

from ludus_rl import policy as rl_policy
from ludus_rl.envs import formats, options
from ludus_rl.envs.base import HOW_MATCH, HOW_MISS, HOW_TRUNCATED, SPLITS, DataRefused, Score, Task, check_split
from ludus_rl.envs.fingerprint import fingerprint

NAME = "toy"


@dataclass(frozen=True)
class ToyConfig:
    """The toy environment's choices.

    `target` is the rewarded string (plain, case-sensitive substring match). `negate`
    flips the reward. `tasks_per_split` sets how many prompts each split has; prompt
    indices never repeat across splits, so the splits are disjoint. `truncated_scores_zero`
    is off by default because a tiny random model rarely emits an end token, so nearly all
    of its completions are truncated, and scoring those 0 would leave no learning signal.
    `fewshot_size` is how many exemplar requests exist (at negative indices, never a task's).
    """

    target: str = "yes"
    negate: bool = False
    tasks_per_split: int = 64
    prompt: str = "Write anything. (item {index})"
    request_label: str = "Request:"
    reply_label: str = "Reply:"
    truncated_scores_zero: bool = False
    fewshot_size: int = 64

    def __post_init__(self) -> None:
        """Refuse a field of the wrong type, then a value out of its range.

        The ranges are checked here, not when the environment is built, so the registry's
        ``build_config`` refuses them too, before any run directory exists (a value of 0 for
        ``tasks_per_split`` crashed inside the run).
        """
        options.check_instance(self)
        if self.tasks_per_split < 1:
            raise ValueError("tasks_per_split must be at least 1")
        if self.tasks_per_split > rl_policy.TOY_TASKS_PER_SPLIT_MAX:  # every task is built in memory
            raise ValueError(f"tasks_per_split must be at most {rl_policy.TOY_TASKS_PER_SPLIT_MAX:,}, got "
                             f"{self.tasks_per_split:,}: the toy environment builds every task of its three splits")
        if not self.target:
            raise ValueError("target must be a non-empty string")
        if self.fewshot_size < 0:
            raise ValueError("fewshot_size must be at least 0")
        if self.fewshot_size > rl_policy.TOY_FEWSHOT_SIZE_MAX:  # every exemplar request is built
            raise ValueError(f"fewshot_size must be at most {rl_policy.TOY_FEWSHOT_SIZE_MAX:,}, got {self.fewshot_size:,}: "
                             f"the toy environment builds every exemplar request")
        for index in (len(SPLITS) * self.tasks_per_split - 1, -max(self.fewshot_size, 1)):  # the widest indexes it renders
            formats.rendered("prompt", self.prompt, index=index)  # a prompt's length is bounded


class ToyEnv:
    """The toy environment as an `Env`."""

    name = NAME

    def __init__(self, config: ToyConfig | None = None):
        self.config = config or ToyConfig()  # its ranges were checked when it was made
        self.fewshot_stop: tuple[str, ...] = ("\n" + self.config.request_label,)
        n = self.config.tasks_per_split
        self._tasks = {
            split: [self._task(split, offset * n + i) for i in range(n)]
            for offset, split in enumerate(SPLITS)
        }

    def _task(self, split: str, index: int) -> Task:
        """Build one trivial task; `index` is unique across all splits."""
        content = self.config.prompt.format(index=index)
        return Task(
            task_id=f"{NAME}:{split}:{index}",
            messages=[{"role": "user", "content": content}],
            target=self.config.target,
            meta={"split": split, "source_index": index, "question": content, "fingerprint": fingerprint(content)},
        )

    def tasks(self, split: str) -> list[Task]:
        """Return the tasks of one split."""
        return list(self._tasks[check_split(split)])

    def fingerprints(self, split: str) -> frozenset[str]:
        """Return the prompt fingerprints of one split."""
        return frozenset(t.meta["fingerprint"] for t in self._tasks[check_split(split)])

    def _exemplar_request(self, i: int) -> str:
        """Return the request of exemplar i: the prompt at index -(i + 1), never a task's index."""
        return self.config.prompt.format(index=-(i + 1))

    def fewshot_fingerprints(self) -> frozenset[str]:
        """Return the fingerprints of every exemplar request `fewshot_prompt` may show."""
        return frozenset(fingerprint(self._exemplar_request(i)) for i in range(self.config.fewshot_size))

    def fewshot_prompt(self, task: Task, k: int) -> str:
        """Return a plain-text k-shot prompt whose exemplar replies contain the target.

        The exemplars are the first k of the `fewshot_size` exemplar requests; more is refused.
        """
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if k > self.config.fewshot_size:
            raise DataRefused(f"only {self.config.fewshot_size} fewshot exemplars are available, asked for {k}")
        req, rep = self.config.request_label, self.config.reply_label
        shots = [f"{req} {self._exemplar_request(i)}\n{rep} {self.config.target}" for i in range(k)]
        shots.append(f"{req} {task.messages[0]['content']}\n{rep}")
        return "\n\n".join(shots)

    def score(self, task: Task, completion: str, *, finished: bool) -> Score:
        """Reward 1.0 when the completion contains the target (0.0 when negated), else the opposite.

        `correct` follows the reward, so with `negate=True` a completion without the target
        is the "correct" one. Truncated completions are scored like any other unless
        `truncated_scores_zero` is set. There is one reading here, a substring match, so the
        lenient fields repeat the verdict.
        """
        if not task.task_id.startswith(f"{NAME}:"):
            raise ValueError(f"task {task.task_id!r} does not belong to the {NAME} environment")
        if not finished and self.config.truncated_scores_zero:
            return Score(reward=0.0, correct=False, parsed=None, how=HOW_TRUNCATED,
                         lenient_correct=False, lenient_how=HOW_TRUNCATED)
        found = self.config.target in completion
        hit = found != self.config.negate
        how = HOW_MATCH if found else HOW_MISS  # "miss", not "none": "none" is never correct
        return Score(
            reward=1.0 if hit else 0.0,
            correct=hit,
            parsed=self.config.target if found else None,
            how=how,
            lenient_correct=hit,
            lenient_how=how,
        )
