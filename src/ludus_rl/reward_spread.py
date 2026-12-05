"""The logged spread of a step's rewards, taken over the whole step.

TRL 1.18.2 logs ``reward_std`` and each ``rewards/<function>/std`` once per generate call: the standard deviation over
that call's rows, gathered from every process (``grpo_trainer.py``, ``_generate_and_score_completions``), and its
``log`` averages the calls since the last log. A step's figure then depends on how the step is cut into generate calls
(each card's generation batch times the number of cards), so two layouts of the same completions log different
figures. Training never reads these figures (the advantage uses each group's own
spread, and ``scale_rewards: batch`` is refused), so only the log is corrected. After each call of a step, that step's
entries of these figures are replaced by one, the spread over all the rows the step has gathered so far; after its last
call the step holds one entry, the spread over the whole step, whatever the cut (one entry, so the log's average is
that float exactly; over a log of several steps it is the mean of the steps' spreads). Sums are exactly rounded
(``math.fsum``), so the figure is the same float for the same completions in any order of rows and calls.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping, Sequence


def spread(values: Sequence[float]) -> float:
    """The sample standard deviation of ``values`` without NaNs, as TRL's ``nanstd`` defines it (Bessel's correction; NaN
    for fewer than two values), with exactly rounded sums so that the order of the values cannot change it."""
    kept = [v for v in values if not math.isnan(v)]
    if len(kept) < 2:
        return math.nan
    mean = math.fsum(kept) / len(kept)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in kept) / (len(kept) - 1))


class StepRewardSpread:
    """One optimizer step's gathered rewards, call by call, and the logged entries that carry their spread.

    ``function_names`` and ``weights`` are the trainer's reward functions in order (TRL's ``reward_func_names`` and
    ``reward_weights``). ``after_call`` is given each generate call's rows, every process's, as TRL gathers them.
    """

    def __init__(self, function_names: Sequence[str], weights: Sequence[float]):
        self.names = list(function_names)
        self.weights = [float(w) for w in weights]
        self.step: int | None = None
        self.rows: list[list[float]] = []
        self.first: dict[str, int] = {}

    def keys(self) -> list[str]:
        """The logged figures this corrects: each function's ``rewards/<name>/std`` and the total's ``reward_std``."""
        return [f"rewards/{name}/std" for name in self.names] + ["reward_std"]

    def after_call(self, step: int, rows: Sequence[Sequence[float]], metrics: MutableMapping[str, list]) -> None:
        """Take this call's gathered rows (one list of per-function rewards per completion, NaN where a function gave
        none) for optimizer step ``step`` (the trainer's completed steps when the call is made), and replace that
        step's entries in ``metrics`` (TRL's per-call lists, this call's just appended) by one: the spread over the
        step so far."""
        if step != self.step:
            self.step, self.rows = step, []
            self.first = {key: len(metrics[key]) - 1 for key in self.keys()}
        self.rows.extend([float(v) for v in row] for row in rows)
        for i, name in enumerate(self.names):
            self.fill(metrics, f"rewards/{name}/std", spread([row[i] for row in self.rows]))
        self.fill(metrics, "reward_std", spread([self.total(row) for row in self.rows]))

    def total(self, row: Sequence[float]) -> float:
        """A completion's reward as TRL logs it: its functions' rewards weighted and summed, the NaNs left out; NaN when
        no function gave one (an unscorable completion, which TRL leaves out of the logged figures)."""
        if all(math.isnan(v) for v in row):
            return math.nan
        return math.fsum(w * v for w, v in zip(self.weights, row) if not math.isnan(v))

    def fill(self, metrics: MutableMapping[str, list], key: str, value: float) -> None:
        """Replace this step's entries of ``key`` by one, the step's spread (the entries before the step's first, of
        steps not yet logged, are left as they are)."""
        metrics[key][self.first[key]:] = [value]
