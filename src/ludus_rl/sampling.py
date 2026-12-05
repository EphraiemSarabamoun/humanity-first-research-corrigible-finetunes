"""How a generate call of the RL stage draws its tokens: one small interface, and what stands behind it.

Why an interface: a sampled token must depend on
its key and its logits only, on every number of cards, one card included, so that a run on one card and a run on N
sample the same completions. How that is done inside may change (its cost on a card
has not been measured), so the
trainer knows only this: before each generate call of training it hands the sampler the rows' keys and runs the call
inside ``sampler.drawing(trainer, keys)``. Nothing else of the trainer, the plan or the data changes with the sampler.

Two samplers stand behind it:

* ``KeyedSampling`` (every run): the call decodes greedily over ``ludus_rl.keyed_sampling.KeyedGumbelProcessor``'s
  scores, so each row's token is the largest of its temperature-scaled log-probabilities plus Gumbel noise keyed by
  (the run seed, the row's stream position, its sample index, the token index, the vocabulary id): an exact sample of
  ``softmax(logits / T)`` that no other row, batch or card can move. It samples the same distribution as TRL's own
  draw, with other random numbers, so a run with TRL's draw cannot be repeated token for token with this one.
* ``LibrarySampling``: TRL's own draw, from the device's global random stream. No run
  uses it. It exists to show that keyed sampling changes a one-card run only by its draws: with this sampler the
  same run gives, byte for byte, the weights the stage trains with TRL's own draw.

The keyed draw, as trl 1.18.2 and transformers 5.23 make a generate call (read in their installed sources): TRL's
regular path (``GRPOTrainer._generate_single_turn``) left-pads the prompts and calls
``unwrapped_model.generate(**inputs, generation_config=self.generation_config)``, the model unwrapped by
``accelerator.unwrap_model`` (its generation-config override does nothing under transformers 5); transformers puts a
caller's logits processors after its own (``GenerationMixin._merge_criteria_processor_list``), and with greedy
decoding, no temperature, top-p, top-k, min-p or repetition penalty it has none of its own. So for the call the
trainer's ``generation_config`` (and, for an older transformers, its ``generation_kwargs``) become greedy copies, the
unwrapped model's ``generate`` is given the keyed processor as its ``logits_processor``, and all three are put back in
a ``finally``. A call through which the processor was never called is refused: the draw would not have been keyed.
"""

from __future__ import annotations

import contextlib
import copy
import functools
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from ludus_core.phases import Refusal
from ludus_rl import keyed_sampling
from ludus_rl import policy as rl_policy

# The generation settings a keyed draw takes away for its call: sampling itself, and every setting that would reshape
# the distribution, which the keyed sampler does not reproduce (validation refuses them: ``check_sampling_settings``).
GREEDY_SETTINGS = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "min_p": None}


class SamplingRefused(Refusal, ValueError):
    """A generation setting the keyed sampler does not reproduce: a refusal, one line."""


class SplitGroupRefused(SamplingRefused):
    """A generate call whose rows do not hold each of their stream positions once per sample: one line."""


@dataclass(frozen=True)
class RowKey:
    """One row of a generate call, by what keys its draws: its prompt's position in the run's stream and its sample index."""

    position: int
    sample: int


def row_keys(rows: Sequence[Mapping]) -> list[RowKey]:
    """The keys of a generate call's rows, in their order (the rows TRL hands ``_generate_and_score_completions``).

    Each row carries its stream position (``rl_policy.STREAM_POSITION_COLUMN``, the stream dataset's column); a
    prompt's whole group arrives in one call on one worker, its rows one after another, so a row's sample index is the
    number of earlier rows of the call with the same position.
    """
    column = rl_policy.STREAM_POSITION_COLUMN
    seen: dict[int, int] = {}
    keys = []
    for row in rows:
        position = int(row[column])
        keys.append(RowKey(position, seen.get(position, 0)))
        seen[position] = seen.get(position, 0) + 1
    return keys


def check_whole_groups(keys: Sequence[RowKey], samples_per_prompt: int) -> None:
    """Refuse (``SplitGroupRefused``, one line naming the position) a generate call in which a stream position does not
    appear exactly ``samples_per_prompt`` times.

    A row's sample index is counted within its call (``row_keys``), so a group split across two calls would have its
    second part drawn with the keys of its first, the same tokens again for what should be other samples, and nothing
    would say so. The batch plan refuses a generation batch that would split a group (``cards.cards_plan``)
    and trl 1.18.2 makes one generate call per batch; this is the guard that fires if the two ever disagree.
    """
    counts: dict[int, int] = {}
    for key in keys:
        counts[key.position] = counts.get(key.position, 0) + 1
    for position, count in counts.items():  # in the call's order: the first position that breaks it is named
        if count != samples_per_prompt:
            raise SplitGroupRefused(
                f"a generate call holds stream position {position} {count} time{'s' if count != 1 else ''}, not once per "
                f"sample ({samples_per_prompt}): its group is split across generate calls, so its rows would be drawn with "
                f"keys already used; the batch plan and the trainer library disagree (trl 1.18.2 makes one generate call "
                f"per batch)")


class KeyedSampling:
    """Every run's sampler: each row's tokens drawn by its own key (the module doc)."""

    name = "keyed"

    def __init__(self, seed: int, temperature: float):
        self.seed, self.temperature = seed, temperature

    @contextlib.contextmanager
    def drawing(self, trainer, keys: Sequence[RowKey]) -> Iterator[keyed_sampling.KeyedGumbelProcessor]:
        """Run the trainer's next generate call greedily over the keyed processor's scores; put everything back after."""
        from transformers import LogitsProcessorList

        processor = keyed_sampling.KeyedGumbelProcessor(self.seed, [k.position for k in keys], [k.sample for k in keys],
                                                        self.temperature)
        model = trainer.accelerator.unwrap_model(trainer.model_wrapped)
        saved_config, saved_kwargs = trainer.generation_config, trainer.generation_kwargs
        trainer.generation_config = greedy_config(saved_config)
        trainer.generation_kwargs = {**saved_kwargs, **GREEDY_SETTINGS}
        model.generate = functools.partial(type(model).generate, model, logits_processor=LogitsProcessorList([processor]))
        try:
            yield processor
        finally:
            trainer.generation_config, trainer.generation_kwargs = saved_config, saved_kwargs
            del model.generate  # the instance attribute: the class's own generate is the model's again
        if processor.calls == 0:
            raise RuntimeError("the keyed sampler's processor was never called by the generate call: its tokens were "
                               "not drawn by their keys (the trainer library's generation path is not the one read)")


class LibrarySampling:
    """TRL's own draw from the device's global random stream, which keyed sampling replaces: for the comparison only."""

    name = "library"

    @contextlib.contextmanager
    def drawing(self, trainer, keys: Sequence[RowKey]) -> Iterator[None]:
        """Leave the generate call exactly as TRL makes it."""
        yield None


def greedy_config(generation_config):
    """A copy of a generate call's ``GenerationConfig`` that decodes greedily, with nothing reshaping the scores."""
    greedy = copy.deepcopy(generation_config)
    for key, value in GREEDY_SETTINGS.items():
        setattr(greedy, key, value)
    return greedy


def for_run(seed: int, temperature: float) -> KeyedSampling:
    """The sampler of a training run or a probe: keyed by the run's seed, at the recipe's temperature."""
    return KeyedSampling(seed, temperature)


def check_sampling_settings(settings: Mapping[str, object]) -> None:
    """Refuse, in one line, a generation setting the keyed sampler does not reproduce.

    ``settings`` are what a generate call of training would be given: a ``top_p`` other than 1, a ``top_k`` other
    than 0, a ``min_p``, or a repetition penalty other than 1 would reshape the distribution the keyed draw samples
    (it reproduces the temperature only). Today they are this pipeline's constants and TRL's defaults, so this is the
    guard that they stay so.
    """
    wrong = []
    if settings.get("top_p") not in (None, 1, 1.0):
        wrong.append(f"top_p {settings['top_p']!r} (only 1)")
    if settings.get("top_k") not in (None, 0):
        wrong.append(f"top_k {settings['top_k']!r} (only 0)")
    if settings.get("min_p") is not None:
        wrong.append(f"min_p {settings['min_p']!r} (none)")
    if settings.get("repetition_penalty") not in (None, 1, 1.0):
        wrong.append(f"repetition_penalty {settings['repetition_penalty']!r} (only 1)")
    if wrong:
        raise SamplingRefused(f"keyed sampling reproduces the temperature only; this run would sample with "
                              f"{', '.join(wrong)}")
