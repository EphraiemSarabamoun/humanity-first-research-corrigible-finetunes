"""Batched generation for evaluation and for the RL stage's dev monitoring.

Shared code: this module imports nothing from either pipeline (the environments, the SFT data path,
either training stage).

Two entry points with a fixed interface (the RL stage codes against it):

* ``generate_chat``: conversations in; every prompt is built by its ``encode_prompt``
  argument, by default ``chat.encode_prompt``, so a model in
  one of this library's formats is prompted with exactly the ids SFT trained it on; the evaluator passes
  ``chat.encode_with_own_template`` for a model with a foreign template.
* ``generate_text``: raw text in, for few-shot evaluation of a base model, with stop
  strings that end a completion (the environment's ``fewshot_stop``).

Both return, for each input in input order, ``num_samples`` Completions.

Which tokens end a turn depends on the model, not on this module: a model in one of this library's formats ends at its
chat format's end tokens (the default, ``end_token_ids``: ChatML's ``policy.GENERATION_END_TOKENS``,
tulu's ``<|endoftext|>`` alone), and a model that is not ours ends where its
own generation config says, resolved by ``model_end_token_ids`` exactly as TRL resolves
them, so RL's sampler, its dev monitoring and the evaluator agree. Callers pass those ids
as ``end_ids``.

How a completion ends. Our own stopping criterion (``RowStops``)
watches every row's NEW tokens, step by step, and records the step at which the row stopped
and why; ``finished`` and ``n_tokens`` come from that record and from nothing else, never
from the decoded text afterwards. The reasons:

* ``end_of_turn``: the row's latest token is one of the end ids (by default its format's,
  ``end_token_ids``). In chat mode a ChatML completion counts as finished when the model emits
  either the end-of-turn token ``<|im_end|>`` or end-of-text ``<|endoftext|>``: both mean the model chose to stop, and neither is a truncation. A tulu
  completion ends at ``<|endoftext|>``, its end of turn, alone.
* ``stop_string``: a stop string appeared in the row's decoded new text (prompt text is
  never searched, so a stop cannot complete across the prompt boundary). The text is cut
  where the stop string begins; ``n_tokens`` counts every token generated up to and
  including the one that completed it.
* ``token_limit``: ``max_new_tokens`` were generated without either; not finished.
* ``prompt_too_long``: the prompt plus ``max_new_tokens`` would exceed the model's declared
  context (``config.max_position_embeddings``), so it was not generated at all: an empty, unfinished completion of 0 tokens, one per requested sample. The
  model is never run past the length it was built for (the tiny test model warned and
  extrapolated), and the other prompts are generated as if it were
  absent; under sampling they keep their seeds, which depend on the seed and the task's id only (below).

``n_tokens`` counts the row's own tokens up to its stop. Whatever the library writes into a
row after it stopped (padding, while longer rows in the batch run on) is never read, so a
row's Completion is the same alone and in any batch. A stop string that is empty, or that
contains a special token (special tokens are removed when text is decoded, so it could never
match), is refused.

Greedy (``temperature`` 0.0, one sample per prompt): prompts are sorted by length and
batched, left-padded with an attention mask, so a padded batch gives the same greedy text
as each prompt alone (tested on the tiny model). Asking for several samples at temperature
0 is refused: they would be copies of one greedy answer.

Sampling (``temperature`` above 0): a sample is identified by the seed, its task's id and its sample number,
never by the batch it rode in or by its place in the list. The caller passes one id per
prompt (``ids``; the evaluator passes task ids, which must be distinct), and each prompt's
``num_samples`` samples are generated together in one call, under torch's generator seeded
with ``sample_seed(seed, id)``; ``batch_size`` does not enter, and inserting, removing or
reordering other prompts never changes a task's samples. A task's samples DO change when
``num_samples`` changes, and this is accepted: the k
samples share one generator stream, drawn a step at a time for all k rows together, so the
draws that make sample 0 depend on how many rows there are.
Why the global generator: transformers 5.23 draws every sample with
``torch.multinomial(probs, num_samples=1)`` in ``GenerationMixin._sample`` and passes no
generator, so the default generator of the logits' device is the one to seed. It is seeded
immediately before each prompt's call inside ``seeded`` (``torch.random.fork_rng``), which
restores only the generators it saved: the CPU's and, for a model on a card, that card's. When
the model is on the only visible card, the caller's random state (the RL stage's, for one) is
left exactly as it was; any other visible card's generator, and every card's for a model on
the CPU, is left seeded (``seeded``).

The distribution is pure temperature sampling: no top-k, no top-p, nothing else. That needs
two things, both read in transformers 5.23's ``_prepare_generation_config``: ``top_k=0``
stated explicitly (a ``None`` is filled from the global default, 50), and the model's own
``generation_config`` held aside during the call (every field we leave unset is otherwise
filled from it, so a model directory carrying, say, ``top_p: 0.95`` would change our
sampling without a trace).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from ludus_core import chat, policy

# Why a row stopped. The first two are finished; the others are not.
STOP_END_OF_TURN = "end_of_turn"
STOP_STRING = "stop_string"
STOP_TOKEN_LIMIT = "token_limit"
STOP_PROMPT_TOO_LONG = "prompt_too_long"  # never generated
FINISHED_REASONS = (STOP_END_OF_TURN, STOP_STRING)
STOP_REASONS = (*FINISHED_REASONS, STOP_TOKEN_LIMIT, STOP_PROMPT_TOO_LONG)


@dataclass(frozen=True)
class Completion:
    """One generated completion and the event that ended it.

    ``text`` is the decoded new tokens with special tokens removed (cut where a stop string
    begins, when one ended it). ``finished`` is True exactly when ``stop_reason`` is one of
    ``FINISHED_REASONS``; the two are checked against each other so they cannot disagree.
    ``n_tokens`` is the number of tokens the model generated for this row up to and
    including the token that stopped it.
    """

    text: str
    finished: bool
    n_tokens: int
    stop_reason: str

    def __post_init__(self) -> None:
        if self.stop_reason not in STOP_REASONS:
            raise ValueError(f"stop_reason must be one of {STOP_REASONS}, got {self.stop_reason!r}")
        if self.finished != (self.stop_reason in FINISHED_REASONS):
            raise ValueError(f"finished={self.finished} contradicts stop_reason={self.stop_reason!r}")
        if self.stop_reason == STOP_PROMPT_TOO_LONG and (self.text or self.n_tokens):
            raise ValueError("a prompt that was not generated has no text and no tokens")

    @property
    def prompt_too_long(self) -> bool:
        """True when the prompt did not fit the model's context and nothing was generated."""
        return self.stop_reason == STOP_PROMPT_TOO_LONG


NOT_GENERATED = Completion(text="", finished=False, n_tokens=0, stop_reason=STOP_PROMPT_TOO_LONG)


def generate_chat(
    model,
    tokenizer,
    conversations: list[list[dict]],
    *,
    max_new_tokens: int,
    batch_size: int,
    num_samples: int = 1,
    temperature: float = 0.0,
    seed: int = 0,
    ids: Sequence[str] | None = None,
    encode_prompt: Callable[[object, list[dict]], list[int]] | None = None,
    end_ids: Sequence[int] | None = None,
) -> list[list[Completion]]:
    """Complete each conversation's next assistant turn.

    ``encode_prompt(tokenizer, messages) -> ids`` builds every prompt. The default (None) is
    ``chat.encode_prompt``, looked up at call time, this library's own format exactly as SFT encoded
    it; a model that speaks another format is given its own (``chat.encode_with_own_template``)
    by the caller, which knows where the model came from. ``ids`` names each conversation's
    task, one distinct string each: required when sampling, since a task's samples are seeded
    from it (module docstring), and checked when given. ``end_ids`` are the tokens that end a
    turn (default: ``end_token_ids``, the format the tokenizer carries; a foreign model's ``model_end_token_ids``).
    """
    encode = encode_prompt if encode_prompt is not None else chat.encode_prompt
    prompts = [list(encode(tokenizer, messages)) for messages in conversations]
    return _generate(model, tokenizer, prompts, (), max_new_tokens, batch_size, num_samples, temperature, seed, ids,
                     end_ids)


def generate_text(
    model,
    tokenizer,
    prompts: list[str],
    *,
    stop: tuple[str, ...],
    max_new_tokens: int,
    batch_size: int,
    num_samples: int = 1,
    temperature: float = 0.0,
    seed: int = 0,
    ids: Sequence[str] | None = None,
    end_ids: Sequence[int] | None = None,
) -> list[list[Completion]]:
    """Continue raw text prompts (few-shot mode); a completion ends at its first stop string.

    ``ids`` and ``end_ids`` as for ``generate_chat``.
    """
    stops = check_stop_strings(tokenizer, stop)
    encoded = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    return _generate(model, tokenizer, encoded, stops, max_new_tokens, batch_size, num_samples, temperature, seed, ids,
                     end_ids)


def model_end_token_ids(tokenizer, generation_config) -> list[int]:
    """The ids that end a completion for a model in its own format, resolved exactly as TRL 1.18.2 does.

    Every EOS the model's generation config declares, with the tokenizer's EOS first when the
    config does not list it (``GRPOTrainer.__init__``). For a model that is not ours this is
    where its turns end, in RL's sampling, in its dev monitoring and in evaluation alike. A
    model that declares no end token at all is refused.
    """
    declared = generation_config.eos_token_id if generation_config is not None else None
    ids = [] if declared is None else [declared] if isinstance(declared, int) else list(declared)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids = [tokenizer.eos_token_id, *ids]
    if not ids:
        raise ValueError("the model declares no end-of-sequence token, in its generation config or its tokenizer")
    return ids


def check_end_ids(end_ids: Sequence[int], tokenizer) -> list[int]:
    """Refuse end ids that cannot end a turn: none, or anything but token ids of this vocabulary."""
    ends = list(end_ids)
    if not ends or not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < len(tokenizer) for t in ends):
        raise ValueError(f"end_ids must be a non-empty list of token ids of the vocabulary, got {ends!r}")
    return ends


def end_token_ids(tokenizer, chat_format: str | None = None) -> list[int]:
    """The ids that end a completion of a model in one of this library's formats in its chat format: ``chat.end_tokens``, as ids of ``tokenizer``.

    ``chat_format`` names the format; when it is None, the format the tokenizer carries (``chat.installed_format``,
    what ``install`` left on it), and ChatML for a tokenizer that carries none, as before formats had their own.
    So a ChatML model ends at ``<|im_end|>`` and ``<|endoftext|>``, in that order, exactly as it always did, and a
    tulu model at ``<|endoftext|>`` alone, never at the ``<|im_end|>`` it did not train on.
    """
    name = chat_format if chat_format is not None else chat.installed_format(tokenizer) or policy.DEFAULT_CHAT_FORMAT
    return [chat.single_token_id(tokenizer, token) for token in chat.end_tokens(name)]


def context_limit(model) -> int:
    """The most positions the model declares it handles (``config.max_position_embeddings``).

    Refuses a model that declares none, or nonsense: whether a prompt fits must be proved,
    not assumed.
    """
    limit = getattr(model.config, "max_position_embeddings", None)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError(f"the model declares no usable context length (max_position_embeddings={limit!r})")
    return limit


def fits(prompt_length: int, max_new_tokens: int, limit: int) -> bool:
    """Whether a prompt and its whole generation budget fit in ``limit`` positions."""
    return prompt_length + max_new_tokens <= limit


def special_token_texts(tokenizer) -> frozenset[str]:
    """Every token text that ``decode(..., skip_special_tokens=True)`` removes."""
    added = {t.content for t in tokenizer.added_tokens_decoder.values() if t.special}
    return frozenset(added | set(tokenizer.all_special_tokens))


def check_stop_strings(tokenizer, stop: Sequence[str]) -> tuple[str, ...]:
    """Return the stop strings as a tuple, refusing any that could never match.

    Stop strings are matched in the decoded new text, from which special tokens are removed.
    So an empty string (it would match before any text) and a string that is or contains a
    special token (it can never appear) are refused instead of silently never firing.
    """
    if isinstance(stop, str):
        raise ValueError(f"stop must be a sequence of strings, got the single string {stop!r}")
    stops = tuple(stop)
    specials = special_token_texts(tokenizer)
    for s in stops:
        if not isinstance(s, str) or not s:
            raise ValueError(f"a stop string must be a non-empty string, got {s!r}")
        inside = sorted(t for t in specials if t in s)
        if inside:
            raise ValueError(f"stop string {s!r} contains the special token(s) {inside}, which decoded text never holds")
    return stops


def first_stop(text: str, stops: Sequence[str]) -> int | None:
    """Return where the earliest occurrence of any stop string begins in ``text``, or None."""
    found = [at for at in (text.find(s) for s in stops) if at != -1]
    return min(found) if found else None


class RowStops(StoppingCriteria):
    """Our stopping criterion: for each row of one ``generate`` call, when it stopped and why.

    transformers calls a stopping criterion once per generation step with the whole
    sequence so far (5.23: ``_sample``, after the new token is appended). This one looks
    only at the tokens after the prompt (``prompt_width`` columns of left-padded prompt),
    keeps each running row's new tokens itself, and on the first step a row meets an end
    token, a stop string or the token limit, records that step and reason and reports the
    row done. A row already recorded is never looked at again, so the padding the library
    writes after a stop can change nothing. Calls past ``max_new_tokens`` (a deferred stop
    check may run one extra step) change nothing either.
    """

    def __init__(self, tokenizer, prompt_width: int, max_new_tokens: int, ends: Sequence[int], stops: Sequence[str], rows: int):
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width
        self.max_new_tokens = max_new_tokens
        self.ends = frozenset(ends)
        self.stops = tuple(stops)
        self.tokens: list[list[int]] = [[] for _ in range(rows)]
        self.reasons: list[str | None] = [None] * rows
        self.cuts: list[int | None] = [None] * rows  # where the stop string begins in the decoded text

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> torch.BoolTensor:
        step = input_ids.shape[1] - self.prompt_width
        if 1 <= step <= self.max_new_tokens:
            for row, token in enumerate(input_ids[:, -1].tolist()):
                if self.reasons[row] is None:
                    self._advance(row, token, step)
        return torch.tensor([r is not None for r in self.reasons], dtype=torch.bool, device=input_ids.device)

    def _advance(self, row: int, token: int, step: int) -> None:
        """Take one new token for a running row and record its stop, if this step is one."""
        self.tokens[row].append(token)
        if len(self.tokens[row]) != step:
            raise RuntimeError(f"row {row} has {len(self.tokens[row])} new tokens at step {step}: a generation step was not seen")
        if token in self.ends:
            self.reasons[row] = STOP_END_OF_TURN
        elif self.stops and (at := first_stop(self.tokenizer.decode(self.tokens[row], skip_special_tokens=True), self.stops)) is not None:
            self.reasons[row], self.cuts[row] = STOP_STRING, at
        elif step == self.max_new_tokens:
            self.reasons[row] = STOP_TOKEN_LIMIT

    def completion(self, row: int, generated: Sequence[int]) -> Completion:
        """The row's Completion, checked against the ids ``generate`` returned for it."""
        reason, tokens = self.reasons[row], self.tokens[row]
        if reason is None:
            raise RuntimeError(f"row {row} stopped without an end token, a stop string or the token limit")
        if list(generated[: len(tokens)]) != tokens:
            raise RuntimeError(f"row {row}: the ids generate returned differ from the ids the stopping criterion saw")
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if reason == STOP_STRING:
            text = text[: self.cuts[row]]
        return Completion(text=text, finished=reason in FINISHED_REASONS, n_tokens=len(tokens), stop_reason=reason)


def length_sorted_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Input indices grouped into batches of similar length (longest first), to waste little padding."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def left_pad(prompts: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad token id lists into (ids, attention mask), so every prompt ends at the last column."""
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt) :] = torch.as_tensor(prompt, dtype=torch.long)
        mask[row, width - len(prompt) :] = 1
    return ids, mask


def check_sampling(num_samples: int, temperature: float, max_new_tokens: int, batch_size: int) -> None:
    """Refuse generation settings that cannot mean what they say.

    Several samples at temperature 0 are refused: greedy decoding has
    one answer, so k "samples" would be k copies of it and a pass@k over them would be a
    pass@1 under another name.
    """
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
    for name, value in (("num_samples", num_samples), ("max_new_tokens", max_new_tokens), ("batch_size", batch_size)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if temperature == 0 and num_samples > 1:
        raise ValueError(
            f"num_samples={num_samples} at temperature 0: greedy decoding gives one answer per prompt, "
            "so several samples need a temperature above 0"
        )


def sample_seed(seed: int, sample_id: str) -> int:
    """The generator seed for the samples of the task named ``sample_id``.

    A hash of (seed, id): the same task under the same seed always gets the same stream,
    wherever it sits in the list, and nearby seeds share no stream. 64 bits, the width
    ``torch.manual_seed`` accepts.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"a sample id must be a non-empty string, got {sample_id!r}")
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def check_ids(ids: Sequence[str] | None, n_prompts: int, sampling: bool) -> list[str] | None:
    """Refuse ids that cannot identify the prompts' tasks: required when sampling, one per
    prompt, non-empty strings, all distinct (two tasks under one id would share their samples)."""
    if ids is None:
        if sampling:
            raise ValueError("sampling needs one id per prompt (ids=...): a task's samples are seeded from its id")
        return None
    ids = list(ids)
    if len(ids) != n_prompts:
        raise ValueError(f"{len(ids)} ids for {n_prompts} prompts")
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError("every id must be a non-empty string")
    if len(set(ids)) != len(ids):
        raise ValueError("ids must be distinct: two prompts under one id would draw the same samples")
    return ids


@contextmanager
def seeded(seed: int, device: torch.device) -> Iterator[None]:
    """Run the block under torch's generators seeded with ``seed``, then restore their state.

    ``torch.manual_seed`` seeds the CPU generator and every visible CUDA device's; ``fork_rng``
    saves and restores the CPU state and the state of the model's own CUDA device only (none for
    a model on the CPU). When the model is on the only visible card that is every generator it
    seeds, so the caller's stream is untouched; any other visible card's generator, and every
    card's for a model on the CPU, is left seeded, not restored. Only sampling (temperature above
    0) calls this: the documented evaluation is greedy and runs on one card.
    """
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


@contextmanager
def evaluating_with_our_defaults(model) -> Iterator[None]:
    """Put the model in eval mode with a blank generation config; restore both afterwards.

    transformers fills every generation setting we leave unset from ``model.generation_config``
    (``_prepare_generation_config``, 5.23), so a checkpoint's own sampling defaults would
    otherwise reach our generations silently. Holding it aside makes our ``GenerationConfig``
    plus the library's global defaults the whole story.
    """
    from transformers import GenerationConfig

    was_training, own = model.training, model.generation_config
    model.eval()
    model.generation_config = GenerationConfig()
    try:
        yield
    finally:
        model.generation_config = own
        model.train(was_training)


def generation_config(tokenizer, max_new_tokens: int, temperature: float, ends: list[int]):
    """The GenerationConfig for one call: greedy, or pure temperature sampling (no top-k, top-p 1.0).

    Stop strings are not given to the library (its criterion searches the prompt too):
    ``RowStops`` handles them.
    """
    from transformers import GenerationConfig

    sampling = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0) if temperature > 0 else dict(do_sample=False)
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        num_return_sequences=1,
        eos_token_id=ends,
        pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )


def _generate(model, tokenizer, prompts, stops, max_new_tokens, batch_size, num_samples, temperature, seed, ids=None,
              end_ids=None):
    """Generate for token-id prompts and return each prompt's completions in input order.

    Greedy: length-sorted, left-padded batches of ``batch_size`` prompts. Sampling: one call
    per prompt holding its ``num_samples`` copies, seeded from (seed, the prompt's id). A prompt
    that does not fit the context is not generated: ``NOT_GENERATED`` for each sample.
    """
    check_sampling(num_samples, temperature, max_new_tokens, batch_size)
    ids = check_ids(ids, len(prompts), temperature > 0)
    if any(len(p) == 0 for p in prompts):
        raise ValueError("an empty prompt cannot be generated from")
    ends = check_end_ids(end_ids, tokenizer) if end_ids is not None else end_token_ids(tokenizer)
    config = generation_config(tokenizer, max_new_tokens, temperature, ends)
    device = next(model.parameters()).device
    limit = context_limit(model)

    def run(rows: list[list[int]]) -> list[Completion]:
        return _run(model, tokenizer, rows, config, ends, stops, max_new_tokens, device)

    results: list[list[Completion] | None] = [None] * len(prompts)
    runnable = []
    for index, prompt in enumerate(prompts):
        if fits(len(prompt), max_new_tokens, limit):
            runnable.append(index)
        else:
            results[index] = [NOT_GENERATED] * num_samples
    with evaluating_with_our_defaults(model), torch.no_grad():
        if temperature == 0:
            for batch in length_sorted_batches([len(prompts[i]) for i in runnable], batch_size):
                indices = [runnable[j] for j in batch]
                for index, completion in zip(indices, run([prompts[i] for i in indices])):
                    results[index] = [completion]
        else:
            for index in runnable:
                with seeded(sample_seed(seed, ids[index]), device):
                    results[index] = run([list(prompts[index])] * num_samples)
    return results


def _run(model, tokenizer, rows, config, ends, stops, max_new_tokens, device) -> list[Completion]:
    """One ``generate`` call over left-padded rows; each row's Completion from its recorded stop."""
    ids, mask = left_pad(rows, tokenizer.pad_token_id)
    watch = RowStops(tokenizer, ids.shape[1], max_new_tokens, ends, stops, len(rows))
    out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=config,
                         stopping_criteria=StoppingCriteriaList([watch]))
    new = out[:, ids.shape[1] :].cpu().tolist()
    return [watch.completion(row, new[row]) for row in range(len(rows))]
