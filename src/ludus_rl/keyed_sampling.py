"""Keyed sampling: a sampled token that depends on its key and its logits only.

Why: a run on one card and a run on N cards should take the same steps and differ
only by rounding. A token drawn from a device's global random stream depends on how many rows shared the batch, which
worker drew it and what was drawn before (measured: halving the generation batch changed every completion). Here a
sampled token is the largest of the temperature-scaled log-probabilities plus Gumbel noise (the Gumbel-max rule makes
that an exact sample of ``softmax(logits / T)``), and the noise of each (row, token, vocabulary id) is a pure function
of the run seed, the prompt's position in the stream, the sample's index in its group, the token's index and the
vocabulary id, computed by a published counter-based generator in exact integer arithmetic on the device.

The pieces, each with one job:

* ``threefry2x32``: Threefry-2x32 (Salmon, Moraes, Dror and Shaw, 2011; the Random123 library) on integer tensors,
  in 64-bit integers holding 32-bit words (add, rotate, exclusive-or and a mask: exact on any device, no overflow),
  and ``threefry2x32_reference``, the same function in plain Python, the reference the tensor form is tested
  against. Both follow Random123's definition of the function.
* ``check_ranges``: the key and the counter hold 32-bit words, so a seed or a last stream position must be
  below 2**32 and samples per prompt and new tokens below 65,536; validation refuses anything else in one line.
* ``uniform``: the top 52 of the 64 output bits, ``u = (k + 0.5) / 2**52`` in double precision: exact, and strictly
  inside (0, 1) at both ends, so the noise ``-log(-log(u))`` is always finite.
* ``gumbel_noise``: the noise of a batch of rows at one token index over the whole vocabulary.
* ``KeyedGumbelProcessor``: the logits processor a generate call is given (greedy decoding). It forms
  ``log_softmax(logits / T) + noise`` in double precision, takes its largest entry per row in double precision, and
  hands back scores that make greedy decoding pick exactly that entry (``choice_scores``: 0 there and minus infinity
  everywhere else, in the caller's dtype). Handing back the perturbed scores themselves in single precision would
  not do: two entries that differ in double precision can round to the same single-precision number, and greedy
  decoding then takes the first of the tie, which need not be the largest.

Nothing here imports the trainer library (TRL) or transformers: a logits processor is called as
``processor(input_ids, scores)``, so it needs neither. It needs torch, imported where it is used.
"""

from __future__ import annotations

from collections.abc import Sequence

from ludus_core.phases import Refusal
from ludus_rl import policy

MASK = 2**policy.WORD_BITS - 1


class KeyedRangeRefused(Refusal, ValueError):
    """A run whose seed, stream length, group size or completion length the keyed sampler cannot key."""


# ---------------------------------------------------------------------------------------
# Threefry-2x32
# ---------------------------------------------------------------------------------------


def _key_schedule(k0: int, k1: int):
    """The three words of Threefry-2x32's key schedule: the key and their parity word (``SKEIN_KS_PARITY32``)."""
    return (k0, k1, policy.THREEFRY_PARITY_32 ^ k0 ^ k1)


def threefry2x32_reference(counter: Sequence[int], key: Sequence[int], rounds: int = policy.THREEFRY_ROUNDS) -> tuple[int, int]:
    """Threefry-2x32 of one counter under one key, in plain Python: the reference the tensor form is tested against.

    The structure is Random123's ``threefry2x32_R`` (include/Random123/threefry.h): add the key; then each round adds
    word 1 to word 0, rotates word 1 left by the round's constant and exclusive-ors word 0 into it; after every fourth
    round the next pair of key-schedule words is added, with the injection's number added to word 1.
    """
    if not 0 <= rounds <= 32:
        raise ValueError(f"Threefry-2x32 takes 0 to 32 rounds, not {rounds}")
    ks = _key_schedule(key[0] & MASK, key[1] & MASK)
    x0, x1 = (counter[0] + ks[0]) & MASK, (counter[1] + ks[1]) & MASK
    for r in range(rounds):
        x0 = (x0 + x1) & MASK
        rot = policy.THREEFRY_ROTATIONS_2X32[r % 8]
        x1 = ((x1 << rot) | (x1 >> (policy.WORD_BITS - rot))) & MASK
        x1 ^= x0
        if r % 4 == 3:
            i = (r + 1) // 4
            x0 = (x0 + ks[i % 3]) & MASK
            x1 = (x1 + ks[(i + 1) % 3] + i) & MASK
    return x0, x1


def threefry2x32(c0, c1, k0, k1, rounds: int = policy.THREEFRY_ROUNDS):
    """Threefry-2x32 on integer tensors (any shapes that broadcast), word by word as ``threefry2x32_reference``.

    Every argument is an int64 tensor (or an int) of 32-bit words, values 0 to 2**32 - 1; the result is two int64
    tensors of the same broadcast shape, on the arguments' device. Only addition, shifts, exclusive-or and a mask are
    used, and no intermediate exceeds 2**61, so the result is exact, bit for bit, on any device.
    """
    import torch

    if not 0 <= rounds <= 32:
        raise ValueError(f"Threefry-2x32 takes 0 to 32 rounds, not {rounds}")
    c0, c1, k0, k1 = (torch.as_tensor(v, dtype=torch.int64) for v in (c0, c1, k0, k1))
    ks = (k0 & MASK, k1 & MASK, policy.THREEFRY_PARITY_32 ^ (k0 & MASK) ^ (k1 & MASK))
    x0, x1 = (c0 + ks[0]) & MASK, (c1 + ks[1]) & MASK
    x0, x1 = torch.broadcast_tensors(x0, x1)
    for r in range(rounds):
        x0 = (x0 + x1) & MASK
        rot = policy.THREEFRY_ROTATIONS_2X32[r % 8]
        x1 = ((x1 << rot) | (x1 >> (policy.WORD_BITS - rot))) & MASK
        x1 = x1 ^ x0
        if r % 4 == 3:
            i = (r + 1) // 4
            x0 = (x0 + ks[i % 3]) & MASK
            x1 = (x1 + ks[(i + 1) % 3] + i) & MASK
    return x0, x1


# ---------------------------------------------------------------------------------------
# The key, the counter and their ranges
# ---------------------------------------------------------------------------------------


def check_ranges(*, seed: int, last_position: int, samples_per_prompt: int, max_new_tokens: int) -> None:
    """Refuse, in one line (``KeyedRangeRefused``), a run the keyed sampler cannot key without two draws sharing a counter.

    Key word 0 is the seed and key word 1 the stream position, each one 32-bit word; counter word 0 packs the sample
    index and the token index as ``sample * 65,536 + token``. So the seed and the run's last stream position must be
    below 2**32, and samples per prompt and new tokens below 65,536. For validation: every value is known from the
    recipe before anything runs (the last position is planned steps times prompts per step, minus one).
    """
    wrong = []
    for what, value, limit in (("the seed", seed, policy.KEY_WORD_LIMIT),
                               ("the last stream position", last_position, policy.KEY_WORD_LIMIT),
                               ("samples per prompt", samples_per_prompt, policy.COUNTER_SAMPLE_STRIDE),
                               ("new tokens per completion", max_new_tokens, policy.COUNTER_SAMPLE_STRIDE)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < limit:
            wrong.append(f"{what} ({value!r}) is not a whole number from 0 to {limit - 1:,}")
    if wrong:
        raise KeyedRangeRefused(f"keyed sampling cannot key this run without two draws sharing a counter: "
                                f"{'; '.join(wrong)}")


def counter_word0(sample, token):
    """Counter word 0: the sample's index in its group times 65,536, plus the token's index."""
    return sample * policy.COUNTER_SAMPLE_STRIDE + token


# ---------------------------------------------------------------------------------------
# The uniform and the noise
# ---------------------------------------------------------------------------------------


def top_bits(x0, x1):
    """The top ``policy.UNIFORM_BITS`` (52) of the 64 output bits, word 0 the high half: ``(x0 << 20) | (x1 >> 12)``."""
    drop = 2 * policy.WORD_BITS - policy.UNIFORM_BITS
    return (x0 << (policy.WORD_BITS - drop)) | (x1 >> drop)


def uniform(k):
    """``(k + 0.5) / 2**52`` in double precision for 52-bit integers ``k`` (a tensor or an int): exact, strictly inside (0, 1).

    ``k + 0.5`` needs at most 53 significant bits, which a double holds exactly, and dividing by a power of two is
    exact, so the end values are ``2**-53`` and ``1 - 2**-53``, never 0 or 1 (the prototype's 53-bit form rounded its
    largest value to 1).
    """
    scale = float(2**policy.UNIFORM_BITS)
    if isinstance(k, int):
        return (k + 0.5) / scale
    return (k.double() + 0.5) / scale


def gumbel(u):
    """Standard Gumbel noise from uniforms strictly inside (0, 1): ``-log(-log(u))``, finite at both end values."""
    import torch

    return -torch.log(-torch.log(u))


def gumbel_noise(seed: int, positions, samples, token: int, vocab_size: int, device=None):
    """The noise of each row at one token index, over the whole vocabulary: a (rows, vocab_size) double tensor.

    Row ``r`` is the sample ``samples[r]`` of the prompt at stream position ``positions[r]``; ``token`` is the index of
    the token being drawn in the completion (0 for the first). Key (seed, position), counter
    (sample * 65,536 + token, vocabulary id): nothing else enters, so a row's noise does not depend on the other rows.
    """
    import torch

    positions = torch.as_tensor(positions, dtype=torch.int64, device=device)
    samples = torch.as_tensor(samples, dtype=torch.int64, device=device)
    vocab = torch.arange(vocab_size, dtype=torch.int64, device=device)
    x0, x1 = threefry2x32(counter_word0(samples, token)[:, None], vocab[None, :], seed, positions[:, None])
    return gumbel(uniform(top_bits(x0, x1)))


# ---------------------------------------------------------------------------------------
# The logits processor
# ---------------------------------------------------------------------------------------


def perturbed_scores(scores, noise, temperature: float):
    """``log_softmax(scores / T) + noise`` in double precision: the scores whose largest entry is the sampled token."""
    import torch

    return torch.log_softmax(scores.double() / temperature, dim=-1) + noise


def choice_scores(perturbed, dtype):
    """Scores in ``dtype`` that make greedy decoding pick exactly the largest entry of each row of ``perturbed``.

    The largest entry is found in ``perturbed``'s own (double) precision; the scores handed back are 0 there and minus
    infinity everywhere else, so the choice survives any later rounding: greedy decoding (an argmax over these scores)
    cannot tie and cannot pick another entry.
    """
    import torch

    chosen = perturbed.argmax(dim=-1)
    out = torch.full(perturbed.shape, float("-inf"), dtype=dtype, device=perturbed.device)
    out[torch.arange(perturbed.shape[0], device=perturbed.device), chosen] = 0.0
    return out


class KeyedGumbelProcessor:
    """A logits processor for one generate call in greedy mode: each row's token drawn by its own key.

    ``positions[r]`` and ``samples[r]`` are row ``r``'s stream position and sample index (the order of the generate
    call's rows); ``seed`` the run seed; ``temperature`` the recipe's. The token index is the number of tokens generated
    so far: the length of ``input_ids`` at this call minus its length at the first call (the padded prompt), the same
    for every row. It must be the last processor of the call (the keyed sampler reproduces only temperature: validation
    refuses top-p, top-k, min-p and a repetition penalty), and the call must not sample (greedy decoding).
    """

    def __init__(self, seed: int, positions: Sequence[int], samples: Sequence[int], temperature: float):
        if len(positions) != len(samples):
            raise ValueError(f"{len(positions)} positions but {len(samples)} sample indices")
        if not temperature > 0:
            raise ValueError(f"the keyed sampler needs a temperature above 0, not {temperature!r}")
        self.seed, self.positions, self.samples, self.temperature = seed, list(positions), list(samples), float(temperature)
        self.prompt_length: int | None = None
        self.calls = 0

    def __call__(self, input_ids, scores):
        if self.prompt_length is None:
            self.prompt_length = input_ids.shape[1]
        if scores.shape[0] != len(self.positions):
            raise ValueError(f"the generate call has {scores.shape[0]} rows but the processor was given {len(self.positions)} keys")
        token = input_ids.shape[1] - self.prompt_length
        noise = gumbel_noise(self.seed, self.positions, self.samples, token, scores.shape[1], device=scores.device)
        self.calls += 1
        return choice_scores(perturbed_scores(scores, noise, self.temperature), scores.dtype)
