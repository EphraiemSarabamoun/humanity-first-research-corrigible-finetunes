"""A step's examples packed into micro-batches by a token budget.

With one example a micro-batch, a step of 128 short examples costs as much as 128 forward and
backward passes whatever their length. A hardware profile may instead give a budget of padded tokens
a micro-batch (``sft_micro_batch_tokens``): a micro-batch is padded to its longest example (rounded
up to ``trainer.PaddingCollator``'s multiple), so its padded size is that width times its number
of examples, and it stays within the budget.

**The rule** (``pack_step``): the step's examples, longest first (ties in their order in the step),
go one by one into the current micro-batch while it stays within the budget, else start the next.
The first example of a micro-batch is its longest, so its width never grows as examples join it.
Every example fits alone: validation refuses a budget smaller than the recipe's longest allowed
example, padded (``config.check_token_budget``).

**Why the update is unchanged.** What a step is, which examples it holds and how each weighs are
the recipe's and the order's, not the packing's: the step's loss is the sum of its supervised
tokens' losses divided by their count over the whole step, and a sum does not depend on how it is
grouped. Only rounding does: a micro-batch of
several examples is a different matrix shape from one of a single example.

Pure: no torch, no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence


def padded_width(length: int, multiple: int) -> int:
    """The width a micro-batch whose longest example has ``length`` tokens is padded to: the next multiple of ``multiple``."""
    return -(-length // multiple) * multiple


def pack_step(lengths: Sequence[int], budget: int, multiple: int) -> list[list[int]]:
    """The micro-batches of one step: positions into ``lengths``, longest first, each micro-batch within ``budget``.

    ``lengths`` are the step's examples' token counts, in the step's order; the result lists, for each
    micro-batch in turn, the positions of its examples. A micro-batch's padded size is
    ``padded_width(its longest) * its count``. An example whose padded width alone exceeds the budget is a
    ``ValueError`` (validation refuses such a budget before any run: this is the guard behind it).
    An empty step packs into no micro-batch.
    """
    if budget < 1 or multiple < 1:
        raise ValueError(f"a token budget and a padding multiple are positive (got {budget} and {multiple})")
    batches: list[list[int]] = []
    width = 0
    for position in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        if batches and (len(batches[-1]) + 1) * width <= budget:
            batches[-1].append(position)
            continue
        width = padded_width(lengths[position], multiple)
        if width > budget:
            raise ValueError(f"an example of {lengths[position]} tokens, padded to {width}, does not fit a micro-batch "
                             f"of {budget} padded tokens")
        batches.append([position])
    return batches


def padded_size(lengths: Sequence[int], positions: Sequence[int], multiple: int) -> int:
    """The padded tokens of the micro-batch holding ``positions`` of ``lengths``: its width times its count."""
    return padded_width(max(lengths[p] for p in positions), multiple) * len(positions) if positions else 0
