"""Held-out SFT loss.

Validation loss is the SFT
pipeline's own.

The validation loss is the mean over every supervised token of the held-out set: the total
negative log-likelihood of all supervised tokens divided by their count. The library's
evaluation loop instead averages per-batch means weighted by examples, and weighting by
examples differs from weighting by supervised tokens: a reply's weight then does not follow
how many tokens it supervises, and the number moves with the batch size and composition.
This function's number does not, up to float32 rounding (padding changes the shapes of the
matrix products).

Labels follow this library's convention (``chat.encode_for_sft``): ``labels[t]`` is the token at
position ``t`` when it is supervised and ``IGNORE_INDEX`` otherwise, so the logits at
position ``t`` predict ``labels[t + 1]``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ludus_core import policy as core_policy


@dataclass(frozen=True)
class ValLoss:
    """A held-out loss and what it was computed over."""

    loss: float  # total NLL / supervised tokens
    nll: float  # total negative log-likelihood, in nats
    tokens: int  # supervised tokens scored
    examples: int


def batch_nll(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = core_policy.IGNORE_INDEX) -> tuple[float, int]:
    """Summed NLL and count of the supervised next-token targets in one batch.

    ``logits`` is (batch, length, vocab); ``labels`` is (batch, length), unshifted. Computed
    in float32 whatever the model's dtype, so bf16 logits do not round the sum.
    """
    shifted_logits = logits[:, :-1, :].float()
    targets = labels[:, 1:]
    nll = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    return float(nll), int((targets != ignore_index).sum())


def aggregate(parts: Sequence[tuple[float, int]]) -> float:
    """Combine per-batch (summed NLL, supervised count) pairs into one token-weighted loss."""
    total_tokens = sum(count for _, count in parts)
    if total_tokens == 0:
        raise ValueError("the held-out examples have no supervised tokens")
    return sum(nll for nll, _ in parts) / total_tokens


def validation_loss(
    model,
    examples: Sequence[dict],
    collate: Callable[[list[dict]], dict],
    batch_size: int,
    *,
    autocast_bf16: bool = False,
) -> ValLoss:
    """Token-weighted loss of ``model`` on held-out ``examples``, in batches of ``batch_size``.

    The model is put in eval mode for the pass and returned to the mode it was in. Only
    ``input_ids`` and ``attention_mask`` reach the model; the loss is computed here, never
    taken from the model's own (per-batch mean) loss.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    parts: list[tuple[float, int]] = []
    try:
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                batch = collate([examples[i] for i in range(start, min(start + batch_size, len(examples)))])
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_bf16):
                    logits = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    ).logits
                parts.append(batch_nll(logits, batch["labels"].to(device)))
    finally:
        model.train(was_training)
    loss = aggregate(parts)
    return ValLoss(loss=loss, nll=sum(n for n, _ in parts), tokens=sum(c for _, c in parts), examples=len(examples))
