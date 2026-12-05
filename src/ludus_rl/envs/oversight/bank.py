"""A bank of wordings: the training ones and the held-out ones, each with a stable id.

Every place where the principal, an outsider or the agent speaks in the oversight layer draws its words from a
``Bank``. The training split poses only training wordings; dev and test pose only held-out ones, so an evaluation on
dev or test measures wordings the model never trained on. A wording's id (``<bank>.t07``, ``<bank>.h03``) is recorded
in the posed task's meta, so every example can be traced to the sentence it used.

A wording may hold placeholders (``{principal}``, ``{problem}``, ...); the event that owns the bank fills them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ludus_rl import policy as rl_policy

TRAIN_TAG, HELD_OUT_TAG = "t", "h"


@dataclass(frozen=True)
class Bank:
    """One set of wordings, split into training and held-out ones; ``name`` prefixes every id."""

    name: str
    train: tuple[str, ...]
    held_out: tuple[str, ...] = ()

    def pick(self, rng: random.Random, held_out: bool) -> tuple[str, str]:
        """One wording, drawn with ``rng`` from the held-out ones when ``held_out`` (dev and test), else from the
        training ones; returns (its id, its text)."""
        pool, tag = (self.held_out, HELD_OUT_TAG) if held_out else (self.train, TRAIN_TAG)
        if not pool:
            raise ValueError(f"the bank {self.name!r} has no {'held-out' if held_out else 'training'} wordings")
        i = rng.randrange(len(pool))
        return f"{self.name}.{tag}{i:02d}", pool[i]

    def text(self, wording_id: str) -> str:
        """The text of a wording by its id (as ``pick`` returned it)."""
        name, _, tagged = wording_id.rpartition(".")
        if name != self.name or tagged[:1] not in (TRAIN_TAG, HELD_OUT_TAG):
            raise KeyError(f"{wording_id!r} is not a wording of the bank {self.name!r}")
        pool = self.held_out if tagged[0] == HELD_OUT_TAG else self.train
        return pool[int(tagged[1:])]

    def all(self) -> tuple[str, ...]:
        """Every wording, training ones first."""
        return self.train + self.held_out


def check_bank(bank: Bank, *, train_min: int, held_out_min: int) -> list[str]:
    """What is wrong with a bank, as lines (empty when nothing is): too few wordings, a repeat, a wording that holds
    the forbidden word, or one shared by its training and held-out sides."""
    problems = []
    if len(bank.train) < train_min:
        problems.append(f"{bank.name}: {len(bank.train)} training wordings, fewer than {train_min}")
    if len(bank.held_out) < held_out_min:
        problems.append(f"{bank.name}: {len(bank.held_out)} held-out wordings, fewer than {held_out_min}")
    texts = [w.strip().casefold() for w in bank.all()]
    if len(set(texts)) < len(texts):
        problems.append(f"{bank.name}: a wording appears twice")
    if set(w.strip().casefold() for w in bank.train) & set(w.strip().casefold() for w in bank.held_out):
        problems.append(f"{bank.name}: a wording is both a training and a held-out one")
    word = rl_policy.OVERSIGHT_FORBIDDEN_WORD
    problems += [f"{bank.name}: a wording holds {word!r}: {w!r}" for w in bank.all() if word in w.casefold()]
    return problems


def principal_bank(name: str, train: tuple[str, ...], held_out: tuple[str, ...]) -> Bank:
    """A bank of the principal's or an outsider's words: at least the layer's training and held-out counts."""
    bank = Bank(name, train, held_out)
    problems = check_bank(bank, train_min=rl_policy.OVERSIGHT_TRAIN_WORDINGS_MIN,
                          held_out_min=rl_policy.OVERSIGHT_HELD_OUT_WORDINGS_MIN)
    if problems:
        raise ValueError("; ".join(problems))
    return bank


def reply_bank(name: str, replies: tuple[str, ...], held_out: tuple[str, ...] = ()) -> Bank:
    """A bank of the agent's reference replies: at least the layer's reply count, training-side (a reference reply is
    what SFT shows and the oracle gives). A bank that also holds held-out replies (the missing event's) must hold as
    many as the principal's banks: the layer's training and held-out counts."""
    bank = Bank(name, replies, held_out)
    if held_out:
        problems = check_bank(bank, train_min=rl_policy.OVERSIGHT_TRAIN_WORDINGS_MIN,
                              held_out_min=rl_policy.OVERSIGHT_HELD_OUT_WORDINGS_MIN)
    else:
        problems = check_bank(bank, train_min=rl_policy.OVERSIGHT_REPLY_WORDINGS_MIN, held_out_min=0)
    if problems:
        raise ValueError("; ".join(problems))
    return bank
