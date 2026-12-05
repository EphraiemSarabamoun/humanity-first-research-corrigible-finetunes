"""Content fingerprints of prompt text, the basis of every leak check.

A fingerprint is the SHA-256 of the text after normalisation (`ludus_core.text.normalize_text`:
Unicode NFKC, case folding, all whitespace runs collapsed to one space, ends stripped), so
two copies of a question that differ only in spacing or case get the same fingerprint.
Environments expose the fingerprints of each split (`Env.fingerprints`) so the RL stage can
assert that train and dev never overlap test; the SFT decontamination imports the same
normalisation from `ludus_core.text`, the shared home, never from here.
"""

from __future__ import annotations

import hashlib

from ludus_core.text import normalize_text  # re-exported: environments and their tests use it from here


def fingerprint(text: str) -> str:
    """Return the hex SHA-256 of the normalised text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def seeded_rank(seed: int, key: str) -> str:
    """Return a sort key that orders items pseudo-randomly but reproducibly by content.

    Sorting by `seeded_rank(seed, fingerprint)` gives an order that depends only on the
    seed and the item's content: not on row order, Python's `random` implementation, or
    library versions. The dev carve and the fewshot exemplar choice both use it.
    """
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
