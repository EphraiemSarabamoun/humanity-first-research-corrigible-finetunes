"""Text normalisation, the one home shared by both pipelines.

Two checks compare text for "the same question" and must agree on what that means: the RL
side's leak checks fingerprint normalised prompts (``ludus_rl.envs.fingerprint``), and the SFT
data path finds benchmark questions inside training text after normalising both sides
(``ludus_sft.data``). The normalisation lives here, in shared code, because the SFT pipeline
may not import the environments and the environments may not import the SFT pipeline.
Pure: no I/O, no torch.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Return ``text`` in the form both pipelines compare: Unicode NFKC, every whitespace run
    collapsed to one space, the ends stripped, case folded.

    So two copies of a question that differ only in spacing, case or Unicode presentation
    (full-width digits, an em space) normalise to the same string.
    """
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip().casefold()
