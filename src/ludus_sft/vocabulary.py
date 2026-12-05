"""The one exact check of a model's vocabulary against its data.

The largest token id in the tokenised training data must be below the model's number of embedding
rows: an id past the last row has no embedding, and training on it crashes in the model's
embedding lookup (``IndexError: index out of range in self``, after
the data was built and a run directory opened). A tokenizer that merely knows ids the data never
uses is no problem and passes: only the ids the data holds are compared.

Both numbers come from what is already there. The data's largest id is recorded in the data
cache's manifest when the cache is built (``data.largest_token_id``), and computed once, from the
stored splits, for a cache that predates the record, which stays valid with its key unchanged.
The model's embedding rows come from its weights file's header (``model_check.embedding_rows``:
the input embedding the model library names, its first dimension), or, for a random model, from
its tokenizer, one row per token, as the library builds it.

It is checked where both are known: in validation when the data cache exists (``check_built``,
called by each command's planner), otherwise at the start of the run, once the data is built
and before a run directory is opened (``refuse_unless_fits``, from ``train.run_sft``
and ``data.report``). Where the weights are not in the local cache before the
run (the Hub can be reached, and the run downloads them), the rows are known only once the run
has loaded them, and the check is made then, before any step (``train._train`` calls
``refuse_unless_fits`` again after the load: when it was made before, it passes again). It refuses
in one line, naming both numbers.
"""

from __future__ import annotations

from pathlib import Path

from ludus_sft import model_check
from ludus_sft.refusals import VocabularyRefused


def refuse_unless_below(label: str, largest: int | None, rows: int | None, where: Path) -> None:
    """Refuse (``VocabularyRefused``) when the data's ``largest`` token id is not below the model's ``rows``.

    Either number unknown (``None``: data without tokens, or rows the cache cannot tell yet) makes
    no check, and passes.
    """
    if largest is None or rows is None or largest < rows:
        return
    raise VocabularyRefused(f"{label} cannot train on the tokenised data at {where}: its largest token id is "
                            f"{largest:,}, and the model has {rows:,} embedding rows (ids 0 to {rows - 1:,}), so ids "
                            f"from {rows:,} up have none")


def refuse_unless_fits(model, tokenizer, prepared) -> None:
    """The check at the start of the run: the data ``prepared`` (built or loaded) against ``model``'s embedding rows.

    The rows are read from the local cache (``model_check.embedding_rows``); when it cannot tell
    them yet (the weights are still to be downloaded) nothing is checked here, and the run checks
    again once it has loaded them.
    """
    from ludus_core import hub
    from ludus_sft import data as sft_data

    rows = model_check.embedding_rows(model, tokenizer)
    refuse_unless_below(hub.model_label(model), sft_data.largest_token_id(prepared), rows, prepared.path)


def check_built(sft, model, metadata, cache_root: Path) -> None:
    """Validation's check: when the data cache this command would use is already built, its largest id against the rows.

    The cache is the one the run would load: its directory is named by the recipe and the key of
    the tokenizer validation loaded (``metadata.tokenizer``, from the local cache). Reads only:
    the manifest, and, for a cache built before the largest id was recorded, its stored splits.
    No cache, no tokenizer (the run downloads it) or no rows told: nothing to compare yet.
    """
    from ludus_core import hub
    from ludus_sft import data as sft_data

    if metadata is None or metadata.tokenizer is None or metadata.embedding_rows is None:
        return
    target = sft_data.cache_dir(sft, model, sft_data.encoding_state(metadata.tokenizer, model), cache_root)
    if not sft_data.is_built(target):
        return
    refuse_unless_below(hub.model_label(model), sft_data.largest_token_id_in(target), metadata.embedding_rows, target)
