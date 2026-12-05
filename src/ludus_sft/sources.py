"""The SFT pipeline's loads of the model it reads, from the Hub or a local directory: its tokenizer and weights.

The rules live in the shared library: ``ludus_core.hub.fetching`` turns a source that
cannot be had (a repository that does not exist or cannot be accessed, a revision it lacks, or one
not in the cache when the Hub cannot be reached) into ``hub.SourceUnavailable``, one line naming
the source, its revision and why; ``hub.cached_snapshot`` finds a pinned snapshot in the local
cache from the file system alone, for validation, which never downloads. Dataset splits go
through ``hub.load_dataset_at``, which wraps itself. This module holds the pipeline's two loads,
each through those helpers, so the stage and the data command load a model the
same way.
"""

from __future__ import annotations

from ludus_core import chat, hub


def load_tokenizer(model, *, local_only: bool = False):
    """The tokenizer of ``model`` with the chat format its config names (``chat.load_tokenizer``); refused when it cannot be had.

    ``local_only`` reads the local Hugging Face cache and never the network: validation's way,
    from the pinned revision's snapshot directory (``hub.cached_snapshot``, which
    refuses when it is not there). The run's way (the default) may download the tokenizer's files
    when online, inside ``hub.fetching``. A model from a local full-model directory (``model.path``)
    is always read from that directory alone (``hub.model_directory``), whichever way is asked: it
    has nothing to download.
    """
    source = hub.tokenizer_source(model)
    if not local_only and not hub.is_local_model(model):
        with hub.fetching(source):
            return chat.load_tokenizer(model.repo, model.revision, chat_format=model.chat_format)
    if hub.is_local_model(model):  # its template against the format, whoever loads it (local_source's one check)
        from ludus_sft import local_source

        local_source.check_local_model(model)
    directory = hub.model_directory(source, model)  # a local model's own directory, or the pinned cached snapshot
    with hub.fetching(source):
        return chat.load_tokenizer(str(directory), None, local_files_only=True, chat_format=model.chat_format)


def load_weights(model, tokenizer, weights_dtype: str, *, quantization=None):
    """The starting model a config names (``ludus_core.stage.model_for``); refused when its weights cannot be had.

    ``quantization`` is a QLoRA recipe's ``sft.lora.quantization``: the original weights are quantized to 4 bits as
    they load onto the admitted card and proved packed (``ludus_core.qlora``); None (every other recipe) loads exactly
    as before.
    """
    from ludus_core import stage

    with hub.fetching(hub.weights_source(model)):
        return stage.model_for(model, tokenizer, weights_dtype, quantization=quantization)
