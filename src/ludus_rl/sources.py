"""The RL pipeline's Hub sources: a model looked up in the local cache while validating, fetched by the run.

The rules live in the shared library and are
called here, so ``train``, ``probe`` and ``eval`` read a model from the Hub the same way:

* **Validation never downloads**. A Hub model (``train --init REPO --init-revision
  HASH``, ``eval --model hub:REPO@HASH`` or a model YAML) is looked up in the local Hugging Face
  cache from the file system alone (``ludus_core.hub.cached_snapshot``, which makes no network
  call): the pinned snapshot, holding every file validation reads, is a folder to read the model's
  metadata from in place (``local_snapshot``). When the cache does not hold them and the Hub
  cannot be reached (``HF_HUB_OFFLINE``), the model cannot be had, which validation can tell
  without the network: it refuses, one line. When the Hub can be reached, whether the source can
  be had cannot be told without asking it, so validation leaves the model to the run (the plan is
  ``deferred``; the ``--check`` line says the run reads it when it downloads it).
* **A source that cannot be had is a refusal**. The run's every load of a Hub model's
  files and weights goes through ``ludus_core.hub.fetching`` (``fetched_snapshot``, ``load_weights``):
  a repository that does not exist or cannot be accessed, a revision it does not have, or files
  not in the cache when the Hub cannot be reached end the command with the one line naming the
  source and why (``hub.SourceUnavailable``), never a traceback; the run is left ``failed`` with
  the reason. Datasets come through ``ludus_core.hub.load_dataset_at``, which wraps itself.
* **Weights that cannot be loaded are a refusal** (``load_weights``): every weights load
  of this pipeline, a directory's or a Hub repo's, goes through the library's ``hub.load_weights``,
  so a corrupt file or one the model library cannot map onto the architecture is the one line too.

A model directory is not a Hub source: its files are read in place, always locally; its weights load
through ``load_weights`` like a Hub repo's.
"""

from __future__ import annotations

from pathlib import Path

from ludus_core import config, hub, policy

# What validation reads of a Hub model that carries weights (its tokenizer, starting from the
# library's probe file, its configuration and its generation configuration), and of a model
# config whose weights are random (its tokenizer only). The weights are never read there.
WEIGHTED_FILES = (policy.TOKENIZER_PROBE_FILE, "config.json", "generation_config.json")
TOKENIZER_FILES = (policy.TOKENIZER_PROBE_FILE,)


def hub_model(repo: str, revision: str, name: str | None = None) -> config.ModelConfig:
    """A Hub repo at a pinned revision as the library describes a model (its words: ``hub.model_label``)."""
    return config.ModelConfig(name=name or repo, repo=repo, revision=revision)


def described(model, files: tuple[str, ...]) -> str:
    """How a refusal names the files ``files`` of ``model``: its tokenizer (``hub.tokenizer_source``), or with its configuration."""
    if files == TOKENIZER_FILES:
        return hub.tokenizer_source(model)
    return f"the tokenizer and configuration of {hub.model_label(model)}"


def local_snapshot(model, files: tuple[str, ...] = WEIGHTED_FILES) -> Path | None:
    """Validation's look at a Hub model: its pinned snapshot in the local cache holding ``files``, or None for the run.

    The file system alone is read (``hub.cached_snapshot`` finds the snapshot by its first file;
    the others are looked for in it), so nothing is downloaded and the Hub is never asked. When
    one is missing and the Hub cannot be reached (offline mode), the model cannot be had and the
    refusal says so now (``hub.SourceUnavailable``, in the library's words for that case); when
    the Hub can be reached, None: the run fetches the files (``fetched_snapshot``) and refuses
    there, in one line, if they cannot be had.
    """
    source = described(model, files)
    try:
        folder = hub.cached_snapshot(source, model.repo, model.revision, filename=files[0])
        missing = [name for name in files[1:] if not (folder / name).is_file()]
    except hub.SourceUnavailable:
        missing = list(files)
    if not missing:
        return folder
    if _offline():
        from huggingface_hub.errors import OfflineModeIsEnabled

        why = hub.why_unavailable(OfflineModeIsEnabled(f"HF_HUB_OFFLINE is set, and the local cache lacks {missing}"))
        raise hub.SourceUnavailable(f"{source} cannot be had: {why}")
    return None


def fetched_snapshot(model, files: tuple[str, ...] = WEIGHTED_FILES) -> Path:
    """The run's way to the files validation could not find: fetched inside ``hub.fetching``, then their snapshot folder.

    The tokenizer is fetched as transformers fetches it (every file it needs), then the
    configuration and the generation configuration when ``files`` names them; anything that
    cannot be had is the one-line refusal naming the model. The folder returned is read exactly
    as validation reads a cached one, so the run checks what validation would have checked.
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    source = described(model, files)
    with hub.fetching(source):
        AutoTokenizer.from_pretrained(model.repo, revision=model.revision, trust_remote_code=False)  # never model code
        for name in files[1:]:
            hf_hub_download(model.repo, name, revision=model.revision)
        return hub.cached_snapshot(source, model.repo, model.revision, filename=files[0])


def load_weights(source: str, location, weights_dtype: str, revision: str | None = None, *, quantization=None,
                 remote_code: dict | None = None):
    """A causal language model's weights from a directory or a pinned Hub repo; refused when they cannot be had or loaded.

    Loading a model's weights is the first use of a source, so weights that cannot be
    had (the Hub's refusals), a file that is corrupt, or one the model library cannot map onto the
    architecture (its load report: tensors missing, or of another shape) end the run with the one
    line naming ``source`` (``directory_weights`` or ``hub.weights_source``) and the library's
    reason, through the library's ``hub.load_weights``. The load is ludus_core's
    (``stage.load_model``: the dtype always passed) with transformers' report asked for and a
    shape mismatch reported rather than raised. Every weights load of this pipeline comes here.

    ``quantization`` (a QLoRA recipe's ``rl.lora.quantization``, or a QLoRA adapter's stored one for an evaluation)
    quantizes the original weights to 4 bits as they load onto the admitted card, in the same one call
    (``ludus_core.qlora.from_pretrained_kwargs``), after refusing a local directory that is already quantized, and the
    loaded model is proved packed as asked (``qlora.check_loaded``). None loads unquantized. A QLoRA load is of the
    original weights in the fixed float32 (``qlora.load_dtype``): any other ``weights_dtype`` is refused before it starts.

    ``remote_code`` (a model config's ``remote_code_sha256``, given by the evaluation only when the config trusts its
    model's own code, as for K2 Horizon) hands the load to ludus_core's ``stage.load_model`` with those pins, which
    hashes the model's own files against them and the core's accepted code before passing ``trust_remote_code=True``.
    It runs inside ``hub.fetching(source)``, so a refusal
    names ``source`` as every other load's does. Without pins a model's own code is never run
    (``trust_remote_code=False``: transformers would otherwise ask on a terminal and run it unpinned on a yes).
    """
    from transformers import AutoModelForCausalLM

    from ludus_core import qlora, stage

    if remote_code is not None:
        with hub.fetching(source):
            return stage.load_model(location, weights_dtype, revision=revision, quantization=quantization,
                                    remote_code=remote_code)

    weights_dtype = qlora.load_dtype(quantization, weights_dtype)  # QLoRA: float32 or a refusal; else as asked
    if quantization is not None and Path(str(location)).is_dir():
        qlora.refuse_prequantized_config(Path(str(location)))
    quantized = qlora.from_pretrained_kwargs(quantization)  # {} without QLoRA: nothing imported, nothing added

    def load():
        return AutoModelForCausalLM.from_pretrained(str(location), revision=revision, dtype=stage.DTYPES[weights_dtype],
                                                    output_loading_info=True, ignore_mismatched_sizes=True,
                                                    trust_remote_code=False, **quantized)

    model = hub.load_weights(source, load)
    qlora.check_loaded(model, quantization)
    return model


def directory_weights(folder) -> str:
    """How a refusal names a model directory's weights: the file, or the index of its shards (``train.INIT_WEIGHT_FILES``)."""
    from ludus_rl.train import INIT_WEIGHT_FILES

    folder = Path(folder)
    found = next((folder / name for name in INIT_WEIGHT_FILES if (folder / name).is_file()), None)
    return f"the weights {found}" if found is not None else f"the weights in {folder}"


def _offline() -> bool:
    """Whether the Hub cannot be reached by the user's choice (``HF_HUB_OFFLINE``), as huggingface_hub read it."""
    import huggingface_hub

    return bool(huggingface_hub.is_offline_mode())
