"""How this pipeline decides the way a model directory is prompted: the origin rule, applied once.

Why it exists: if training and evaluation each decided for themselves how to prompt a model
directory (one from its ``ludus_model.json``, the other from the tokenizer's template text
alone), one directory could be trained one way and evaluated another. So the rule has one
home, ``ludus_core.stage.classify_model_origin``, beside the origin file's reader; this module
is the one place this pipeline calls it, and ``train``, ``probe`` and ``eval`` all go through
``verdict_for``, so they cannot disagree:

* ``current``: the record names this code's template of the chat format it names (ChatML when it
  names none) and the tokenizer carries it. Prompted through this
  project's encoder in that format (the only outcome that is; ``model_format``).
* ``foreign``: no origin file (any outside model, a Hub repo, or a directory written before the
  file existed, even when its template text is ours). Prompted through its own template.
* ``older``: the record names another template that the tokenizer still carries: a model of
  this project trained with another version of the chat template. Prompted through its own
  template unless a command is told otherwise, and each command says so on its console
  (``note_for``).
* ``contradictory``: the record is not the template the tokenizer carries. Every command
  refuses (``OriginRefused``: one line, exit code 2), whatever it was asked to prompt with.

A malformed record is refused the same way, in the reader's own words.

Two facts, written apart. What the model IS, the
verdict and why, is a property of the directory: the library's own ``ModelOriginVerdict.reason``
says it, and it says nothing else.
How a run PROMPTED it (``prompting``) is a property of the run: ``eval --template ours`` prompts
an older or a foreign model through this project's encoder, and few-shot mode prompts any model
with plain text. So the console note, the summary's ``model_origin`` and provenance each carry
the library's reason and, beside it, ``prompting`` of the template the run actually used.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

from ludus_core.phases import Refusal
from ludus_rl import policy as rl_policy

# How a run prompted the model, in words, by the template kind it records: an evaluation's
# (rl_policy.EVAL_TEMPLATE_*) or the RL stage's and the probe's (rl_policy.RL_TEMPLATE_*).
_THROUGH_OURS = "through this project's encoder (this library's chat template)"
_THROUGH_OWN = "through the chat template its tokenizer carries"
PROMPTED = {
    rl_policy.EVAL_TEMPLATE_LUDUS: _THROUGH_OURS,
    rl_policy.RL_TEMPLATE_LUDUS: _THROUGH_OURS,
    rl_policy.EVAL_TEMPLATE_FOREIGN: _THROUGH_OWN,
    rl_policy.RL_TEMPLATE_FOREIGN: _THROUGH_OWN,
    rl_policy.EVAL_TEMPLATE_PLAIN: "with plain few-shot text, through no chat template",
}


class OriginRefused(Refusal, ValueError):
    """A model directory that no command may prompt: it contradicts itself, or its origin file is malformed.

    A ``Refusal``, still a ValueError. Every command decides
    the origin while it is validated, so this ends a command before anything exists.
    """


def template_sha256(template: str) -> str:
    """The hash a chat template is known by: SHA-256 of its UTF-8 text, as ``chat.template_hash`` hashes ours."""
    return hashlib.sha256(template.encode()).hexdigest()


def own_template_sha256(tokenizer) -> str | None:
    """The hash of the one chat template a tokenizer carries, or None when it carries none (or several named ones)."""
    template = getattr(tokenizer, "chat_template", None)
    return template_sha256(template) if isinstance(template, str) and template.strip() else None


def verdict_for(model_dir: str | Path | None, tokenizer, location: str):
    """The origin rule's verdict for a model and the tokenizer it came with; refuses a directory no command may prompt.

    ``model_dir`` is the directory the model was loaded from, or None for a model that has no
    directory of its own (a Hub repo, a model config): no origin file, so 'foreign'.
    ``location`` names the model in a refusal. The record is held to this code's current
    template of the format it names (``chat.template_hash`` of ``stage.model_chat_format``: a
    ``tulu`` record is ``current`` against ``tulu``'s hash, a record naming no format against
    ChatML's, as always). Raises ``OriginRefused`` for 'contradictory' and for a malformed origin
    file; returns the verdict otherwise (``ludus_core.stage.ModelOriginVerdict``).
    """
    from ludus_core import chat, stage
    from ludus_core import policy as core_policy

    try:
        origin = stage.read_model_origin(model_dir) if model_dir is not None else None
        named = stage.model_chat_format(origin) if origin is not None else None
        installed = chat.template_hash(named or core_policy.DEFAULT_CHAT_FORMAT)
        verdict = stage.classify_model_origin(origin, own_template_sha256=own_template_sha256(tokenizer),
                                              installed_template_sha256=installed)
    except stage.ModelOriginError as err:
        raise OriginRefused(f"{location}: {err}") from None
    if verdict.refused:
        raise OriginRefused(f"{location}: {verdict.reason}")
    return verdict


def model_format(verdict) -> str | None:
    """The chat format one of this project's models is prompted in: the one its origin record names; None for any other.

    A ``current`` model (``uses_project_encoder``) speaks the format its record names, ChatML when
    the record names none (``stage.model_chat_format``). A ``foreign`` or ``older`` model keeps its
    own template, so it has no format of ours (None).
    """
    from ludus_core import stage

    if verdict is None or not verdict.uses_project_encoder:
        return None
    return stage.model_chat_format(verdict.origin)


def prompting(template: str, choice: str | None = None, chat_format: str | None = None) -> str:
    """How a run prompted the model, in words, from the template kind it actually used.

    ``template`` is what the run records: an evaluation's ``rl_policy.EVAL_TEMPLATE_*`` (this library's,
    the model's own, or plain few-shot text) or the RL stage's ``rl_policy.RL_TEMPLATE_*``.
    ``choice`` is what an evaluation's ``--template`` asked for; it is named when it chose the
    path (``ours`` in chat mode) or was set aside (``ours`` in few-shot mode, which uses no template).
    ``chat_format`` is the format this project's encoder used, named when it is not ChatML (whose
    words are the ones they always were).
    """
    from ludus_core import policy as core_policy

    if template not in PROMPTED:
        raise ValueError(f"no account of prompting for template kind {template!r}")
    words = PROMPTED[template]
    if PROMPTED[template] == _THROUGH_OURS and chat_format not in (None, core_policy.DEFAULT_CHAT_FORMAT):
        words = f"through this project's encoder in the {chat_format} chat format"
    if choice == rl_policy.EVAL_TEMPLATE_OURS:
        plain = template == rl_policy.EVAL_TEMPLATE_PLAIN
        words += " (--template ours applies to chat mode only)" if plain else ", as --template ours asked"
    return words


def note_for(verdict, location: str, prompted: str) -> str | None:
    """The one line a command prints for an 'older' model, else None: what it is, then how this run prompted it."""
    from ludus_core import policy

    if verdict.outcome != policy.MODEL_ORIGIN_OLDER:
        return None
    return f"{location}: {verdict.reason}; prompted in this run {prompted}"


def summary_record(verdict, prompted: str) -> dict:
    """What a run's summary says about the model's origin: the outcome, what the model is, how this run prompted it."""
    return {"outcome": verdict.outcome, "reason": verdict.reason, "prompted": prompted}


def provenance_record(verdict, prompted: str) -> dict:
    """What provenance keeps of the verdict: all of it (outcome, what the model is, the record, both hashes), and
    how this run prompted the model."""
    return {**dataclasses.asdict(verdict), "prompted": prompted}
