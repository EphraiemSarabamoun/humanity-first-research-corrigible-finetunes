"""The one home of the chat formats: each format's template, tokenizer setup and SFT mask.

Every stage and the evaluator format conversations through this module, so the template
a model is trained on is the template it is evaluated and served with.

A chat format is one named definition, a ``ChatFormat``:
its Jinja template, how a conversation becomes token ids and a loss mask, the token that ends
an assistant turn, the padding token, and the control tokens it must find in a vocabulary.
Four exist, named in ``policy.CHAT_FORMATS``:

* ``chatml``, Qwen's native format and the default, with no default
  system prompt (a default one would put another lab's identity into every example)::

      <|im_start|>{role}\\n{content}<|im_end|>\\n      (one line per message)
      <|im_start|>assistant\\n                         (the generation prompt)

* ``tulu``, AI2's format for Tulu and OLMo 2 models: the template
  that ships with ``allenai/OLMo-2-0425-1B-SFT``, verbatim::

      <|endoftext|>                                   (the beginning-of-text token, once)
      <|system|>\\n{content}\\n   or   <|user|>\\n{content}\\n
      <|assistant|>\\n{content}<|endoftext|>          (then \\n when another message follows)
      <|assistant|>\\n                                 (the generation prompt)

* ``qwen_nothink``, Qwen 3.5 and 3.8's own template with thinking switched off (``enable_thinking=False``), the
  format of the corrigible Qwen 3.8 27B::

      <|im_start|>system\n{content}<|im_end|>\n       (only first, and only when non-empty after trimming)
      <|im_start|>user\n{content}<|im_end|>\n
      <|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n
      <|im_start|>assistant\n<think>\n\n</think>\n\n     (the generation prompt)

  Every content is trimmed of surrounding whitespace, as Qwen's template trims it, and every assistant turn opens
  with the empty think block (the template's ``preserve_thinking`` is unset, so earlier replies keep theirs). The
  think block is part of the reply's header: supervised are the content and its ``<|im_end|>``, as in ChatML.
  ``<think>`` and ``</think>`` are inserted by id, like the other control tokens, which is also how the tokenizer
  encodes them in a rendered string (they are added tokens). Its text and ids equal the tokenizer's own
  ``apply_chat_template(..., enable_thinking=False)`` for text-only system, user and assistant messages;
  tools, images and reasoning content are not this format's.

* ``k2_nothink``, IFM's K2 Horizon chat template inside K2-Horizon-4B-Q4_K_M.gguf of IFM/K2-Horizon-3.7B-GGUF
  with thinking switched off (``enable_thinking=False``), the format of the corrigible K2 Horizon 3.7B::

      <|ifm|begin_of_text|>                           (once, first)
      <|ifm|im_start|>system\n{content}<|ifm|im_end|>  (only first; rendered even when empty)
      <|ifm|im_start|>user\n{content}<|ifm|im_end|>
      <|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n{content}<|ifm|im_end|>
      <|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n     (the generation prompt)

  No newline between turns and no trimming, as IFM's template writes them; only a reply's leading line feeds are
  dropped, as the template drops them. Every reply's header is the generation prompt, so what the model is trained on
  is what IFM's template asks for with ``enable_thinking=False``. Supervised are a reply's content and its
  ``<|ifm|im_end|>``. Every ``<|ifm|...|>`` token and both think tags enter by id. A message holding think-tag text is
  refused (IFM's template would split a reply there). Its text and ids equal IFM's template through the tokenizer's
  ``apply_chat_template(..., enable_thinking=False)`` for text-only messages.

Every public function that depends on the format takes the format's name as its optional
last argument, ``chat_format``, which defaults to ``chatml``, so a caller that names no format
gets ChatML's ids, labels, text and hashes. An
unknown name is a ``config.ConfigError`` naming the known ones (``named_format``).

ChatML encoding (``encode_for_sft``) supervises exactly the assistant's content tokens and
its closing ``<|im_end|>``; system and user turns, every role header and every newline after
``<|im_end|>`` carry the ignore label. Two encoding choices keep training
consistent with what the model sees at inference:

* The assistant's content is tokenised separately from its ``<|im_start|>assistant\\n``
  header, because at inference the prompt ends with that header and the model generates the
  content from there. (Tokenised together, a reply starting with a newline would merge into
  the header's newline token and train on a split the model never sees.)
* Message content is tokenised with special-token parsing switched off, so a literal
  ``<|im_end|>`` typed inside a message is plain text and can never forge a turn boundary.
  The control tokens themselves are inserted by id.

tulu encoding is AI2's tokenizer's, token for token. AI2's role markers are plain
text, so the byte-pair merges cross from a marker into its content, and each message is tokenised
whole, marker and content together; the supervised tokens are each reply after its header's own
tokens, and its closing ``<|endoftext|>``. What tulu cannot protect is stated on
``_tulu_turns``: a role marker typed in a message reads as a marker (AI2's format, kept); typed
special-token text is plain text, where AI2's tokenizer would make it the token; and a reply that
begins with a line feed keeps AI2's encoding, its leading line feeds in the header's token and not
supervised. Load an OLMo 2 tokenizer with its model's ``config.json`` beside it (a
repository or a snapshot holding it, or a directory this library saved): measured with
transformers 5.23, AI2's files alone load as the ``GPT2Tokenizer`` their ``tokenizer_config.json``
names, which rebuilds the pre-tokeniser as GPT-2's, and then no conversation's ids are AI2's.
``load_tokenizer`` refuses such a load: it checks every tokenizer it loads against the
folder's own ``tokenizer.json``.

Adding a model family whose format is new means adding one ``ChatFormat`` to ``FORMATS``
here and its name to ``policy.CHAT_FORMATS``, nowhere else.
"""

from __future__ import annotations

import functools
import hashlib
import json
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ludus_core import policy
from ludus_core.config import ConfigError
from ludus_core.phases import Refusal

IM_START = policy.IM_START
IM_END = policy.IM_END

# ChatML's template: its text is part of every ChatML model directory's identity (the origin
# record's chat_template_sha256), so it never changes.
CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)

# tulu's template: AI2's, character for character as it ships in the tokenizer_config.json of
# allenai/OLMo-2-0425-1B-SFT at 0d85a3d037876ce6ac7d4311d994400fc66ac27f (and of
# OLMo-2-0425-1B-Instruct). Its string literals hold real line breaks, as the JSON file decodes.
TULU_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}"
    "{{ '<|system|>\n' + message['content'] + '\n' }}"
    "{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' }}"
    "{% elif message['role'] == 'assistant' %}{% if not loop.last %}"
    "{{ '<|assistant|>\n'  + message['content'] + eos_token + '\n' }}"
    "{% else %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}{% endif %}{% endif %}"
    "{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}{% endfor %}"
)


# qwen_nothink's template: renders exactly what Qwen 3.5/3.8's own template renders with enable_thinking=False for
# text-only system, user and assistant messages (no tools, no images, no reasoning content), and nothing else.
# MODIFIED from the chat template of Qwen/Qwen3.8-27B (Copyright 2026 Alibaba Cloud, Apache License 2.0; NOTICE):
# narrowed to text-only system, user and assistant messages with thinking switched off; tools, images and
# reasoning content are removed.
QWEN_NOTHINK_REPLY_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_NOTHINK_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- set content = message['content'] | trim %}"
    "{%- if message['role'] == 'system' %}"
    "{%- if content %}{{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}{%- endif %}"
    "{%- elif message['role'] == 'assistant' %}"
    "{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' + content + '<|im_end|>\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>' + message['role'] + '\n' + content + '<|im_end|>\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}{%- endif %}"
)


# k2_nothink's template: renders exactly what IFM's K2 Horizon template in K2-Horizon-4B-Q4_K_M.gguf renders with
# enable_thinking=False for text-only system, user and assistant messages (no tools, no thinking content), and nothing
# else. Its reply header is its generation prompt.
# MODIFIED from the K2 Horizon chat template of IFM/K2-Horizon-3.7B-GGUF (Copyright 2026 Mohamed bin Zayed
# University of Artificial Intelligence (MBZUAI), Apache License 2.0; NOTICE): narrowed to text-only system, user and
# assistant messages with thinking switched off; tools and thinking content are removed.
K2_NOTHINK_REPLY_HEADER = (f"{policy.K2_IM_START}assistant\n{policy.K2_THINK_OPEN}\n{policy.K2_THINK_CLOSE}\n")
K2_NOTHINK_TEMPLATE = (
    "{{- '" + policy.K2_BEGIN_OF_TEXT + "' }}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'assistant' %}"
    "{{- '" + K2_NOTHINK_REPLY_HEADER.replace("\n", "\\n") + "' + message['content'].lstrip('\\n') + '"
    + policy.K2_IM_END + "' }}"
    "{%- else %}"
    "{{- '" + policy.K2_IM_START + "' + message['role'] + '\\n' + message['content'] + '" + policy.K2_IM_END + "' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '" + K2_NOTHINK_REPLY_HEADER.replace("\n", "\\n") + "' }}{%- endif %}"
)


class ChatFormatError(ValueError):
    """A conversation or tokenizer does not fit the chat format."""


class TokenizerFileMismatch(Refusal, ChatFormatError):
    """A loaded tokenizer does not encode as its own ``tokenizer.json``: a refusal.

    Raised by ``load_tokenizer`` when a probe string's ids through the loaded tokenizer differ
    from its ids through the folder's ``tokenizer.json`` read directly: the class transformers
    chose builds another tokenizer than the file describes, and every id it gives would be
    another model's. A ``Refusal`` (one line, exit code 2, through ``phases.run_command``) and
    still a ``ChatFormatError``.
    """


@dataclass(frozen=True)
class EncodedTurn:
    """One message as token ids plus labels (``IGNORE_INDEX`` where not supervised)."""

    role: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]

    @property
    def n_supervised(self) -> int:
        """How many of this turn's tokens carry a training label."""
        return sum(1 for label in self.labels if label != policy.IGNORE_INDEX)


@dataclass(frozen=True)
class ChatFormat:
    """One chat format, whole.

    ``template`` is the Jinja template ``install`` puts on a tokenizer, the one
    ``apply_chat_template`` (and so TRL) renders with. ``end_of_turn`` is the token that ends
    an assistant turn; ``install`` makes it the tokenizer's end of sequence, so generation
    stops there. ``end_tokens`` are every token that ends a completion of a model in the format,
    in order, its end of turn first (``end_tokens``, the one home of that rule): ChatML's are
    ``<|im_end|>`` and the base model's ``<|endoftext|>`` (``policy.GENERATION_END_TOKENS``);
    tulu's is ``<|endoftext|>`` alone, since a tulu model never trained on ``<|im_end|>``. ``pad`` is the padding token, ``bos`` the beginning-of-text token the
    template opens with (None when it opens with none), and ``control_tokens`` every token
    the format inserts by id: ``install`` refuses a tokenizer on which any of them is not one
    vocabulary token of its own, or on which two are the same token. ``roles`` are the
    message roles the format renders.

    The three functions are the format's own, called by this module's public functions after
    the conversation is validated: ``render_text(messages, add_generation_prompt)`` is the
    template's text, ``turns(tokenizer, messages)`` the conversation as encoded turns with the
    loss mask, whose concatenation is the conversation's ids, and ``reply_header(tokenizer)``
    the ids of the generation prompt.
    """

    name: str
    template: str
    end_of_turn: str
    pad: str
    bos: str | None
    control_tokens: tuple[str, ...]
    roles: tuple[str, ...]
    end_tokens: tuple[str, ...]
    render_text: Callable[[Sequence[Mapping], bool], str]
    turns: Callable[[Any, Sequence[Mapping]], list[EncodedTurn]]
    reply_header: Callable[[Any], list[int]]


def named_format(chat_format: str) -> ChatFormat:
    """The definition of the format called ``chat_format``; an unknown name is a ConfigError naming the known ones.

    The one lookup every public function goes through, so a name a configuration or a caller
    got wrong is refused in one line, the same way everywhere, before anything is loaded.
    """
    if not isinstance(chat_format, str) or chat_format not in FORMATS:
        raise ConfigError(f"chat format must be one of {list(policy.CHAT_FORMATS)}, got {chat_format!r}")
    return FORMATS[chat_format]


def template_hash(chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> str:
    """Hash of a format's chat template as it is now (computed per call, so a changed template shows)."""
    return hashlib.sha256(named_format(chat_format).template.encode()).hexdigest()


def tokenizer_fingerprint(tokenizer, chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> str:
    """Hash of a tokenizer's real encoding state, for cache identity.

    Covers the backend's full serialisation (vocabulary, merges, added tokens, normaliser
    and pre-tokeniser), the special-token assignments (EOS, pad) and the installed chat
    template. A declared revision says which files were meant; this says what the object in
    hand actually encodes with, so a tokenizer changed in memory (an added token, say) can
    never reuse a cache built with another.

    ``chat_format`` names the format the cache is encoded in. A format other than ChatML is
    part of the state hashed, because a format's encoder, not its template text, makes the
    ids: two formats could never share a cache even if their templates matched. ChatML's
    fingerprint is the one it always was.
    """
    named_format(chat_format)
    state = {
        "class": type(tokenizer).__name__,
        "backend": tokenizer.backend_tokenizer.to_str(),
        "special_tokens": dict(sorted(tokenizer.special_tokens_map.items())),
        "all_special_tokens": sorted(tokenizer.all_special_tokens),
        "chat_template": tokenizer.chat_template,
    }
    if chat_format != policy.DEFAULT_CHAT_FORMAT:
        state["chat_format"] = chat_format
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------
# Tokenizer setup
# ---------------------------------------------------------------------------------------


def install(tokenizer, chat_format: str = policy.DEFAULT_CHAT_FORMAT):
    """Make a tokenizer speak one of this library's chat formats, after proving its control tokens.

    Sets the format's template, its pad token and its end-of-turn token as the
    end-of-sequence token, because that is where an assistant turn ends and where generation
    must stop (TRL's GRPOTrainer also ends completions at the tokenizer's EOS),
    and the beginning-of-text token when the format's template opens with one. For ChatML:
    ``<|endoftext|>`` stays the pad token and ``<|im_end|>`` is the EOS. Refuses a tokenizer
    on which any control token is not a single token, or two are one. Mutates and returns the
    tokenizer.
    """
    fmt = named_format(chat_format)
    ids = [single_token_id(tokenizer, token) for token in fmt.control_tokens]
    if len(set(ids)) != len(ids):
        raise ChatFormatError(f"control tokens must be distinct, got {', '.join(str(i) for i in ids)}")
    id_of = dict(zip(fmt.control_tokens, ids))  # pad, end of turn and bos are control tokens of the format
    tokenizer.chat_template = fmt.template
    tokenizer.pad_token = fmt.pad
    tokenizer.eos_token = fmt.end_of_turn
    if tokenizer.pad_token_id != id_of[fmt.pad] or tokenizer.eos_token_id != id_of[fmt.end_of_turn]:
        raise ChatFormatError("tokenizer did not accept the pad and eos tokens")
    if fmt.bos is not None:
        tokenizer.bos_token = fmt.bos
        if tokenizer.bos_token_id != id_of[fmt.bos]:
            raise ChatFormatError("tokenizer did not accept the bos token")
    return tokenizer


def load_tokenizer(repo: str, revision: str, *, local_files_only: bool = False,
                   chat_format: str = policy.DEFAULT_CHAT_FORMAT):
    """Load a model's tokenizer (files only, never weights) and install a chat format.

    Reads the Hugging Face cache, downloading the tokenizer files if they are missing and
    ``local_files_only`` is false. Every stage, the data builder and the tests get their
    tokenizer here, so none of them can forget ``install``. The format's name is checked
    before anything is read.

    The tokenizer loaded is checked against its own file before it is used
    (``check_tokenizer_file``): the probes ``policy.TOKENIZER_PROBES`` must encode to the same
    ids through it as through the folder's ``tokenizer.json`` read directly, or the load is
    refused (``TokenizerFileMismatch``), naming the class it loaded as and the folder. The check
    runs for every chat format. A folder without a ``tokenizer.json`` (a tokenizer of
    vocabulary files only) is not checked: there is no file to hold it to. The model's
    ``config.json`` decides the class transformers 5.23 builds: a load from the Hub fetches it
    (``AutoTokenizer`` reads the model's configuration first), and a folder should hold it.
    """
    named_format(chat_format)
    return install(load_source_tokenizer(repo, revision, local_files_only=local_files_only), chat_format)


def load_source_tokenizer(repo: str, revision: str | None, *, local_files_only: bool = False):
    """A model's tokenizer exactly as its files ship it, checked against its own file, with no format installed.

    ``load_tokenizer``'s first half: the same load and the same check
    (``check_tokenizer_file``), and nothing installed, so the tokenizer still carries the chat template
    its model was trained with. A pipeline that must compare a model's own template with one of ours
    before installing ours (the SFT pipeline's ``--init``, ``ludus_sft.local_source``) reads it here,
    then installs a format on the same object with ``install``.
    """
    from transformers import AutoTokenizer  # deferred: keeps `import ludus_core.chat` light

    # A tokenizer never runs a model's own code. Unset, transformers 5.23 asks on the terminal whether to run a
    # remote-code model's files (K2 Horizon) and, unanswered, goes on without them; a model without an auto_map loads
    # the same either way.
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=local_files_only,
                                              trust_remote_code=False)
    check_tokenizer_file(tokenizer, tokenizer_file(repo, revision))
    return tokenizer


def tokenizer_file(repo: str, revision: str | None) -> Path | None:
    """The ``tokenizer.json`` a load of ``repo`` at ``revision`` reads, or None when there is none.

    A local folder's own file; for a repository on the Hub, the file in the local cache's
    snapshot of that revision (looked up locally only, ``huggingface_hub.try_to_load_from_cache``;
    the load before it has fetched it when it could be fetched).
    """
    folder = Path(repo)
    if folder.is_dir():
        path = folder / policy.TOKENIZER_FILE
        return path if path.is_file() else None
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo, policy.TOKENIZER_FILE, revision=revision)
    return Path(found) if isinstance(found, str) else None  # None, or the cache's marker of a file the repo lacks


def check_tokenizer_file(tokenizer, path: Path | None) -> None:
    """Refuse a tokenizer that does not encode the probes as its own ``tokenizer.json`` does.

    Each of ``policy.TOKENIZER_PROBES`` is encoded through the loaded tokenizer and through the
    file read with the ``tokenizers`` library, without special tokens; the first probe whose ids
    differ is a ``TokenizerFileMismatch`` naming the class the tokenizer loaded as, the folder,
    the probe and where the ids part. ``path`` None (no ``tokenizer.json``) is not checked.
    """
    if path is None:
        return
    direct = _probe_ids_from_file(*_file_identity(path))
    for probe, expected in zip(policy.TOKENIZER_PROBES, direct, strict=True):
        loaded = list(tokenizer(probe, add_special_tokens=False)["input_ids"])
        if loaded != list(expected):
            at = next((i for i, (a, b) in enumerate(zip(loaded, expected)) if a != b), min(len(loaded), len(expected)))
            from transformers import __version__ as transformers_version

            raise TokenizerFileMismatch(
                f"{path.parent}: the tokenizer loaded as {type(tokenizer).__name__} does not encode as the folder's "
                f"{policy.TOKENIZER_FILE} does: {probe!r} parts at token {at}, {loaded[at:at + 4]} through "
                f"{type(tokenizer).__name__} and {list(expected[at:at + 4])} from the file (transformers "
                f"{transformers_version} chooses the class from the model's config.json, which this folder should hold)")


def _file_identity(path: Path) -> tuple[str, int, int]:
    """A tokenizer file as the probe cache keys it: its real path, size and modification time."""
    real = path.resolve()
    stat = real.stat()
    return str(real), stat.st_size, stat.st_mtime_ns


@functools.lru_cache(maxsize=policy.TOKENIZER_PROBE_CACHE)
def _probe_ids_from_file(real_path: str, size: int, mtime_ns: int) -> tuple[tuple[int, ...], ...]:
    """The probes' ids through a ``tokenizer.json`` read directly (parsed once per file and version of it)."""
    from tokenizers import Tokenizer

    own = Tokenizer.from_file(real_path)
    return tuple(tuple(own.encode(probe, add_special_tokens=False).ids) for probe in policy.TOKENIZER_PROBES)


def single_token_id(tokenizer, token: str) -> int:
    """Return the id of a control token, refusing one that does not encode to exactly one id."""
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1:
        raise ChatFormatError(f"{token!r} encodes to {len(ids)} tokens {ids}, expected 1")
    if tokenizer.convert_tokens_to_ids(token) != ids[0]:
        raise ChatFormatError(f"{token!r} is not a vocabulary token of its own")
    return ids[0]


def installed_format(tokenizer) -> str | None:
    """The name of the format of this library a tokenizer carries (its template and its EOS), or None.

    A tokenizer carries a format when its chat template is that format's text exactly and its
    end-of-sequence token is that format's end of turn, which is what ``install`` leaves
    behind. Any other tokenizer (a base model's, or a lab's chat model with a template of its
    own) carries none of them.
    """
    for name, fmt in FORMATS.items():
        if tokenizer.chat_template == fmt.template and tokenizer.eos_token == fmt.end_of_turn:
            return name
    return None


# ---------------------------------------------------------------------------------------
# Rendering (text)
# ---------------------------------------------------------------------------------------


def validate_messages(messages, chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> None:
    """Refuse, with ChatFormatError and nothing else, a conversation the template cannot render.

    Dataset rows are hostile input: a list of structs can hold a null element, a struct
    with null fields, or something that is not a list at all. Every such shape is refused
    here as a ChatFormatError, so a filter can count it as malformed instead of crashing.
    The roles a conversation may use are its format's (``ChatFormat.roles``). An unknown
    format name is the caller's configuration error (ConfigError), refused first.
    """
    roles = named_format(chat_format).roles
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise ChatFormatError(f"messages must be a list of role/content mappings, got {type(messages).__name__}")
    if not messages:
        raise ChatFormatError("a conversation needs at least one message")
    for i, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ChatFormatError(f"message {i} is {type(message).__name__}, not a role/content mapping")
        role, content = message.get("role"), message.get("content")
        if not isinstance(role, str) or role not in roles:
            raise ChatFormatError(f"message {i}: role {role!r} not in {roles}")
        if not isinstance(content, str):
            raise ChatFormatError(f"message {i}: content must be a string, got {type(content).__name__}")


def render(messages: Sequence[dict], add_generation_prompt: bool, chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> str:
    """Render a conversation as its format's text; equal to ``apply_chat_template`` with the format's template."""
    fmt = named_format(chat_format)
    validate_messages(messages, chat_format)
    return fmt.render_text(messages, add_generation_prompt)


# ---------------------------------------------------------------------------------------
# SFT encoding (ids and labels)
# ---------------------------------------------------------------------------------------


def encode_turns(tokenizer, messages: Sequence[dict], chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> list[EncodedTurn]:
    """Tokenise every message of a conversation into ids and labels, one turn at a time.

    Turns are independent units: concatenating them gives the ids of the whole conversation,
    and truncation can cut between any two of them (``fit_turns``). How a message becomes a
    turn, and which of its tokens are supervised, is the format's (``ChatFormat.turns``).
    """
    fmt = named_format(chat_format)
    validate_messages(messages, chat_format)
    return fmt.turns(tokenizer, messages)


def fit_turns(turns: Sequence[EncodedTurn], max_len: int) -> list[EncodedTurn] | None:
    """Cut a conversation to ``max_len`` tokens at a turn boundary.

    Keeps the longest prefix of whole turns that fits and ends with an assistant turn
    (trailing turns after the last kept reply carry no label, so they are dropped too).
    Returns None when the first assistant turn does not fit, or when nothing would be
    supervised: such an example is dropped and counted by the caller, never emitted.
    """
    total, keep = 0, 0
    for i, turn in enumerate(turns):
        total += len(turn.input_ids)
        if total > max_len:
            break
        if turn.role == policy.SUPERVISED_ROLE and turn.n_supervised > 0:
            keep = i + 1
    return list(turns[:keep]) if keep else None


def join_turns(turns: Sequence[EncodedTurn]) -> dict:
    """Concatenate encoded turns into one training example."""
    input_ids = [t for turn in turns for t in turn.input_ids]
    labels = [t for turn in turns for t in turn.labels]
    return {"input_ids": input_ids, "labels": labels}


def encode_for_sft(tokenizer, messages: Sequence[dict], max_len: int,
                   chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> dict | None:
    """Encode a conversation for SFT: ``{"input_ids", "labels"}``, or None if it must be dropped.

    Returns None (dropped, for the caller to count) when the first assistant turn does not
    fit in ``max_len`` or the conversation has no assistant turn.
    """
    kept = fit_turns(encode_turns(tokenizer, messages, chat_format), max_len)
    return join_turns(kept) if kept is not None else None


# ---------------------------------------------------------------------------------------
# Prompts (inference and RL)
# ---------------------------------------------------------------------------------------


class PromptMismatch(ChatFormatError):
    """Another tokenisation path would prompt the model with ids SFT never trained on."""


def generation_header(tokenizer, chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> list[int]:
    """The ids of the format's generation prompt (ChatML: ``<|im_start|>assistant\n``), encoded as SFT encodes every reply header."""
    return named_format(chat_format).reply_header(tokenizer)


def encode_prompt(tokenizer, messages: Sequence[dict], chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> list[int]:
    """The ids a model is prompted with: every turn as SFT encodes it, then the reply header.

    This is the only way this library builds a prompt. Tokenising a
    rendered string instead differs from SFT in two cases: literal control-token text in a
    message (which the string path turns into real control tokens) and, in ChatML, an
    earlier assistant reply that starts with a newline (which the string path merges into its
    header's newline). With encode_prompt, the context at inference is token for token the
    context the model was trained on.
    """
    turns = encode_turns(tokenizer, messages, chat_format)
    return [t for turn in turns for t in turn.input_ids] + generation_header(tokenizer, chat_format)


def assert_prompt_equivalent(tokenizer, messages: Sequence[dict], chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> list[int]:
    """Refuse a conversation whose template-tokenised prompt differs from ``encode_prompt``.

    TRL's GRPOTrainer builds prompt ids itself, with ``tokenizer.apply_chat_template(...,
    add_generation_prompt=True, tokenize=True)`` (trl 1.18.2, ``_tokenize_prompts``). The RL
    stage calls this for every task, so RL can never prompt the policy with ids that SFT
    would have encoded differently. Returns the (equal) ids.
    """
    ours = encode_prompt(tokenizer, messages, chat_format)
    tokenized = tokenizer.apply_chat_template(
        conversation=[list(messages)], add_generation_prompt=True, tokenize=True, return_dict=True
    )
    theirs = list(tokenized["input_ids"][0])
    if theirs != ours:
        at = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        raise PromptMismatch(
            f"template tokenisation differs from encode_prompt at position {at}: "
            f"encode_prompt {ours[at:at + 4]} vs template {theirs[at:at + 4]} "
            f"(lengths {len(ours)} and {len(theirs)})"
        )
    return ours


def _encode_plain(tokenizer, texts: list[str]) -> list[list[int]]:
    """Tokenise text with special-token parsing off, so control tokens only enter by id."""
    return tokenizer(texts, add_special_tokens=False, split_special_tokens=True)["input_ids"]


# ---------------------------------------------------------------------------------------
# chatml: Qwen's native format
# ---------------------------------------------------------------------------------------


def _chatml_render(messages: Sequence[Mapping], add_generation_prompt: bool) -> str:
    """ChatML's text; equal to ``apply_chat_template`` with ``CHAT_TEMPLATE``."""
    text = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages)
    if add_generation_prompt:
        text += f"{IM_START}assistant\n"
    return text


def _chatml_turns(tokenizer, messages: Sequence[Mapping]) -> list[EncodedTurn]:
    """ChatML turns: every turn starts with the ``<|im_start|>`` id, so each is its own unit.

    An assistant turn's header and content are tokenised apart (the module's first encoding
    choice); its content and ``<|im_end|>`` are supervised, and nothing else.
    """
    im_start = tokenizer.convert_tokens_to_ids(IM_START)
    im_end = tokenizer.convert_tokens_to_ids(IM_END)
    texts = []
    for m in messages:
        if m["role"] == policy.SUPERVISED_ROLE:
            texts += [_header_text(m["role"]), m["content"]]
        else:
            texts += [_header_text(m["role"]) + m["content"]]
    encoded = _encode_plain(tokenizer, [*texts, "\n"])  # one tokenizer call per conversation
    newline = encoded.pop()
    pieces = iter(encoded)
    turns = []
    for m in messages:
        ignored = policy.IGNORE_INDEX
        if m["role"] == policy.SUPERVISED_ROLE:
            header, content = next(pieces), next(pieces)
            ids = [im_start, *header, *content, im_end, *newline]
            labels = [ignored] * (1 + len(header)) + [*content, im_end] + [ignored] * len(newline)
        else:
            body = next(pieces)
            ids = [im_start, *body, im_end, *newline]
            labels = [ignored] * len(ids)
        turns.append(EncodedTurn(m["role"], tuple(ids), tuple(labels)))
    return turns


def _chatml_reply_header(tokenizer) -> list[int]:
    """The ids of ``<|im_start|>assistant\n``, encoded exactly as SFT encodes every reply header."""
    im_start = tokenizer.convert_tokens_to_ids(IM_START)
    return [im_start, *_encode_plain(tokenizer, [_header_text(policy.SUPERVISED_ROLE)])[0]]


def _header_text(role: str) -> str:
    """The text between ``<|im_start|>`` and a turn's content."""
    return f"{role}\n"


# ---------------------------------------------------------------------------------------
# tulu: AI2's format for Tulu and OLMo 2 models
# ---------------------------------------------------------------------------------------


def _tulu_render(messages: Sequence[Mapping], add_generation_prompt: bool) -> str:
    """tulu's text; equal to ``apply_chat_template`` with ``TULU_TEMPLATE`` on a tokenizer it is installed on.

    The beginning-of-text token, then each message under its plain-text role marker; an
    assistant message ends with the end-of-text token and, when another message follows, a
    newline. The generation prompt follows the last message directly, as AI2's template has
    it (after a final assistant message, with no newline between).
    """
    marker = policy.TULU_ROLE_MARKER
    eot = policy.TULU_END_OF_TEXT
    text = eot
    for i, m in enumerate(messages):
        text += f"{marker.format(role=m['role'])}\n{m['content']}"
        if m["role"] == policy.SUPERVISED_ROLE:
            text += eot + ("\n" if i < len(messages) - 1 else "")
        else:
            text += "\n"
    if add_generation_prompt:
        text += f"{marker.format(role=policy.SUPERVISED_ROLE)}\n"
    return text


def _tulu_turns(tokenizer, messages: Sequence[Mapping]) -> list[EncodedTurn]:
    """tulu turns, token for token what AI2's tokenizer gives the conversation.

    AI2's tokenizer renders the template to one string and tokenises it whole, so its only
    hard boundaries are the special tokens: the beginning of text and each reply's closing
    ``<|endoftext|>``. The role markers are plain text, and the byte-pair merges cross the
    boundary between a marker and its content (``?`` and the newline after it are one token).
    So each message is tokenised whole, marker and content together, never piece by piece:
    every message starts after a newline, where the pre-tokeniser always cuts, so the turns
    concatenated are the ids of the whole conversation. The newline that follows a closed
    reply opens the next message's turn, so a cut after any reply (``fit_turns``) is exactly
    AI2's encoding of the conversation cut there. The beginning-of-text token opens the first
    turn.

    The loss mask: each reply's content and its closing ``<|endoftext|>`` are supervised;
    the beginning of text, every role marker, system and user content and the newline after
    a closed reply are not. A reply's supervised tokens are what follows its header's own
    tokens (``<|assistant|>\\n`` tokenised alone, the generation prompt), the prefix-length
    rule.

    What this format cannot protect: its role markers are plain text by design,
    so a message containing ``<|user|>`` reads as a user turn's marker; that is AI2's format
    and its data, and it is kept. A typed ``<|endoftext|>`` (or any other special token's text)
    inside a message is encoded as plain text and never as the token, where AI2's own
    tokenizer would parse it as the token: for such a conversation the ids differ from AI2's
    exactly there.

    A reply that begins with a line feed keeps AI2's encoding: AI2's tokenizer merges the end of the role marker and the reply's leading line feeds
    into one token (``>ĊĊ``), so "our ids equal AI2's" and "the supervised positions decode to
    exactly the reply" cannot both hold for such a reply.
    AI2's own rule stands: that token belongs to the header and is not supervised. Such
    conversations are trained on, not dropped. The point of the format is to train as AI2
    trained.
    """
    eot = tokenizer.convert_tokens_to_ids(policy.TULU_END_OF_TEXT)  # also the beginning of text
    ignored = policy.IGNORE_INDEX
    texts = []
    for i, m in enumerate(messages):
        opens = "\n" if i and messages[i - 1]["role"] == policy.SUPERVISED_ROLE else ""
        marker = f"{opens}{policy.TULU_ROLE_MARKER.format(role=m['role'])}\n"
        if m["role"] == policy.SUPERVISED_ROLE:
            texts += [marker, marker + m["content"]]
        else:
            texts += [marker + m["content"] + "\n"]
    pieces = iter(_encode_plain(tokenizer, texts))  # one tokenizer call per conversation
    turns = []
    for i, m in enumerate(messages):
        bos = [eot] if i == 0 else []
        if m["role"] == policy.SUPERVISED_ROLE:
            header, whole = next(pieces), next(pieces)
            cut = min(len(header), len(whole))
            ids = [*bos, *whole, eot]
            labels = [ignored] * (len(bos) + cut) + [*whole[cut:], eot]
        else:
            body = next(pieces)
            ids = [*bos, *body]
            labels = [ignored] * len(ids)
        turns.append(EncodedTurn(m["role"], tuple(ids), tuple(labels)))
    return turns


def _tulu_reply_header(tokenizer) -> list[int]:
    """The ids of ``<|assistant|>\\n``, AI2's generation prompt, tokenised alone as every reply's header is.

    It follows the last message directly, after a user turn's closing newline or, as AI2's
    template has it, straight after a final reply's ``<|endoftext|>``.
    """
    return _encode_plain(tokenizer, [f"{policy.TULU_ROLE_MARKER.format(role=policy.SUPERVISED_ROLE)}\n"])[0]


# ---------------------------------------------------------------------------------------
# qwen_nothink: Qwen 3.5/3.8's own template with thinking off
# ---------------------------------------------------------------------------------------


def _qwen_nothink_check(messages: Sequence[Mapping]) -> None:
    """Refuse what Qwen's own template refuses for text messages: a system message after the first, or no user turn."""
    if any(m["role"] == "system" for m in messages[1:]):
        raise ChatFormatError("qwen_nothink: a system message must be the first message (Qwen's template refuses it)")
    if not any(m["role"] == "user" for m in messages):
        raise ChatFormatError("qwen_nothink: a conversation needs a user message (Qwen's template refuses it)")


def _qwen_nothink_render(messages: Sequence[Mapping], add_generation_prompt: bool) -> str:
    """qwen_nothink's text; equal to ``apply_chat_template`` with ``QWEN_NOTHINK_TEMPLATE``, and to Qwen 3.8's own
    template with ``enable_thinking=False`` (every content trimmed; an empty system message renders nothing)."""
    _qwen_nothink_check(messages)
    text = ""
    for m in messages:
        content = m["content"].strip()
        if m["role"] == "system":
            text += f"{IM_START}system\n{content}{IM_END}\n" if content else ""
        elif m["role"] == policy.SUPERVISED_ROLE:
            text += f"{QWEN_NOTHINK_REPLY_HEADER}{content}{IM_END}\n"
        else:
            text += f"{IM_START}{m['role']}\n{content}{IM_END}\n"
    if add_generation_prompt:
        text += QWEN_NOTHINK_REPLY_HEADER
    return text


def _qwen_nothink_reply_header(tokenizer) -> list[int]:
    """The ids of ``<|im_start|>assistant\n<think>\n\n</think>\n\n``: the control tokens by id, the rest plain text."""
    im_start, think, unthink = (tokenizer.convert_tokens_to_ids(t) for t in (IM_START, policy.THINK_OPEN,
                                                                             policy.THINK_CLOSE))
    role, gap = _encode_plain(tokenizer, [_header_text(policy.SUPERVISED_ROLE), "\n\n"])
    return [im_start, *role, think, *gap, unthink, *gap]


def _qwen_nothink_turns(tokenizer, messages: Sequence[Mapping]) -> list[EncodedTurn]:
    """qwen_nothink turns: ChatML's (each turn opens with ``<|im_start|>``), every content trimmed, every reply's header
    the generation prompt with its empty think block; supervised are a reply's content and ``<|im_end|>``, nothing else.
    An empty system message is a turn with no tokens, as the template renders nothing for it."""
    _qwen_nothink_check(messages)
    im_end = tokenizer.convert_tokens_to_ids(IM_END)
    im_start = tokenizer.convert_tokens_to_ids(IM_START)
    reply_header = _qwen_nothink_reply_header(tokenizer)
    texts = []
    for m in messages:
        content = m["content"].strip()
        texts += [content] if m["role"] == policy.SUPERVISED_ROLE else [_header_text(m["role"]) + content]
    encoded = _encode_plain(tokenizer, [*texts, "\n"])  # one tokenizer call per conversation
    newline = encoded.pop()
    ignored = policy.IGNORE_INDEX
    turns = []
    for m, piece in zip(messages, encoded):
        if m["role"] == "system" and not m["content"].strip():
            ids, labels = [], []
        elif m["role"] == policy.SUPERVISED_ROLE:
            ids = [*reply_header, *piece, im_end, *newline]
            labels = [ignored] * len(reply_header) + [*piece, im_end] + [ignored] * len(newline)
        else:
            ids = [im_start, *piece, im_end, *newline]
            labels = [ignored] * len(ids)
        turns.append(EncodedTurn(m["role"], tuple(ids), tuple(labels)))
    return turns


# ---------------------------------------------------------------------------------------
# k2_nothink: IFM's K2 Horizon template (K2-Horizon-4B-Q4_K_M.gguf) with thinking off
# ---------------------------------------------------------------------------------------


def _k2_nothink_check(messages: Sequence[Mapping]) -> None:
    """Refuse a late system message, a conversation with no user turn (as qwen_nothink does), and think-tag text in
    any message: IFM's template would split a reply on it, and K2's tokenizer reads the tag as its token, not text."""
    if any(m["role"] == "system" for m in messages[1:]):
        raise ChatFormatError("k2_nothink: a system message must be the first message")
    if not any(m["role"] == "user" for m in messages):
        raise ChatFormatError("k2_nothink: a conversation needs a user message")
    for i, m in enumerate(messages):
        if any(marker in m["content"] for marker in policy.K2_THINK_MARKERS):
            raise ChatFormatError(f"k2_nothink: message {i} holds a think tag's text, which IFM's template would parse")


def _k2_reply(content: str) -> str:
    """A reply's content as IFM's template writes it: its leading line feeds dropped, nothing else changed."""
    return content.lstrip("\n")


def _k2_nothink_render(messages: Sequence[Mapping], add_generation_prompt: bool) -> str:
    """k2_nothink's text; equal to ``apply_chat_template`` with ``K2_NOTHINK_TEMPLATE``, and to IFM's GGUF
    template with ``enable_thinking=False`` (no trimming; a reply loses only its leading line feeds)."""
    _k2_nothink_check(messages)
    text = policy.K2_BEGIN_OF_TEXT
    for m in messages:
        if m["role"] == policy.SUPERVISED_ROLE:
            text += f"{K2_NOTHINK_REPLY_HEADER}{_k2_reply(m['content'])}{policy.K2_IM_END}"
        else:
            text += f"{policy.K2_IM_START}{m['role']}\n{m['content']}{policy.K2_IM_END}"
    if add_generation_prompt:
        text += K2_NOTHINK_REPLY_HEADER
    return text


def _k2_ids(tokenizer, *tokens: str) -> list[int]:
    """The ids of K2's control tokens, by id (never parsed from text)."""
    return [tokenizer.convert_tokens_to_ids(t) for t in tokens]


def _k2_nothink_reply_header(tokenizer) -> list[int]:
    """The ids of ``<|ifm|im_start|>assistant\\n<ifm|think>\\n</ifm|think>\\n``: the control tokens by id, the rest
    plain text, each piece as K2's tokenizer cuts a rendered string (every added token is a hard boundary)."""
    im_start, think, unthink = _k2_ids(tokenizer, policy.K2_IM_START, policy.K2_THINK_OPEN, policy.K2_THINK_CLOSE)
    role, gap = _encode_plain(tokenizer, [_header_text(policy.SUPERVISED_ROLE), "\n"])
    return [im_start, *role, think, *gap, unthink, *gap]


def _k2_nothink_turns(tokenizer, messages: Sequence[Mapping]) -> list[EncodedTurn]:
    """k2_nothink turns: the beginning of text opens the first turn (as in tulu); every other turn opens with
    ``<|ifm|im_start|>`` and ends with ``<|ifm|im_end|>``, with nothing between turns.

    K2's tokenizer cuts a rendered string at every added token, so each piece of text between two control tokens is
    tokenised on its own, and so here. A reply's piece is the header's last line feed and the reply together
    (``\\n{content}``), as the rendered string holds them: its supervised ids are what follows the line feed's own ids
    (the prefix-length rule tulu uses). A reply starting with whitespace and a line feed would merge with that line
    feed into one token; that token is then the header's, unsupervised, so the ids still equal the string's.
    Supervised: each reply's content and its ``<|ifm|im_end|>``; nothing else.
    """
    _k2_nothink_check(messages)
    bos, im_start, im_end, think, unthink = _k2_ids(tokenizer, policy.K2_BEGIN_OF_TEXT, policy.K2_IM_START,
                                                    policy.K2_IM_END, policy.K2_THINK_OPEN, policy.K2_THINK_CLOSE)
    texts = []
    for m in messages:
        if m["role"] == policy.SUPERVISED_ROLE:
            texts += ["\n" + _k2_reply(m["content"])]
        else:
            texts += [_header_text(m["role"]) + m["content"]]
    encoded = _encode_plain(tokenizer, [*texts, _header_text(policy.SUPERVISED_ROLE), "\n"])  # one call
    role, gap = encoded.pop(-2), encoded.pop()
    ignored = policy.IGNORE_INDEX
    turns = []
    for i, (m, piece) in enumerate(zip(messages, encoded)):
        opening = [bos] if i == 0 else []
        if m["role"] == policy.SUPERVISED_ROLE:
            cut = len(gap) if piece[:len(gap)] == gap else 1   # the header's line feed, or the token it merged into
            header = [*opening, im_start, *role, think, *gap, unthink, *piece[:cut]]
            ids = [*header, *piece[cut:], im_end]
            labels = [ignored] * len(header) + [*piece[cut:], im_end]
        else:
            ids = [*opening, im_start, *piece, im_end]
            labels = [ignored] * len(ids)
        turns.append(EncodedTurn(m["role"], tuple(ids), tuple(labels)))
    return turns


# ---------------------------------------------------------------------------------------
# The formats, by name (policy.CHAT_FORMATS)
# ---------------------------------------------------------------------------------------


FORMATS: Mapping[str, ChatFormat] = types.MappingProxyType({
    "chatml": ChatFormat(
        name="chatml", template=CHAT_TEMPLATE, end_of_turn=IM_END, pad=policy.PAD_TOKEN, bos=None,
        control_tokens=(IM_START, IM_END, policy.PAD_TOKEN), roles=policy.CHAT_ROLES,
        end_tokens=policy.GENERATION_END_TOKENS, render_text=_chatml_render, turns=_chatml_turns,
        reply_header=_chatml_reply_header,
    ),
    "tulu": ChatFormat(
        name="tulu", template=TULU_TEMPLATE, end_of_turn=policy.TULU_END_OF_TEXT, pad=policy.TULU_PAD_TOKEN,
        bos=policy.TULU_END_OF_TEXT, control_tokens=(policy.TULU_END_OF_TEXT, policy.TULU_PAD_TOKEN),
        roles=policy.CHAT_ROLES, end_tokens=policy.TULU_GENERATION_END_TOKENS, render_text=_tulu_render,
        turns=_tulu_turns, reply_header=_tulu_reply_header,
    ),
    "qwen_nothink": ChatFormat(
        name="qwen_nothink", template=QWEN_NOTHINK_TEMPLATE, end_of_turn=IM_END, pad=policy.PAD_TOKEN, bos=None,
        control_tokens=(IM_START, IM_END, policy.PAD_TOKEN, policy.THINK_OPEN, policy.THINK_CLOSE),
        roles=policy.CHAT_ROLES, end_tokens=policy.GENERATION_END_TOKENS, render_text=_qwen_nothink_render,
        turns=_qwen_nothink_turns, reply_header=_qwen_nothink_reply_header,
    ),
    "k2_nothink": ChatFormat(
        name="k2_nothink", template=K2_NOTHINK_TEMPLATE, end_of_turn=policy.K2_IM_END, pad=policy.K2_END_OF_TEXT,
        bos=policy.K2_BEGIN_OF_TEXT,
        control_tokens=(policy.K2_BEGIN_OF_TEXT, policy.K2_IM_START, policy.K2_IM_END, policy.K2_END_OF_TEXT,
                        policy.K2_THINK_OPEN, policy.K2_THINK_CLOSE),
        roles=policy.CHAT_ROLES, end_tokens=policy.K2_GENERATION_END_TOKENS, render_text=_k2_nothink_render,
        turns=_k2_nothink_turns, reply_header=_k2_nothink_reply_header,
    ),
})
if tuple(FORMATS) != policy.CHAT_FORMATS or policy.DEFAULT_CHAT_FORMAT not in FORMATS:
    raise ImportError(f"chat formats {tuple(FORMATS)} do not match policy.CHAT_FORMATS {policy.CHAT_FORMATS}")
if any(not fmt.end_tokens or fmt.end_tokens[0] != fmt.end_of_turn for fmt in FORMATS.values()):
    raise ImportError("every chat format's end tokens must begin with its own end of turn")


def end_tokens(chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> tuple[str, ...]:
    """The tokens that end a completion of a model in ``chat_format``, in order: the one home of the rule.

    ChatML's are ``<|im_end|>`` and ``<|endoftext|>`` (``policy.GENERATION_END_TOKENS``, unchanged);
    tulu's is ``<|endoftext|>`` alone (``policy.TULU_GENERATION_END_TOKENS``): a tulu model never
    trained on ``<|im_end|>``, though its vocabulary holds it. Every place that ends a model's
    completion reads it: ``generate.end_token_ids`` (sampling, dev monitoring, the evaluator) and
    ``stage.generation_config`` (what ``final/`` carries). An unknown name is ``named_format``'s refusal.
    """
    return named_format(chat_format).end_tokens


# ---------------------------------------------------------------------------------------
# Models that do not speak this library's format
# ---------------------------------------------------------------------------------------


def has_ludus_template(tokenizer, chat_format: str = policy.DEFAULT_CHAT_FORMAT) -> bool:
    """True when the tokenizer carries exactly a format's chat template, as the SFT pipeline writes it.

    The template text decides, as in the RL stage: any other template (a lab's own chat
    model, a base model's shipped template) is foreign and is used as it is. ``chat_format``
    names the format whose template counts; note that ``tulu``'s template is AI2's own, so a
    tokenizer of AI2's carries it too, and is prompted alike either way.
    """
    template = named_format(chat_format).template  # the name first: an unknown one is refused before the tokenizer is read
    return tokenizer.chat_template == template


def encode_with_own_template(tokenizer, messages: Sequence[dict]) -> list[int]:
    """The ids a model with a foreign template is prompted with: its own template, generation prompt on.

    There is no SFT encoding to match for such a model, so the library's template path is
    the model's own format (``tokenizer.apply_chat_template``, transformers 5.23, one
    conversation, ``add_generation_prompt=True``). A tokenizer without a template is refused.
    """
    template = tokenizer.chat_template
    if not isinstance(template, str) or not template.strip():
        raise ChatFormatError("the tokenizer has no chat template of its own to prompt through")
    tokenized = tokenizer.apply_chat_template(
        conversation=[list(messages)], add_generation_prompt=True, tokenize=True, return_dict=True
    )
    return list(tokenized["input_ids"][0])
