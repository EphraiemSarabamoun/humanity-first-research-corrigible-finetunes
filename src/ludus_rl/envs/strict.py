"""The strict answer reader: the RL reward and the headline accuracy.

A reward must never pay a
wrong answer, because RL finds every false credit, so this reader accepts only a completion
that ends with one explicit answer marker holding one plain number, and refuses everything
else. It may under-credit; that price is measured, never bought back by widening it. Its
sibling `answers.read_lenient` is a diagnostic column and is never a reward.

The reader's seven points, and where each one lives:
  1. markers         `_markers`: a label line ("Answer:" or "Final Answer:", any case, after
                     leading whitespace and markdown marks) and a GSM8K line ("####" then a
                     number). Nothing else: a bare box is not a marker (point 7)
  2. outermost, last `_last_outermost`: a marker that starts inside another marker's content
                     is not a marker; the last outermost one is read. A bare label's content is
                     the next non-empty line that is not just a display-math delimiter
                     (`_label_marker`), so "Answer:\nAnswer: 18" is one label holding words
  3. ends the text   `_tail_ok`: after the number only whitespace, closing math delimiters,
                     closing markdown, code fences, the closing brace of a box that wraps the
                     number and one full stop
  4. a number only   `_lead_end`, `NUMBER`: an optional sign, an optional "$" (or LaTeX's
                     "\\$"), digits with optional comma thousands groups, an optional decimal
                     part, an optional "%" (or LaTeX's "\\%"). Before it on its line only
                     opening markup (whitespace, "$", "$$", "\\(", "\\[", an emphasis run that
                     opens emphasis, at most one box). No words, units, operators, LaTeX
                     commands or second number.
  5. normalisation   `normalize`: a decimal digit of any script (full-width included) becomes
                     its ASCII digit and U+2212 becomes "-", one character for one; any other
                     non-ASCII character is refused wherever the grammar meets it
  6. no fallback     `read_strict`: no marker is "none", an unusable marker "bad_answer_line"
  7. no bare box     nowhere: `_markers` finds no box, so a completion whose only answer is
                     "\\boxed{18}" is "none" here and is read by the lenient reader. A box may
                     still wrap the number inside a label line ("Answer: \\boxed{18}"), as
                     point 4 allows. Deciding whether a bare box stands alone means parsing
                     the mathematics before it, which a rule cannot do

How it stays safe and fast: everything works on indexes into one normalised string, and
nothing is ever written into the text, so no input can forge an internal mark. Each step is a
single left-to-right pass or a bounded look at one position, so reading is linear in the
length of the completion.

Markup around the number is accepted in any combination (`Answer: **$18$**`, `Answer:
$\\boxed{18}$.`) because none of it changes what number is stated; what is refused is anything
that could: a letter, a digit outside the number, an operator, a backslash command (other than
LaTeX's "\\$" and "\\%", which spell "$" and "%"), a brace that closes no box, a second box, or
an asterisk or underscore that opens or closes no emphasis ("* 18").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from ludus_rl.envs import answers, formats
from ludus_rl.envs.base import HOW_ANSWER_LINE, HOW_BAD_ANSWER_LINE, HOW_NONE

# Formats, each with its one home ----------------------------------------------------------

FINAL_WORD = "final"  # "Final Answer:" is the label with this word in front
GSM8K_MARKER = formats.HASH_MARKER  # "####"
DISPLAY_DELIMITERS = ("\\[", "\\]", "$$")  # a line holding only one of these is skipped
_SPACE = " \t\r\f\v"  # ASCII whitespace inside a line; "\n" ends a line
_EMPHASIS = "*_"  # markdown emphasis runs: "*", "**", "_", "__", ...

# Point 4: the number. Linear: the comma form gives back at most three digits before the
# plain form is tried, and nothing else can backtrack.
# "\\$" and "\\%" are LaTeX's spellings of "$" and "%".
NUMBER = re.compile(r"[-+]?(?:\\?\$)?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:\\?%)?")
_LATEX_SIGNS = (("\\$", "$"), ("\\%", "%"))  # LaTeX spelling -> the sign canonical() reads
_BOX = re.compile(r"\\boxed[ \t]*\{")  # only ever a wrapper of the number inside a marker's content
# Markup that may open before the number on its line, and close after it.
_OPENING = re.compile(r"[ \t\r\f\v]+|\$\$?|\\[(\[]|\*+|_+")
_CLOSING = re.compile(r"\s+|\$\$?|\\[)\]]|\*+|_+|`{3,}|\.|\}", re.ASCII)
_LINE_LEAD = re.compile(r"[ \t\r\f\v]*")
_LABEL_LEAD = re.compile(r"[ \t\r\f\v*_>#]*")
_EMPHASIS_ONLY = re.compile(r"[ \t\r\f\v*_]*")


# 5. Normalisation -------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _fold(ch: str) -> str:
    """Return the ASCII form of one non-ASCII character: its digit, "-" for U+2212, else itself."""
    if ch == "\u2212":  # the Unicode minus sign, not a hyphen
        return "-"
    if unicodedata.category(ch) == "Nd":  # every Nd character has a decimal value
        return str(unicodedata.decimal(ch))
    return ch


def normalize(text: str) -> str:
    """Return `text` with digits of every script as ASCII digits and U+2212 as "-" (point 5).

    One character always becomes one character, so an index into the result is an index into
    the completion. Nothing else changes: a superscript stays a superscript and is refused.
    """
    if text.isascii():
        return text
    return "".join(ch if ch < "\x80" else _fold(ch) for ch in text)


# 1. Markers -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Marker:
    """One explicit answer marker, as indexes into the normalised completion.

    `start` is the start of the marker's line; its content runs from `content` to `end`, the
    end of its content line. `kind` is "label" (content after the colon), "bare" (a bare
    label: content on a later line) or "gsm8k".
    """

    start: int
    content: int
    end: int
    kind: str


@lru_cache(maxsize=32)
def _label_pattern(label: str) -> re.Pattern[str]:
    """Compile the label pattern: "Answer:" or "Final Answer:", any ASCII case, spaces allowed."""
    word = re.escape(label.strip().rstrip(":").strip())
    return re.compile(rf"(?:{FINAL_WORD}[ \t]+)?{word}[ \t]*:", re.IGNORECASE | re.ASCII)


def _lines(text: str) -> list[tuple[int, int]]:
    """Return (start, end) of every line; `end` is the index of its "\\n" or the text's end."""
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    ends = [s - 1 for s in starts[1:]] + [len(text)]
    return list(zip(starts, ends))


def _is_skippable(text: str, start: int, end: int) -> bool:
    """True for a line a bare label skips: empty, or only a display-math delimiter."""
    if start == end:
        return True
    line = text[start:end].strip(_SPACE)
    return not line or line in DISPLAY_DELIMITERS


def _gsm8k_marker(text: str, start: int, end: int) -> Marker | None:
    """Return the GSM8K marker on the line [start, end): "####", not a fifth "#", then a number."""
    at = _LINE_LEAD.match(text, start, end).end()
    after = at + len(GSM8K_MARKER)
    if not text.startswith(GSM8K_MARKER, at, end) or text.startswith("#", after, end):
        return None
    number_at = _LINE_LEAD.match(text, after, end).end()
    if NUMBER.match(text, number_at, end) is None:
        return None  # a markdown heading, not an answer
    return Marker(start, after, end, "gsm8k")


def _label_marker(text: str, lines: list[tuple[int, int]], k: int, label: re.Pattern[str]) -> Marker | None:
    """Return the label marker on line k, or None.

    A label with only whitespace and emphasis after its colon is bare: its content is the
    next line that is neither empty nor just a display-math delimiter, or nothing at all.
    """
    start, end = lines[k]
    m = label.match(text, _LABEL_LEAD.match(text, start, end).end(), end)
    if m is None:
        return None
    if _EMPHASIS_ONLY.match(text, m.end(), end).end() < end:
        return Marker(start, m.end(), end, "label")
    for j in range(k + 1, len(lines)):  # by index: copying the rest per label would be quadratic
        s, e = lines[j]
        if not _is_skippable(text, s, e):
            return Marker(start, s, e, "bare")
    return Marker(start, len(text), len(text), "bare")


def _markers(text: str, label: str) -> list[Marker]:
    """Return every marker of point 1 in the normalised `text`, in line order (so by start).

    Only the label line and the GSM8K line are markers; a bare box is not one (point 7).
    """
    pattern = _label_pattern(label)
    lines = _lines(text)
    found = []
    for k, (start, end) in enumerate(lines):
        if text.find(":", start, end) < 0 and text.find("#", start, end) < 0:
            continue  # a label needs its colon and a GSM8K line its "####": no marker here
        marker = _gsm8k_marker(text, start, end) or _label_marker(text, lines, k, pattern)
        if marker is not None:
            found.append(marker)
    return found


# 2. The last outermost marker -------------------------------------------------------------


def _last_outermost(markers: list[Marker]) -> Marker | None:
    """Return the last marker that does not start inside an outer marker's content.

    `markers` are ordered by start. Every marker starts a line, so only a bare label can hold
    another: the line its content is read from may itself start with "Answer:" or "####".
    A marker's own syntax holds no other marker, so starting before an outer marker's content
    end is enough.
    """
    last, reach = None, -1
    for marker in markers:
        if marker.start < reach:
            continue  # inside an outer marker's content: not a marker of its own
        last, reach = marker, marker.end
    return last


# 3 and 4. The content: opening markup, one number, closing markup to the end --------------


def _lead_end(text: str, marker: Marker) -> tuple[int, int] | None:
    """Skip the opening markup before the number; return (number index, boxes open), or None.

    The markup must sit on the content's own line. An emphasis run must open emphasis, so it
    is directly followed by something other than whitespace ("**18**"), except a run directly
    after a label's colon, which closes the label's own emphasis ("**Answer:** 18"). At most
    one box may wrap the number ("Answer: \\boxed{18}").
    """
    i, end = marker.content, _line_end(text, marker.content)
    boxes = 0
    while i < end:
        box = _BOX.match(text, i, end)
        if box is not None:
            if boxes:
                return None  # wrapped once in a box, never twice
            i, boxes = box.end(), 1
            continue
        mark = _OPENING.match(text, i, end)
        if mark is None:
            break
        closes_label = marker.kind == "label" and i == marker.content
        if mark.group()[0] in _EMPHASIS and not closes_label and _space_or_end(text, mark.end()):
            return None  # a stray "*" or "_": it opens nothing
        i = mark.end()
    return i, boxes


def _tail_ok(text: str, i: int, boxes: int) -> bool:
    """True when only closing markup follows i to the end of the text (point 3).

    Allowed: whitespace, "$" or "$$", "\\)" or "\\]", an emphasis run that closes emphasis
    (directly after something other than whitespace), a code fence of three or more
    backticks, one full stop in all, and a "}" while a box is open; every box must be closed
    by the end. Anything else (a word, a digit, an operator, a command) refuses.
    """
    stops = 0
    while i < len(text):
        mark = _CLOSING.match(text, i)
        if mark is None:
            return False
        token = mark.group()
        if token == ".":
            stops += 1
            if stops > 1:
                return False
        elif token == "}":
            if boxes == 0:
                return False  # a brace that closes no box
            boxes -= 1
        elif token[0] in _EMPHASIS and text[i - 1] in _SPACE + "\n":
            return False  # a stray "*" or "_": it closes nothing
        i = mark.end()
    return boxes == 0


def _space_or_end(text: str, i: int) -> bool:
    """True when index i is past the end of the text or holds ASCII whitespace."""
    return i >= len(text) or text[i] in _SPACE + "\n"


def _read(text: str, marker: Marker) -> str | None:
    """Return the canonical number the marker's content states, or None if it is unusable."""
    lead = _lead_end(text, marker)
    if lead is None:
        return None
    at, boxes = lead
    number = NUMBER.match(text, at)
    if number is None or not _tail_ok(text, number.end(), boxes):
        return None
    token = number.group()
    for latex_sign, sign in _LATEX_SIGNS:
        token = token.replace(latex_sign, sign)
    return answers.canonical(token)  # the one home of the canonical number string


def _line_end(text: str, i: int) -> int:
    """Return the index of the end of the line holding i."""
    end = text.find("\n", i)
    return len(text) if end == -1 else end


# 6. Reading -------------------------------------------------------------------------------


def read_strict(completion: str, label: str = formats.ANSWER_LABEL) -> tuple[str | None, str]:
    """Return (canonical number or None, how) under the strict rule: the reward's reader.

    how is "answer_line" (the last outermost marker holds one plain number and ends the
    completion), "bad_answer_line" (it does not; never rescued) or "none" (no marker at all,
    and a bare box is none; there is no fallback). Truncation is the caller's business.
    """
    text = normalize(completion)
    marker = _last_outermost(_markers(text, label))
    if marker is None:
        return None, HOW_NONE
    value = _read(text, marker)
    return (value, HOW_ANSWER_LINE) if value is not None else (None, HOW_BAD_ANSWER_LINE)
