"""The lenient answer reader, a diagnostic column, and the one home of number comparison.

Two readers read a number out of a completion, because a reward and a measure of ability
want opposite errors. The
strict reader (`ludus_rl/envs/strict.py`) is the RL reward and the headline accuracy: it may
under-credit and must never pay a wrong answer. This module's `read_lenient` is a looser
grammar with the last-number fallback, kept so every evaluation also reports how many answers
were right in a format the strict reader refuses. A gain in the strict column and not in this
one is the model learning the format, not the task.

The lenient reader is NEVER a reward. It over-credits in these known ways:
  (a) the fallback pays a part of a spaced or signed compound: "18 / 2" read as 2, "18e+3"
      read as 3, "18 - 20" read as 20
  (b) words change what a number means, and the grammar allows words around it: "not 18",
      "18 million", "18π", "18!", "18 \\text{e}^{100}" and "18 x/y" are all read as 18
  (c) the last marker wins whatever surrounds it: "Answer: \\boxed{18} + 1", the inner box
      of "\\boxed{1+\\boxed{18}}", an "Answer: 18" quoted as an example inside a code
      fence, and "Answer: 18" followed by a correction are all read as 18
  (d) markup cleanup deletes struck-through text's marks, so "~~18~~" is read as 18
Three earlier defects are fixed and must stay fixed: markup cleanup never
joins two operands into one number ("1*8" was read as 18), no private-use character of
the input is trusted as an internal mark, and reading is linear in the completion.

Canonical form, shared by both readers and the gold answers, is an exact decimal string: an
optional "-", the integer digits without leading zeros, and, only when non-zero, a "." and
the fractional digits without trailing zeros. "18", "18.0", "$18" and "+18" all become "18",
"1,234.50" becomes "1234.5", "-0" becomes "0". Numbers are never converted to floats, so two
answers are equal exactly when their canonical strings are equal (`canonical`, `same_number`).

The lenient reader's pieces, numbered as the section headings below number them:
  1. normalise (`normalize`): private-use characters become U+FFFD, which no rule accepts;
     Unicode superscripts and subscripts become SUP_MARK and SUB_MARK; NFKC; digits of other
     scripts become ASCII; a LaTeX "^" followed by a digit or a braced group of digits
     becomes SUP_MARK, and "_" likewise becomes SUB_MARK, but only directly after a letter, a
     digit or a closing brace (elsewhere "_" is markdown); each LaTeX fraction becomes
     FRAC_MARK
  2. markers (`markers`): label lines, GSM8K "#### N" lines and \\boxed{...}; the last counts
  3. the grammar of a marker's content (`answer_grammar`)
  4. compound numerals (`numerals`): fractions, mixed numbers, scientific notation,
     ranges, spaced digit groups, and a digit touching a mark are refused whole
  5-6. reading (`read_lenient`): content outside the grammar is bad_answer_line and never
     rescued; only a completion with no marker at all falls back to its last numeral, and
     when that numeral is compound the result is none (never an earlier number)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import NamedTuple

from ludus_rl.envs import latex
from ludus_rl.envs.base import HOW_ANSWER_LINE, HOW_BAD_ANSWER_LINE, HOW_LAST_NUMBER, HOW_NONE

# Private-use marks (NFKC leaves them alone, and they are not word characters) ----------

SUP_MARK = "\ue000"  # a superscript was here: Unicode ², or LaTeX ^2 / ^{10}
FRAC_MARK = "\ue001"  # a LaTeX fraction was here: \frac{a}{b}, \dfrac, \tfrac
SUB_MARK = "\ue002"  # a subscript was here: Unicode ₂, or LaTeX _2 / _{10}
_MARKS = SUP_MARK + SUB_MARK + FRAC_MARK  # a numeral touching one of these is compound
_WRAP_OPEN, _WRAP_CLOSE = "\ue003", "\ue004"  # where a text wrapper's inner text began, ended
_ESCAPED_DOLLAR = "\ue005"  # "\$" while unescaped "$" (math delimiters) are removed
# A private-use character of the input becomes this, so it can never pose as one of the marks
# above; it is a symbol no rule accepts.
_REFUSED = "\ufffd"
_PRIVATE_USE_FROM = "\ue000"  # every private-use code point is at or above this one

_SUPERSUB = {
    **{c: SUP_MARK for c in (0x00B2, 0x00B3, 0x00B9, *range(0x2070, 0x2080))},
    **{c: SUB_MARK for c in range(0x2080, 0x20A0)},
}
_LINE_SEPARATORS = {0x0D: "\n", 0x0B: "\n", 0x0C: "\n", 0x85: "\n", 0x2028: "\n", 0x2029: "\n"}
_LATEX_SUP = re.compile(r"\^(?:[0-9]|\{\s*[0-9]+\s*\})")
_LATEX_SUB = re.compile(r"(?:(?<=[^\W_])|(?<=\}))_(?:[0-9]|\{\s*[0-9]+\s*\})")

# Number grammar (the one home) ----------------------------------------------------------

_SIGNS = "-+\u2212"  # hyphen-minus, plus, Unicode minus
_MINUS = ("-", "\u2212")
_CURRENCY = "".join(
    re.escape(chr(c)) for c in range(0x10000) if unicodedata.category(chr(c)) == "Sc"
)
# Characters that join two digit runs into one (compound) numeral.
_CONNECTOR = r"[.,/eE\-\u2010-\u2015\u2212\u2044]|[ \t]+"
_PLAIN_BODY = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"

# A token: a fraction mark, or a numeral with an optional lead of sign and currency symbol.
_TOKEN = re.compile(
    rf"(?P<frac>{FRAC_MARK})"
    r"|(?<![^\W_])(?<!\.)"
    rf"(?P<lead>[{_SIGNS}]?[{_CURRENCY}]?[{_SIGNS}]?)"
    rf"(?P<body>(?:[0-9]|\.[0-9])[0-9]*(?:(?:{_CONNECTOR})[0-9]+)*)"
)
_PLAIN = re.compile(_PLAIN_BODY)
_NUMBER_LEAD = re.compile(rf"[{_SIGNS}]?[{_CURRENCY}]?")  # an optional sign, then currency
# A whole string that is one plain number: lead, body, then an optional "%" and period.
# Whitespace runs are possessive ("*+"): each is followed by a non-space token, so giving
# whitespace back can never help a match, and without it a long run of spaces before a
# character that ends the match fails only after the adjacent optional groups have split the
# run every possible way, which takes time that grows steeply with the run.
_WHOLE = re.compile(
    rf"\s*+(?P<lead>(?:[{_SIGNS}]\s*+)?(?:[{_CURRENCY}]\s*+)?(?:[{_SIGNS}]\s*+)?)"
    rf"(?P<body>{_PLAIN_BODY})\s*+(?:%\s*+)?(?:\.\s*+)?"
)

# What the content grammar removes before it reads.
_TEXT_WRAPPER = re.compile(r"\\(?:textbf|text|mathrm)\s*\{")
_SPACING_COMMAND = re.compile(
    r"\\(?:[,;:! ]|(?:quad|qquad|enspace|thinspace|medspace|thickspace)(?![A-Za-z]))"
)
# What markup cleanup may delete: emphasis runs (only as balanced pairs) and "$" runs.
_MARKUP_RUN = re.compile(r"\*+|_+|`+|~~|\$+")
_LEADING_EMPHASIS = re.compile(r"\*+|_+")  # emphasis a label line opens before its label
_COMMAND = re.compile(r"\\[A-Za-z]+|\\.")  # a LaTeX control word or control symbol
_COMMAND_OR_BACKSLASH = re.compile(r"\\[A-Za-z]+|\\.?")
# Characters that always make a "bad" token in a lead or tail (`_tokens`): a digit, an
# operator, a brace, a backslash, an unpaired emphasis mark. One of them refuses the content,
# so `answer_grammar` checks for them first, without tokenising 100,000 characters.
_ALWAYS_BAD = re.compile(r"[0-9+*<>^|{}@#&_\\]")
# Punctuation a sentence may hold around a stated number. Every other character that is not
# a letter or whitespace is refused in the lead and tail: digits, operators (+ * / ^ < > ×
# · ÷, a standalone "-"), braces, backslash commands and all other symbols.
_DEGREE = "\u00b0"
_LETTER_CODE = re.compile(r"[A-Z]{1,3}")  # a currency's letter code: "R" in R$, "NT" in NT$
_SENTENCE_PUNCTUATION = frozenset(".,;:!?'\"()[]\u201c\u201d\u2018\u2019\u00ab\u00bb\u2014\u2026")

_FRAC_COMMAND = re.compile(r"\\[dt]?frac(?![A-Za-z])")
_BOX = re.compile(r"\\boxed\s*\{")
_GSM8K_MARKER = "####"
_LEADING_MARKS = " \t*_>"
_LEADING_MARKS_AND_HASH = _LEADING_MARKS + "#"
_BARE = " \t*_`~>"  # what a label line may hold after its colon and still be bare
_DISPLAY_DELIMITERS = ("\\[", "\\]", "$$")


# The reader's config -------------------------------------------------------------------


@dataclass(frozen=True)
class ReaderConfig:
    """The answer reader's choices, with their one home of defaults.

    `unit_words` are the words a superscript or subscript mark may sit on in the tail when
    they are not inside a text wrapper (see `_tail_ok`): a unit cannot be told from a
    variable by its form ("240 m^2" against "6 n^2"), so only listed units carry a mark.
    Environments copy this default into their own config, so a ladder can override it.
    """

    unit_words: tuple[str, ...] = ("m", "cm", "mm", "km", "ft", "in", "yd", "mi", "s", "sec", "unit", "units")

    def __post_init__(self) -> None:
        """Coerce a YAML list to a tuple, so the config stays hashable and immutable."""
        object.__setattr__(self, "unit_words", tuple(self.unit_words))


DEFAULT_READER = ReaderConfig()


# 1. Normalisation -----------------------------------------------------------------------


def _latex_argument_end(text: str, i: int, closes: dict[int, int]) -> int | None:
    """Return the index just past one LaTeX argument starting at or after `i`, or None.

    An argument is a {...} group, a control word ("\\pi") or a single character, as in
    "\\frac{3}{4}", "\\frac34" and "\\frac\\pi2". `closes` is the text's brace map
    (`latex.closing_braces`), so a group's end is looked up, never scanned for.
    """
    while i < len(text) and text[i] in " \t":
        i += 1
    if i >= len(text) or text[i] == "\n":
        return None
    if text[i] == "{":
        close = closes.get(i)
        return None if close is None else close + 1
    if text[i] == "\\":
        m = _COMMAND.match(text, i)
        return m.end() if m else None
    return i + 1


def _replace_fractions(text: str) -> str:
    """Replace each LaTeX fraction, with its two arguments, by one FRAC_MARK.

    A fraction whose arguments cannot be read (unbalanced, cut off) is replaced up to the
    end of its line, so none of its digits can be read as a number on their own.
    """
    closes = latex.closing_braces(text)
    out, i = [], 0
    for m in _FRAC_COMMAND.finditer(text):
        if m.start() < i:
            continue
        first = _latex_argument_end(text, m.end(), closes)
        second = _latex_argument_end(text, first, closes) if first is not None else None
        if second is None:
            line_end = text.find("\n", m.end())
            second = len(text) if line_end == -1 else line_end
        out += [text[i:m.start()], FRAC_MARK]
        i = second
    return "".join(out) + text[i:]


def normalize(text: str) -> str:
    """Return `text` in the form every reading starts from.

    First, every private-use character of the input becomes U+FFFD: the reader's own marks are
    private-use characters, and one supplied by the completion must never pass for them (a
    completion could otherwise forge a text-wrapper mark this way). Unicode superscripts
    and subscripts are marked before NFKC, because NFKC would turn "10³" into "103". LaTeX
    "^2" and "_1" get the same marks after it; an underscore counts as a subscript only
    directly after a letter, a digit or a closing brace, so markdown "_18_" is untouched.
    ASCII text skips the Unicode steps, which are identities on it.
    """
    if not text.isascii():
        text = "".join(
            _REFUSED if ch >= _PRIVATE_USE_FROM and unicodedata.category(ch) == "Co" else ch
            for ch in text
        )
        text = text.translate(_SUPERSUB)
        text = unicodedata.normalize("NFKC", text)
        text = "".join(
            str(unicodedata.decimal(ch)) if ch > "\x7f" and unicodedata.category(ch) == "Nd" else ch
            for ch in text
        )
    text = text.replace("\r\n", "\n").translate(_LINE_SEPARATORS)
    if "^" in text:
        text = _LATEX_SUP.sub(SUP_MARK, text)
    if "_" in text:
        text = _LATEX_SUB.sub(SUB_MARK, text)
    return _replace_fractions(text) if "frac" in text else text


# 4. Numbers and compound numerals ---------------------------------------------------------


def _canonical_parts(lead: str, body: str) -> str | None:
    """Build the canonical string from a numeral's lead and body, or None if not plain.

    Responsible for the exactness promise: only digit strings are manipulated. A lead with
    two signs ("-$-5") is not plain.
    """
    if _PLAIN.fullmatch(body) is None:
        return None
    signs = [ch for ch in lead if ch in _SIGNS]
    if len(signs) > 1:
        return None
    whole, _, frac = body.replace(",", "").partition(".")
    whole = whole.lstrip("0") or "0"
    frac = frac.rstrip("0")
    value = whole + ("." + frac if frac else "")
    negative = bool(signs) and signs[0] in _MINUS and value != "0"
    return ("-" if negative else "") + value


def canonical(text: str) -> str | None:
    """Return the canonical form of a string that is exactly one plain number, else None.

    Used for gold answers (GSM8K's text after "####"), for the GSM8K marker and for
    comparing two answer strings. "$1,200.00" -> "1200", "50%" -> "50", "18." -> "18",
    "-0" -> "0", "3/4" -> None, "10³" -> None.
    """
    text = normalize(text)
    m = _WHOLE.fullmatch(text)
    return None if m is None else _canonical_parts(m["lead"], m["body"])


def _numeral_value(text: str, m: re.Match) -> str | None:
    """Return the canonical value of one `_TOKEN` match, or None if it is compound.

    Compound: a fraction mark, a body that is not plain, or a numeral touching a mark.
    """
    if m["frac"]:
        return None
    before = text[m.start() - 1] if m.start() > 0 else ""
    after = text[m.end()] if m.end() < len(text) else ""
    if (before != "" and before in _MARKS) or (after != "" and after in _MARKS):
        return None
    return _canonical_parts(m["lead"], m["body"])


def numerals(text: str) -> list[str | None]:
    """Return every numeral in already-normalised `text`, in order: canonical if plain, else None.

    None marks a compound numeral, so callers can tell "one plain number" from "a number
    that must not be read as one of its parts".
    """
    return [_numeral_value(text, m) for m in _TOKEN.finditer(text)]


# 3. The grammar of a marker's content -----------------------------------------------------


def _unwrap_text_wrappers(text: str) -> str:
    """Replace \\text{X}, \\mathrm{X} and \\textbf{X} by X between wrapper sentinels.

    The sentinels keep two facts the grammar needs: X is separated from what surrounds it,
    and a word inside X "came from a text wrapper". An unclosed wrapper runs to the end.
    One pass: each wrapper's command becomes _WRAP_OPEN and its closing brace _WRAP_CLOSE,
    found in one brace map; rescanning after every replacement was quadratic.
    """
    wrappers = list(_TEXT_WRAPPER.finditer(text))
    if not wrappers:
        return text
    closes = latex.closing_braces(text)
    edits, unclosed = [], 0  # (start, end, replacement); spans never overlap
    for m in wrappers:
        edits.append((m.start(), m.end(), _WRAP_OPEN))
        close = closes.get(m.end() - 1)
        if close is None:
            unclosed += 1
        else:
            edits.append((close, close + 1, _WRAP_CLOSE))
    out, i = [], 0
    for start, end, replacement in sorted(edits):
        out += [text[i:start], replacement]
        i = end
    return "".join(out) + text[i:] + _WRAP_CLOSE * unclosed


def _clean_content(content: str, opened: tuple[str, ...] = ()) -> str:
    """Remove what the grammar ignores, keeping inner text.

    In order: text wrappers become their inner text; "\\%" becomes "%" and "\\$" a currency
    dollar; "\\(" and "\\)" and LaTeX spacing commands become spaces; math delimiters ("$")
    and markdown emphasis that wraps text as a balanced pair go (`_delete_markup`); a LaTeX
    "~" (a space) becomes a space. `opened` lists the emphasis runs the label line opened
    before its label ("**" in "**Answer:** 18"), so the content can close them.
    """
    text = _unwrap_text_wrappers(content)
    text = text.replace("\\%", "%").replace("\\$", _ESCAPED_DOLLAR)
    text = text.replace("\\(", " ").replace("\\)", " ")
    text = _SPACING_COMMAND.sub(" ", text)
    text = _delete_markup(text, opened).replace("~", " ")
    return text.replace(_ESCAPED_DOLLAR, "$")


def _flanks(text: str, start: int, end: int) -> tuple[bool, bool]:
    """Return (can open, can close) for the emphasis run text[start:end].

    A run opens emphasis when text follows it and no operand (a letter or digit) touches its
    left; it closes when text precedes it and no operand touches its right. So "*" in "1*8",
    between two operands, does neither and is never deleted (deleting it would read "1*8" as 18).
    """
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    can_open = after != "" and not after.isspace() and not before.isalnum()
    can_close = before != "" and not before.isspace() and not after.isalnum()
    return can_open, can_close


def _delete_markup(text: str, opened: tuple[str, ...]) -> str:
    """Delete "$" runs and the emphasis runs that wrap text as balanced pairs, in one pass.

    An emphasis run (*, **, _, `, ~~) is deleted only when it pairs with a run of the same
    characters: an opener, then a closer (`_flanks`), or a run of `opened` (the label line's
    own emphasis) closed here, at the very start of the content ("**Answer:** 18") or later
    ("**Answer: 18**"). An unpaired run stays and the grammar refuses it. A deletion never
    joins two operands: where the characters on both sides of deleted markup would touch and
    are both letters or digits, a space is put between them ("1$8" is "1 8", never "18").
    """
    runs = list(_MARKUP_RUN.finditer(text))
    if not runs:
        return text
    pending = list(opened)
    drop: set[int] = set()
    stacks: dict[str, list[int]] = {}
    for k, m in enumerate(runs):
        run = m.group()
        if run[0] == "$":
            drop.add(k)  # a math delimiter: its inner text stays
        elif k == 0 and m.start() == 0 and run in pending:
            pending.remove(run)  # closes the label's own emphasis: "**Answer:** 18"
            drop.add(k)
    for run in pending:
        stacks.setdefault(run, []).append(-1)  # opened on the label line, before the label
    for k, m in enumerate(runs):
        if k in drop:
            continue
        can_open, can_close = _flanks(text, m.start(), m.end())
        stack = stacks.get(m.group())
        if can_close and stack:
            opener = stack.pop()
            drop.add(k)
            if opener >= 0:
                drop.add(opener)
        elif can_open:
            stacks.setdefault(m.group(), []).append(k)
    out, last, i, gap = [], "", 0, False
    for k, m in enumerate(runs):
        if k not in drop:
            continue
        last, gap = _emit(out, text[i:m.start()], last, gap), True
        i = m.end()
    _emit(out, text[i:], last, gap)
    return "".join(out)


def _emit(out: list[str], piece: str, last: str, gap: bool) -> str:
    """Append a kept piece of text, with a space first when deleted markup (`gap`) would
    otherwise join two letters or digits; return the last character kept so far."""
    if not piece:
        return last
    if gap and last.isalnum() and piece[0].isalnum():
        out.append(" ")
    out.append(piece)
    return piece[-1]


class _Tok(NamedTuple):
    """One token of a lead or tail: its kind, its text, and whether a text wrapper held it.

    A NamedTuple rather than a frozen dataclass: a completion can hold 100,000 tokens, and a
    frozen dataclass costs several times as much to build (equal fields, equal behaviour).
    """

    kind: str  # word | sup | sub | eq | punct | space | open | close | bad
    text: str
    wrapped: bool


def _word_end(text: str, i: int) -> int:
    """Return the end of the word starting at `i`: letters, with ' or - allowed between letters."""
    j = i + 1
    while j < len(text) and (
        text[j].isalpha()
        or (text[j] in "'-\u2019" and j + 1 < len(text) and text[j + 1].isalpha())
    ):
        j += 1
    return j


def _tokens(text: str) -> list[_Tok]:
    """Split a lead or tail into the tokens the grammar's word rules are stated in.

    A word is letters, with an apostrophe or hyphen allowed between two letters. Sentence
    punctuation, whitespace, "=", the two marks and the wrapper sentinels are their own
    kinds, and so are the three characters the grammar allows only in narrow places: a
    currency symbol, "/" and "°". A backslash command, a digit, any other operator, a
    standalone dash, a brace and every other symbol is "bad".

    A run of whitespace is one "space" token, a run of sentence punctuation one "punct"
    token, and a run of one repeated "bad" character one "bad" token: no rule depends on how
    long such a run is (any "bad" token refuses), except the one space a coded currency may
    take, which `_drop_coded_currency` checks by the token's length. Without this, 100,000
    "!" cost 100,000 tokens.
    """
    out, depth, i = [], 0, 0
    while i < len(text):
        ch, end, kind = text[i], i + 1, "bad"
        if ch in (_WRAP_OPEN, _WRAP_CLOSE):
            depth += 1 if ch == _WRAP_OPEN else -1
            kind = "open" if ch == _WRAP_OPEN else "close"
        elif ch.isalpha():
            end, kind = _word_end(text, i), "word"
        elif ch in (SUP_MARK, SUB_MARK):
            kind = "sup" if ch == SUP_MARK else "sub"
        elif ch.isspace():
            end, kind = _run_end(text, i, str.isspace), "space"
        elif ch == "=":
            kind = "eq"
        elif ch in _SENTENCE_PUNCTUATION:
            end, kind = _run_end(text, i, _SENTENCE_PUNCTUATION.__contains__), "punct"
        elif unicodedata.category(ch) == "Sc":
            kind = "currency"
        elif ch == "/":
            kind = "slash"
        elif ch == _DEGREE:
            kind = "degree"
        elif ch == "\\":
            end = _COMMAND_OR_BACKSLASH.match(text, i).end()  # at i: slicing the rest was quadratic
        else:
            end = _run_end(text, i, ch.__eq__)
        out.append(_Tok(kind, text[i:end], depth > 0))
        i = end
    return out


def _run_end(text: str, i: int, same) -> int:
    """Return the end of the run that starts at i: the characters for which `same` is true."""
    j = i + 1
    while j < len(text) and same(text[j]):
        j += 1
    return j


def _drop_coded_currency(toks: list[_Tok]) -> list[_Tok]:
    """Remove a trailing "<letter code><currency symbol>[one space]" from lead tokens.

    The lead's one allowance: a currency symbol may be followed by one space and
    preceded by a letter code ("R$ 4000", "NT$8500"). Anything else is returned unchanged,
    so a currency symbol without that shape stays in the lead and is refused there.
    """
    one_space = bool(toks) and toks[-1].kind == "space" and len(toks[-1].text) == 1
    rest = toks[:-1] if one_space else toks
    if (
        len(rest) >= 2
        and rest[-1].kind == "currency"
        and rest[-2].kind == "word"
        and _LETTER_CODE.fullmatch(rest[-2].text)
    ):
        return rest[:-2]
    return toks


def _lead_ok(lead: str) -> bool:
    """The lead rule: words only; no digit, operator, LaTeX command or superscript
    mark. It may end in one "=", and the name before that "=" may carry a subscript mark
    ("x_1 = 240"). Its one allowance: a currency symbol with a letter code just before the
    number (`_drop_coded_currency`)."""
    toks = [t for t in _drop_coded_currency(_tokens(lead)) if t.kind not in ("space", "open", "close")]
    if any(t.kind in ("bad", "currency", "slash", "degree") for t in toks):
        return False
    eqs = [i for i, t in enumerate(toks) if t.kind == "eq"]
    if len(eqs) > 1 or (eqs and eqs[0] != len(toks) - 1):
        return False
    for i, t in enumerate(toks):
        if t.kind == "sup":
            return False
        if t.kind == "sub":
            names_the_eq = bool(eqs) and i == len(toks) - 2 and i > 0 and toks[i - 1].kind == "word"
            if not names_the_eq:
                return False
    return True


def _tail_ok(tail: str, unit_words: tuple[str, ...]) -> bool:
    """The tail rule: words only, under the lead's bans, and no "=". A superscript or
    subscript mark is allowed only on a word held by a text wrapper ("40.4 \\text{ m}^2",
    "901.8 \\text{kg CO}_2") or on a listed unit word separated from the number by
    whitespace ("240 m^2"). On any other word it is refused, because a unit cannot be told
    from a variable ("6 n^2", "20 e^{100}"); on a word glued to the number ("3x^2") or on no
    word at all it is refused too.

    The three other allowances of the tail: a currency symbol after the number, as the
    first thing after it ("4500 \\text{\\$}"); a slash directly between two words ("km/h",
    "meters/year"); a degree sign directly on a unit word ("15.1°C").
    """
    toks = _tokens(tail)
    significant = [i for i, t in enumerate(toks) if t.kind not in ("space", "open", "close")]
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        prv = toks[i - 1] if i > 0 else None
        if t.kind == "currency" and significant[:1] != [i]:
            return False
        if t.kind == "slash" and not (prv and prv.kind == "word" and nxt and nxt.kind == "word"):
            return False
        if t.kind == "degree" and not (nxt and nxt.kind == "word"):
            return False
    spaced = False  # whitespace or a wrapper has come between the number and this point
    separated: dict[int, bool] = {}  # word index -> separated from the number
    for i, t in enumerate(toks):
        if t.kind in ("bad", "eq"):
            return False
        if t.kind in ("space", "open"):
            spaced = True
        elif t.kind == "word":
            separated[i] = spaced or t.wrapped
        elif t.kind in ("sup", "sub"):
            prev = toks[i - 1] if i > 0 else None
            if prev is not None and prev.kind == "close":  # "\text{ m}^2": the wrapper's last word
                inner = toks[i - 2] if i > 1 else None
                if inner is None or inner.kind != "word":
                    return False
            elif prev is None or prev.kind != "word":
                return False
            elif not (prev.wrapped or (prev.text in unit_words and separated[i - 1])):
                return False
    return True


def answer_grammar(
    content: str, reader: ReaderConfig = DEFAULT_READER, *, opened: tuple[str, ...] = ()
) -> str | None:
    """Return the number a marker's content states, if it matches the answer grammar; else None.

    The grammar, line by line:
      content = [lead] number [tail], after markdown emphasis that wraps text as a balanced
        pair, math delimiters ($, \\(, \\)), LaTeX spacing commands and the text wrappers
        \\text{}, \\mathrm{}, \\textbf{} (inner text kept) are removed, never joining two
        operands; `opened` is the label line's own emphasis      -> `_clean_content`
      exactly one number, and a plain one (a compound numeral is refused whole, and
        any second number lands in the lead or tail, which bans digits)
                                                                  -> `_TOKEN`, `_numeral_value`
      number: an optional sign directly attached, an optional currency symbol, digits with
        optional comma thousands groups and an optional decimal part, an optional %
                                                                  -> `_NUMBER_LEAD`, "%"
      lead: words only; no digit, operator, LaTeX command or superscript mark; may end in
        one "=", and the name before it may carry a subscript mark -> `_lead_ok`
      tail: words only under the same bans, no "="; a mark only on a word from a text
        wrapper or on a listed unit word (`reader.unit_words`)     -> `_tail_ok`
    """
    text = _clean_content(content, opened)
    found = list(_TOKEN.finditer(text))
    if len(found) != 1:
        return None
    m = found[0]
    value = _numeral_value(text, m)
    if value is None or _NUMBER_LEAD.fullmatch(m["lead"]) is None:
        return None
    end = m.end() + (1 if text[m.end():m.end() + 1] == "%" else 0)
    lead, tail = text[:m.start()], text[end:]
    if _ALWAYS_BAD.search(lead) or _ALWAYS_BAD.search(tail):
        return None  # the same verdict `_lead_ok` or `_tail_ok` reaches, without the tokens
    if not _lead_ok(lead) or not _tail_ok(tail, reader.unit_words):
        return None
    return value


# 2. Markers -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Marker:
    """One explicit answer marker: where it starts, its kind, and the content it offers.

    `opened` lists the emphasis runs its label line opened before the label ("**" in
    "**Answer:** 18"), which the content may close. A diagnostic view (`markers`); reading
    works on `_Span`s, so it never copies the content of every marker.
    """

    position: int
    kind: str  # "label" | "gsm8k" | "box"
    content: str
    opened: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Span:
    """A marker as indexes into the normalised text: its content is text[start:end]."""

    position: int
    kind: str
    start: int
    end: int
    opened: tuple[str, ...] = ()


def _label_pattern(label: str) -> re.Pattern[str]:
    """Compile the answer-label pattern for `label` ("Answer:"): optional "Final", any case."""
    word = re.escape(label.strip().rstrip(":").strip())
    return re.compile(rf"(?:final\s+)?{word}\s*:", re.IGNORECASE)


def _is_display_delimiter(line: str) -> bool:
    """True for a line that is only a display-math delimiter: \\[ or \\] or $$."""
    return line.strip() in _DISPLAY_DELIMITERS


def _lines(text: str) -> list[tuple[int, int]]:
    """Return (start, end) of every line of `text`, split at "\\n" exactly as str.split does."""
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    return list(zip(starts, [s - 1 for s in starts[1:]] + [len(text)]))


def _bare_label_content(text: str, lines: list[tuple[int, int]], index: int) -> tuple[int, int]:
    """Return the span a bare label on line `index` takes as content: the next non-empty line
    that is not just a display-math delimiter, or an empty span when there is none. Lines are
    visited by index: copying the rest of the list per bare label was quadratic."""
    for j in range(index + 1, len(lines)):
        start, end = lines[j]
        if start == end:
            continue  # an empty line
        line = text[start:end]
        if line.strip() and not _is_display_delimiter(line):
            return start, end
    return len(text), len(text)


def _line_span(text: str, lines: list[tuple[int, int]], index: int, label: re.Pattern[str],
               gsm8k: bool) -> _Span | None:
    """Return the label or GSM8K marker that line `index` holds, or None."""
    start, end = lines[index]
    line = text[start:end]
    head = line.lstrip(_LEADING_MARKS)
    if gsm8k and head.startswith(_GSM8K_MARKER):
        rest = start + len(line) - len(head) + len(_GSM8K_MARKER)
        if canonical(text[rest:end]) is not None:
            return _Span(start, "gsm8k", rest, end)
    head = line.lstrip(_LEADING_MARKS_AND_HASH)
    m = label.match(head)
    if m is None:
        return None
    lead = len(line) - len(head)
    content = start + lead + m.end()
    if not text[content:end].strip(_BARE):
        return _Span(start, "label", *_bare_label_content(text, lines, index))
    return _Span(start, "label", content, end, tuple(_LEADING_EMPHASIS.findall(line[:lead])))


def _spans(text: str, label: str, line_markers: tuple[str, ...]) -> list[_Span]:
    """Return every explicit answer marker in already-normalised `text` as a span, in text order.

    Each box's end comes from one brace map: scanning from every "\\boxed{" was quadratic.
    """
    pattern = _label_pattern(label)
    gsm8k = _GSM8K_MARKER in line_markers
    lines = _lines(text)
    found = [sp for index, (start, end) in enumerate(lines)
             if (text.find(":", start, end) >= 0 or text.find("#", start, end) >= 0)  # else no marker
             and (sp := _line_span(text, lines, index, pattern, gsm8k))]
    boxes = list(_BOX.finditer(text))
    closes = latex.closing_braces(text) if boxes else {}
    for m in boxes:
        found.append(_Span(m.start(), "box", m.end(), closes.get(m.end() - 1, len(text))))
    return sorted(found, key=lambda sp: sp.position)


def markers(text: str, label: str, line_markers: tuple[str, ...] = ()) -> list[Marker]:
    """Return every explicit answer marker in already-normalised `text`, in text order.

    `label` is the answer label ("Answer:"); "####" in `line_markers` turns on the GSM8K
    marker. Boxes are always markers. A diagnostic: it copies every marker's content, which
    for thousands of nested boxes is large; `read_lenient` reads only the last one.
    """
    return [Marker(sp.position, sp.kind, text[sp.start:sp.end], sp.opened)
            for sp in _spans(text, label, line_markers)]


# 5-6. Reading -----------------------------------------------------------------------------


def read_lenient(
    text: str,
    label: str,
    *,
    line_markers: tuple[str, ...] = (),
    fallback: bool = True,
    reader: ReaderConfig = DEFAULT_READER,
) -> tuple[str | None, str]:
    """Return (canonical number or None, how) under the lenient rule: a diagnostic, never a reward.

    how is "answer_line" (the last marker's content matches the grammar), "bad_answer_line"
    (it does not; never rescued), "last_number" (no marker at all, fallback on, and the
    last numeral of the completion is plain) or "none" (including when that last numeral
    is compound: the fallback never steps back to an earlier number).
    Truncation is the caller's business: it decides whether a truncated completion is read.

    It over-credits in the known ways the module docstring lists, which is why the reward is
    always `strict.read_strict`.
    """
    text = normalize(text)
    found = _spans(text, label, line_markers)
    if found:
        last = found[-1]
        value = answer_grammar(text[last.start:last.end], reader, opened=last.opened)
        return (value, HOW_ANSWER_LINE) if value is not None else (None, HOW_BAD_ANSWER_LINE)
    if fallback:
        found = numerals(text)
        if found and found[-1] is not None:  # the last numeral, never an earlier one
            return found[-1], HOW_LAST_NUMBER
    return None, HOW_NONE


def same_number(a: str, b: str) -> bool:
    """Return True when two number strings denote the same exact value.

    Both are canonicalised first, so "18.00" equals "18" and "$1,000" equals "1000". A
    string that is not exactly one plain number is never equal to anything.
    """
    ca, cb = canonical(a), canonical(b)
    return ca is not None and ca == cb
