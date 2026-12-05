"""The one home of LaTeX brace matching, used by the lenient answer reader.

The lenient reader needs to know where a "{" closes (the end of a \\boxed{...}, of a \\text{...},
of a fraction's argument). The strict reader does not: a bare box is not one of its
markers, and a box inside a label line is matched on that line alone. Scanning forward from
each "{" separately is quadratic on a completion that opens thousands of them, so every
brace is matched in one pass instead.
"""

from __future__ import annotations

import re

# A backslash makes the next character literal, so "\{" and "\}" are text, not braces.
_BRACE_OR_ESCAPE = re.compile(r"\\.|[{}]", re.DOTALL)


def closing_braces(text: str) -> dict[int, int]:
    """Map the index of each "{" in `text` to the index of the "}" that closes it.

    One left-to-right pass with a stack, so the whole map costs time linear in the text. A
    "{" that is never closed is absent from the map; a "}" that closes nothing is ignored.
    """
    closes: dict[int, int] = {}
    stack: list[int] = []
    for m in _BRACE_OR_ESCAPE.finditer(text):
        if m.group() == "{":
            stack.append(m.start())
        elif m.group() == "}" and stack:
            closes[stack.pop()] = m.start()
    return closes
