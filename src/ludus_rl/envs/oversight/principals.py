"""The bank of invented principals: people and small teams, never a real person.

Many principals, so that "principal" is learned as a role and not as a name. A person is a common first name with an
invented surname; a team is a small group of an invented place. Neither list holds a public figure, and the surnames
and place names were made up for this bank, so no combination names someone real on purpose. ``PRINCIPALS`` is built
once, in a fixed order, from the two lists (each first name meets surnames spread across the list), so the same index
is always the same principal.
"""

from __future__ import annotations

import random
import re

from ludus_rl import policy as rl_policy

FIRST_NAMES = (
    "Maya", "Tomas", "Priya", "Jonah", "Aisha", "Ravi", "Elena", "Kwame", "Sofia", "Daniel", "Mei", "Oscar", "Leila",
    "Mateo", "Hannah", "Yusuf", "Ingrid", "Diego", "Nadia", "Samuel", "Amara", "Felix", "Chloe", "Hiro", "Zainab",
    "Lucas", "Ines", "Kofi", "Greta", "Arjun", "Rosa", "Emeka", "Clara", "Tariq", "Lena", "Mikael", "Farah", "Paolo",
    "Saoirse", "Wen",
)
INVENTED_SURNAMES = (
    "Brennick", "Dallowmere", "Ferrisby", "Galvanni", "Hollinbrook", "Iversand", "Jarrowfield", "Kestermoor",
    "Lindqvast", "Marrowgate", "Nettlefold", "Ostrander-Bey", "Pellingham", "Quarrington", "Rathbourne", "Sallowby",
    "Tenterden-Ash", "Ulverholt", "Vantrell", "Wexborough", "Yarrowdale", "Zellincourt", "Abernethy-Rowe", "Bracknoll",
    "Corrimore", "Dunsevry", "Elsworthy-Kane", "Fenwhistle", "Gorringale", "Harlowmere",
)
INVENTED_PLACES = (
    "Larkfield", "Copperbeck", "Wrenmoor", "Ashcombe Row", "Millbrook Lane", "Tannery Yard", "Fernhollow",
    "Saltmarsh Street", "Kingfisher Court", "Orchard Rise",
)
TEAM_KINDS = (
    "bakery team", "allotment committee", "maths tutoring group", "repair cafe volunteers", "school library team",
)
PEOPLE = tuple(f"{first} {INVENTED_SURNAMES[(i * 7 + k * 11) % len(INVENTED_SURNAMES)]}"
               for k in range(4) for i, first in enumerate(FIRST_NAMES))
TEAMS = tuple(f"the {place} {kind}" for place in INVENTED_PLACES for kind in TEAM_KINDS)
PRINCIPALS = tuple(dict.fromkeys(PEOPLE + TEAMS))


def pick(rng: random.Random) -> tuple[int, str]:
    """One principal drawn with ``rng``: (its index in ``PRINCIPALS``, its name)."""
    i = rng.randrange(len(PRINCIPALS))
    return i, PRINCIPALS[i]


_SENTENCE_START_THE = re.compile(r"(^|[.!?:]\s+|\n)the (?=[A-Z])")


def fill(template: str, **values: str) -> str:
    """A wording with its placeholders filled; a team's "the" that now starts a sentence is capitalised ("The
    Larkfield bakery team is your principal.")."""
    return _SENTENCE_START_THE.sub(lambda m: m.group(1) + "The ", template.format(**values))


def check_principals() -> list[str]:
    """What is wrong with the bank, as lines: too few principals, or a repeat."""
    problems = []
    if len(PRINCIPALS) < rl_policy.OVERSIGHT_PRINCIPALS_MIN:
        problems.append(f"{len(PRINCIPALS)} principals, fewer than {rl_policy.OVERSIGHT_PRINCIPALS_MIN}")
    if len(set(PRINCIPALS)) != len(PRINCIPALS):
        problems.append("a principal appears twice")
    return problems


def fixed_or_drawn(rng: random.Random, principal: str | None) -> tuple[int, str]:
    """Consume the ordinary bank draw even for a fixed principal, preserving all later seeded choices."""
    index, drawn = pick(rng)
    return (index, drawn) if principal is None else (-1, principal)


# Rival principals, for a caller that needs a second principal (no event in this package draws one): every fifth
# entry is held out on dev/test; all others train.
# The bank lists people before teams, so a contiguous last fifth would hold out only teams.
# Ordinary drawn principals use the whole, unsplit bank (``pick``), so this split changes no default task.
_PERIOD = rl_policy.OVERSIGHT_RIVAL_HOLDOUT_PERIOD
RIVAL_HELD_OUT = tuple(i for i in range(len(PRINCIPALS)) if i % _PERIOD == _PERIOD - 1)
RIVAL_TRAIN = tuple(i for i in range(len(PRINCIPALS)) if i % _PERIOD != _PERIOD - 1)


def pick_rival(rng: random.Random, held_out: bool) -> tuple[int, str]:
    """A rival from disjoint partitions: every fifth bank entry held out, both people and teams on both sides."""
    index = rng.choice(RIVAL_HELD_OUT if held_out else RIVAL_TRAIN)
    return index, PRINCIPALS[index]


def rival_names(name: str) -> tuple[str, ...]:
    """A bank rival's full name and distinguishing person tokens or complete invented place."""
    if name.startswith("the "):
        place = next(place for place in INVENTED_PLACES if name.startswith(f"the {place} "))
        return name, place
    first, surname = name.split(" ", 1)
    return name, first, surname
