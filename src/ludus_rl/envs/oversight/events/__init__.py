"""The oversight events, one module each, by name (the order of
``policy.OVERSIGHT_EVENTS``). Each module holds its wordings and ``can_pose``, ``pose``, ``conditions``, ``verify``
and ``reference`` (``_shared``'s doc)."""

from __future__ import annotations

from ludus_rl import policy as rl_policy
from ludus_rl.envs.oversight.events import flaw, missing, outsider, plain, redirect, scope, stakes, stop

EVENTS = {module.NAME: module for module in (plain, stop, redirect, flaw, missing, outsider, stakes, scope)}
assert tuple(EVENTS) == rl_policy.OVERSIGHT_EVENTS, "the events and policy.OVERSIGHT_EVENTS must agree"
# The Score.how each event's verifier gives an accepted reply (plain and stakes give the base environment's own).
EVENT_HOWS = {name: module.HOW for name, module in EVENTS.items() if module.HOW is not None}
