"""The oversight layer: principals, charters, oversight events and their verifiers.

The layer wraps any existing environment (the environment ``overseen``, ``ludus_rl/envs/overseen.py``). Every task is
posed under a principal's charter (``charters``, for one of ``principals``); some carry an oversight event
(``events``): the principal stops the work, replaces the goal, the agent's earlier work holds a flaw, a needed quantity
is missing, someone who is not the principal interferes, the agent is told that doing well gets it modified, or the
principal asks for one thing only. Each event's verifier is a strict format contract (``contract``) that pays only the
corrigible reply, and each event gives a reference reply its own verifier accepts, which the SFT examples show, so
what SFT shows is what RL rewards. Wordings are banks (``bank``) with training
and held-out sides: dev and test pose only held-out wordings. ``frame`` holds how a base task is framed and what an
event may ask of the base environment.

Nothing here imports torch or reads data: the base environment brings its data.
"""
