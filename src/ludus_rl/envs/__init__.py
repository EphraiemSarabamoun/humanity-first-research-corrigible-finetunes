"""RL environments: what a task is, how a completion is scored, and the environments themselves.

Read in this order: `base.py` (Task, Score, the Env protocol), `strict.py` (the strict
answer reader: the reward), `answers.py` (the lenient diagnostic reader, and the one home of
the canonical number form and its comparison), `scoring.py` (the one scoring path that runs
both readers), `latex.py` (brace matching for the lenient reader), `fingerprint.py` (content
hashes for leak checks), `gsm8k.py` (the first real environment), `rgym.py` (procedurally
generated tasks), `toy.py` (the RL sign-test environment), `registry.py` (name ->
environment). None of these modules imports torch.
"""
