"""Evaluation: generate completions for a checkpoint, score them, and summarize the scores.

`summary.py`, the scoring summary of every environment, is the pure scoring half (no torch): records per item and
a summary with a Wilson interval. `run.py` evaluates a model and `passk.py` adds pass@k. Batched generation is the
shared library's (`ludus_core.generate`); the held-out loss is the SFT pipeline's.
"""
