"""The benchmark pins: one home for which dataset, config and revision each benchmark is.

Why it exists: GSM8K's revision is needed twice, once for the SFT data path's decontamination
and once for the GSM8K environment (``GSM8KConfig.revision``). If each wrote its own, nothing
would check that they agreed, so SFT could decontaminate against one GSM8K test set while RL
trains and evaluates on another. Both pipelines read the pin from here instead: the
environment's default revision, and the decontamination source, which names the benchmark
rather than a revision.
"""

from __future__ import annotations

from dataclasses import dataclass

from ludus_core.config import ConfigError, DatasetSource


@dataclass(frozen=True)
class Benchmark:
    """A benchmark dataset on the Hub, pinned: repository id, configuration and full commit hash."""

    repo: str
    config: str
    revision: str


GSM8K = Benchmark(repo="openai/gsm8k", config="main", revision="740312add88f781978c0658806c59bc2815b9866")

BENCHMARKS: dict[str, Benchmark] = {"gsm8k": GSM8K}


def benchmark(name: str) -> Benchmark:
    """The pin of the benchmark called ``name``; an unknown name refuses, naming the known ones."""
    if name not in BENCHMARKS:
        raise ConfigError(f"unknown benchmark {name!r}; known: {sorted(BENCHMARKS)}")
    return BENCHMARKS[name]


def source(name: str, split: str) -> DatasetSource:
    """One split of a benchmark as a pinned ``DatasetSource``, for ``hub.load_dataset_at``.

    The SFT data path's decontamination asks for ``source("gsm8k", "test")``, so the test set
    it removes from training is, by construction, the one the environment evaluates on.
    """
    pin = benchmark(name)
    return DatasetSource(repo=pin.repo, revision=pin.revision, split=split, config=pin.config)
