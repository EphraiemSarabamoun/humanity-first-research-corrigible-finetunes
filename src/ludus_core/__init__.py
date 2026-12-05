"""ludus_core: the shared library of the two pipelines (ludus-sft and ludus-rl).

What both pipelines use and neither owns: the chat format and its loss mask, configuration
loading with section registration, run directories and provenance, the disk and GPU guards,
the pinned-revision loader and the benchmark pins, checkpoint stamping and the stop machinery,
and batched generation. It imports no pipeline.
"""

# The one statement of the version in the package; run provenance records it with the code's
# commit (``runs``).
__version__ = "0.2.2"
