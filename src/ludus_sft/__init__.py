"""ludus_sft: the SFT pipeline (the ludus-sft command). A base model in, a chat model out.

Built on the shared library ``ludus_core``.
"""

from pathlib import Path

__version__ = "0.2.2"

# The directory above the package (``src/`` in this snapshot). Provenance reads the pipeline's own commit from it
# (a run records the pipeline's commit and the library's),
# and the tokenised data cache defaults to data_cache/ beneath it.
REPO_ROOT = Path(__file__).resolve().parents[1]
