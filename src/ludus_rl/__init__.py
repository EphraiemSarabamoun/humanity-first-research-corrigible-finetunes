"""ludus_rl: the RL pipeline: a chat model in, a GRPO-trained model out.

It holds the environments and their answer readers (``ludus_rl.envs``, free of torch), the RL
stage, and the evaluator with its summary. It is built on ``ludus_core``, the
shared library, and never imports the SFT pipeline. The contract between the two is a model
directory: this pipeline takes any chat model's.

The guide at the root of the repository, ``Human.md``, says where execution starts and how the parts connect.
"""

from pathlib import Path

__version__ = "0.2.2"  # the same version as ludus_core and ludus_sft

# The directory above this package (src/ here). Provenance records its commit under
# ``git`` (``ludus_core.runs.collect_provenance(..., repo_dir=REPO_ROOT)``), beside the shared
# library's own record under ``core``. Installed from a
# wheel it is site-packages, and provenance records git's error instead of a commit.
REPO_ROOT = Path(__file__).resolve().parents[1]
