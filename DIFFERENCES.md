# The Qwen run's code and this tree

This snapshot is one code tree for both fine-tunes, copied from the commits the K2 Horizon 3.7B run used
(`SOURCES.md`). The Qwen 3.8 27B run trained and was measured with earlier commits of all three packages. What the
later commits add:

| package | Qwen run's commit | this tree's commit | what the later commits add |
|---|---|---|---|
| `ludus_sft` | `80c6d5fe62b2e0824cf3b225ff84aea65e644661` | `1cdf73c287b28a5b9af7a7d985ab061507b2e8cf` | validation also checks the code files of a model that runs its own code: its whole accepted `auto_map` and each pinned file's sha256 in the model's folder, before the tokenizer loads (`model_check.py`, `check_remote_code`) |
| `ludus_core` | `f2e5feb82924efa5a7d71ace971e85d85786a890` | `ed3326b32fe53d59f851a456d47fcdc380e3f824` | the `k2_nothink` chat format (`chat.py`, `policy.py`); loading a model's own code files only at pinned sha256 digests, checked at the model's folder and again right before transformers imports each file (`remote_code.py`, new; `config.py`, `hub.py`, `stage.py`, `runs.py`, `adapter.py`); model and tokenizer loads pass `trust_remote_code=False` explicitly, and a model's `config.json` type is checked before it loads |
| `ludus_rl` | `4c5f7b5db21c53ce386a5e059dfb10eda9f67018` | `b137b1c1b3eca488e74ceb704c62316f5aa96cdc` | the evaluator passes those pins when it loads a pinned model or an adapter's pinned base, and refuses such a model without them; weight loads pass `trust_remote_code=False` explicitly, and the evaluator's plan reads every model's `config.json` type (`eval/run.py`, `sources.py`, `model_metadata.py`, `train.py`) |

Changed lines: `ludus_core` 653 added and 14 removed in 8 files; `ludus_rl` 68 added and 5 removed in 4 files;
`ludus_sft` 19 added and 1 removed in 1 file. Most additions are reached only for a model whose configuration sets
`trust_remote_code` (K2) or that is in the `k2_nothink` format. On every path, for every model, two things changed:
model and tokenizer loads pass `trust_remote_code=False` explicitly, and the model's `config.json` type is checked
against the accepted remote-code types before it loads. For a model with no code of its own (Qwen), the same model and
tokenizer load, validation's code-file check does nothing (the type is not one that runs its own code), and the check
at the import point is never set up (it wraps only a load of pinned code).

What `check/run_all.py` proves for Qwen under this tree (it runs the snapshot's code only):

* the data: every one of the 27,121 kept rows has the same token ids, loss mask, length and split as the data the Qwen
  run trained on, and every count of the data build is the same (`encodings`);
* the resolved recipe, the trainer's arguments and the LoRA configuration equal those of the Qwen run's code and
  configuration, apart from the intended differences listed in `check/reference/origin_qwen.json` (`config`), and the
  run's final `adapter_config.json` agrees;
* the LoRA target modules are the 256 the run recorded (`targets`);
* the measurement's tasks are the public test tasks, row for row, and saved replies score the same (`tasks`,
  `rescore`).

What it cannot prove on a CPU: that training on a GPU computes the same steps. For that, the Qwen run's first 30
training steps were replayed on the card the run used, with this repository as first published (`ludus_core`
`735a2459`, `ludus_sft` `80c6d5fe`, `ludus_rl` `a967c72c`); the logged losses matched to within 0.007 percent
(`evidence/qwen_gpu_replay.json`). The commits added since change nothing a Qwen run computes (above).

The K2 run's own record names the `ludus_core` and `ludus_sft` commits in `SOURCES.md`, both with no uncommitted
change; this tree was updated to them, and the check was run again and passed.
