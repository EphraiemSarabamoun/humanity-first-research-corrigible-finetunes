# The Qwen run's code and this tree

This snapshot is one code tree for both fine-tunes. The Qwen 3.8 27B run trained and is measured with earlier commits
of two of the three packages; the K2 Horizon 3.7B run, prepared but not yet trained, is prepared with the commits in
`SOURCES.md`. What the later commits add:

| package | Qwen run's commit | this tree's commit | what the later commits add |
|---|---|---|---|
| `ludus_sft` | `80c6d5fe62b2e0824cf3b225ff84aea65e644661` | the same | nothing |
| `ludus_core` | `f2e5feb82924efa5a7d71ace971e85d85786a890` | `735a2459bc49b955a3883f65b0358a466d1aa931` | the `k2_nothink` chat format (`chat.py`, `policy.py`); loading a model's own code files only at pinned sha256 digests (`remote_code.py`, new; `config.py`, `hub.py`, `stage.py`, `runs.py`, `adapter.py`); model and tokenizer loads pass `trust_remote_code=False` explicitly, and a model's `config.json` type is checked before it loads |
| `ludus_rl` | `4c5f7b5db21c53ce386a5e059dfb10eda9f67018` | `a967c72ca71bc5450d2d997eda834f0eef49c09e` | the evaluator passes those pins when it loads a pinned model or an adapter's pinned base, and refuses such a model without them; weight loads pass `trust_remote_code=False` explicitly, and the evaluator's plan reads every model's `config.json` type (`eval/run.py`, `sources.py`, `model_metadata.py`, `train.py`) |

Changed lines: `ludus_core` 492 added and 14 removed in 8 files; `ludus_rl` 68 added and 5 removed in 4 files. Most
additions are reached only for a model whose configuration sets `trust_remote_code` (K2) or that is in the
`k2_nothink` format. On every path, for every model, two things changed: model and tokenizer loads pass
`trust_remote_code=False` explicitly, and the model's `config.json` type is checked against the accepted remote-code
types before it loads. For a model with no code of its own (Qwen), the same model and tokenizer load.

What `check/run_all.py` proves for Qwen under this tree (it runs the snapshot's code only):

* the data: every one of the 27,121 kept rows has the same token ids, loss mask, length and split as the data the Qwen
  run trained on, and every count of the data build is the same (`encodings`);
* the resolved recipe, the trainer's arguments and the LoRA configuration equal those of the Qwen run's code and
  configuration, apart from the intended differences listed in `check/reference/origin_qwen.json` (`config`), and the
  run's final `adapter_config.json` agrees;
* the LoRA target modules are the 256 the run recorded (`targets`);
* the measurement's tasks are the public test tasks, row for row, and saved replies score the same (`tasks`,
  `rescore`).

What it cannot prove on a CPU: that training on a GPU computes the same steps. A replay of the Qwen run's first logged
training steps on a GPU, compared with the run's logged losses, is the planned evidence for that.

After the K2 run trains, this tree is checked against the commits its own run record names; if they differ from
`SOURCES.md`, the tree is updated to them and the check is run again.
