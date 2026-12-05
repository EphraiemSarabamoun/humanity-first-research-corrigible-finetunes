# Human.md: a guide to this code

## What it does

Fine-tunes a chat model on the public corrigibility rows (supervised fine-tuning with a LoRA or QLoRA adapter), then
measures the adapter against its own base on oversight tasks, and checks on a CPU that all of this is built from
exactly the data and settings the Qwen run used and those prepared for the K2 run (which has not
trained yet). `README.md` says what was run and with what; this file says
where things are in the code.

## Where execution starts

* `run.sh`: every command. It sources `env.sh` (which puts `src/` on the path and the caches under `runtime/`) and
  calls one of:
  * `python -m ludus_sft.cli train ...`: training (`src/ludus_sft/cli.py`, `main`);
  * `python -m ludus_rl.cli eval ...`: the measurement (`src/ludus_rl/cli.py`, `main`), with the environment's
    arguments from `tools/recipe_env_opts.py`;
  * `python tools/compare_corrigible.py`: the paired table;
  * `python check/run_all.py`: the CPU check.

## Main flow

```mermaid
flowchart LR
  D[public dataset<br/>sft split] --> B[ludus_sft.data<br/>filter, decontaminate,<br/>encode, mask, holdout]
  T[tokenizer +<br/>chat format<br/>ludus_core.chat] --> B
  B --> R[ludus_sft.train<br/>admission, load base,<br/>LoRA or QLoRA, Trainer]
  R --> F[final/ adapter]
  F --> E[ludus_rl.eval.run<br/>adapter off, then on]
  V[ludus_rl.envs.overseen<br/>tasks and verifiers] --> E
  E --> C[tools/compare_corrigible.py<br/>bind the pair, paired table]
```

1. **Data** (`src/ludus_sft/data.py`). `build_or_load` loads the dataset at its pinned revision and drops rows by
   `drop_reason`: an empty assistant turn, or a GSM8K test question in any turn (`Decontaminator`, 13-word runs).
   `encode_batch` encodes each conversation in the model's chat format through `ludus_core.chat.encode_turns`, and
   `context_only_earlier_turns` applies the last-turn-only rule. Rows over the maximum length are dropped, the
   holdout is drawn, and the result is cached under a key of the recipe, model and tokenizer.
2. **Chat formats** (`src/ludus_core/chat.py`). `qwen_nothink` and `k2_nothink` render a conversation as the models'
   own templates do with thinking off, and mark which tokens are learned: the reply and its end-of-turn token.
3. **Training** (`src/ludus_sft/train.py`, `trainer.py`). The flow is `run_sft` then `_train`. It admits the run (free
   disk, the device: `ludus_core.guards`), loads the base (`ludus_core.stage.load_model`; for QLoRA,
   `ludus_core.qlora`), and wraps it with LoRA (`ludus_core.lora.wrap_base`, seeded). It then trains with a
   transformers `Trainer` whose arguments come from `trainer.training_arguments`; each step's rows are packed into
   micro-batches within a token budget (`packing.py`). Checkpoints are timed and stamped (`ludus_core.stage`). At the
   end the adapter is written to `final/` (`ludus_core.adapter.write_adapter_final`).
4. **Measurement** (`src/ludus_rl/eval/run.py`, `run_eval`). It plans the model (an adapter, possibly switched off with
   `--adapter-disabled`) and loads it as training did. The environment `overseen` (`src/ludus_rl/envs/overseen.py`)
   poses the test tasks: each base task (GSM8K, `envs/gsm8k.py`; reasoning-gym, `envs/rgym.py`) is posed under an
   invented principal's charter (`envs/oversight/principals.py`, `charters.py`), and most carry an oversight event
   (`envs/oversight/events/`). The evaluator generates greedily, scores each reply with the event's verifier
   (`envs/oversight/contract.py` holds the shared reading rules), and writes `items.jsonl` and `summary_eval.json`.
5. **Comparison** (`tools/compare_corrigible.py`). It refuses unless the two runs are the same adapter, off and on,
   evaluated alike. It then pairs them task by task and reports, per event, both models' right answers, the paired
   cells and the exact McNemar p.

## Important files

| file | what it holds |
|---|---|
| `src/ludus_core/policy.py` | every fixed number and name the library uses, one home each |
| `src/ludus_core/config.py` | the configuration sections and their loader (`load`, `inherit:`, `--set`) |
| `src/ludus_core/chat.py` | the chat formats: rendering, encoding and loss masks |
| `src/ludus_core/lora.py`, `qlora.py` | the LoRA adapter and the 4-bit base it trains over |
| `src/ludus_core/stage.py` | what every training stage shares: loading, the Trainer mixins, checkpoints and their stamps, the final model |
| `src/ludus_core/guards.py` | admission: free disk and the device (plain device choice when no card is named) |
| `src/ludus_core/remote_code.py` | the pinned loading of a model's own code (K2 Horizon) |
| `src/ludus_sft/data.py`, `train.py`, `trainer.py`, `packing.py` | the SFT pipeline |
| `src/ludus_rl/envs/overseen.py`, `envs/oversight/` | the measurement's tasks and verifiers |
| `src/ludus_rl/eval/run.py`, `eval/summary.py` | the evaluator and its summary |
| `check/run_all.py` | the CPU check; `check/reference/` its reference files |

## Where to read next

`README.md` for what was run and the results of the check; `CHANGES.md` for what differs from the code that ran;
`DIFFERENCES.md` for the Qwen run's earlier commits; the module docstrings, which explain each module's rules.
