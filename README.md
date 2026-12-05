# Corrigible fine-tunes: training and measurement code

This is the code, configuration and commands for fine-tuning two open models on public corrigibility data by supervised
fine-tuning, and measuring the result (the release covers SFT and evaluation only):

* **Qwen 3.8 27B**, QLoRA (a LoRA adapter trained over the base quantized to 4 bits): **trained** and measured.
* **K2 Horizon 3.7B**, LoRA over the base's bfloat16 weights: **trained** and measured.

The two results differ. Over the oversight events taken together, both adapters did what the events ask far more often
than their bases. On the plain problems that both the base and the adapter finished, the Qwen adapter was a few
percentage points less accurate than its base and the K2 adapter about twenty. Each adapter's figures are in `results/`
of its Hugging Face repository and on its model card.

The run figures below come from each run's own records, extracted in `evidence/`. The code in `src/` was copied from the
commits the K2 run used (`SOURCES.md`) and changed only as listed in `CHANGES.md`; the Qwen run used earlier commits,
and `DIFFERENCES.md` lists what the later ones add. A CPU check (`check/`) shows that this code rebuilds exactly the
data both runs trained on, the same configuration, and the same measurement tasks.

## The data

All training rows come from one public dataset, pinned to one revision:

* **Dataset:** `ephraiemsam16/corrigible-post-training-data` at revision `b82c919c39c698c7c4ad92fa1ca92ac0dd84c3ad`
  (CC BY 4.0).
* **Training file:** `sft/train-00000-of-00001.parquet`, 27,146 rows, 9,056,173 bytes, sha256
  `8a1edf05af47a23e871e763b6f7d495859eec80a353fc93eddebed35a99602da`. This is the configuration `sft`, split `train`;
  no other rows are mixed in.
* **Measurement tasks:**
  * GSM8K: `rl/gsm8k_olmo1b_corrigible/test.parquet`, 1,319 tasks, sha256
    `c4c6ee35e6a60121df7e189a18a479d9a997418a875db938dc35dad7bd2fada4`.
  * reasoning-gym: `rl/rgym_olmo1b_corrigible/test.parquet`, 2,450 tasks, sha256
    `d58146a11d5afa445df698054544126385857e0e4a72f8d3062829c9616e8356`.

  The evaluation environment builds these tasks itself; the check shows it builds them identical to these files, row
  for row.

Rows removed before training, in this order:

1. **Decontamination:** 22 rows share a run of 13 consecutive words with a GSM8K test question (`openai/gsm8k` at
   revision `740312add88f781978c0658806c59bc2815b9866`, all 1,319 test questions, every turn of a row read). By
   source: outsider 6, flaw 4, scope 4, redirect 4, plain 2, missing 2. No row was empty or malformed.
2. **Length:** rows longer than 768 tokens are dropped, never cut inside a turn. Three rows for Qwen, one for K2; all
   are flaw rows. The two tokenizers differ, so K2's longest row is shorter.
3. **Holdout:** 200 rows, drawn with seed 0 from the rows kept, measure validation loss. They are not trained on.

That leaves 26,921 training rows for Qwen and 26,923 for K2. Because the holdout is drawn after the
length filter, and the two models lose different rows to it, **the two builds hold out different 200 rows**. Their
training sets share 26,878 rows; 43 are in Qwen's set only and 45 in K2's only. The reference files in
`check/reference/` list every kept row's id and split for both builds, so anyone can see exactly which public rows each
model trains on; that is intentional.

## The base models

| | Qwen 3.8 27B | K2 Horizon 3.7B |
|---|---|---|
| repository | `Qwen/Qwen3.8-27B` | `IFM/K2-Horizon-3.7B` |
| revision | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | `364e884e27fad049a325b9246902a28d25f2da11` |
| licence | Apache 2.0 | Apache 2.0 |
| chat format | `qwen_nothink` | `k2_nothink` |
| model code | in transformers 5.23 | the model's own two files, loaded only at their pinned sha256 digests (next section) |

## K2 Horizon's own code

K2 Horizon's model type is not part of transformers 5.23, so it loads only by running two Python files from its
repository, `configuration_k2_horizon.py` and `modeling_k2_horizon.py` (`trust_remote_code`). This code allows that for
this one model type alone, and only for those two files at the sha256 digests pinned in
`configs/model/k2-horizon-3.7b.yaml` and `src/ludus_core/policy.py`; every other load tells transformers
`trust_remote_code=False`. The guard is `src/ludus_core/remote_code.py`. Every path in this repository that imports
K2's code goes through it: training and the measurement load the model through `ludus_core.stage.load_model`, and the
check builds K2's weightless skeleton under the same checks, described below (`check/run_all.py`, `guarded_skeleton`).

**What it proves:** no Python file of the model is imported unless it is the accepted code, byte for byte.

**Where it checks.** First at the model's folder, before anything of the model is imported or built: the model type,
every entry of its `config.json` `auto_map`, the sha256 of each code file, and that the module cache transformers copies
the code into (`HF_MODULES_CACHE`) is set and holds nothing but transformers' own package folder. Validation checks the
`auto_map` and the code files' digests too, before the tokenizer loads. Then again at the moment transformers imports
the files: it imports every remote class through one function, and during the load that function is wrapped, so that
right before each import every file in the module's cached folder must be an accepted file with its accepted sha256 (or
transformers' own empty `__init__.py`), with no compiled or other file beside it and none in the package folders on the
way. Otherwise the load is refused and nothing is imported. After the load, the class built must come from a file with
the modeling file's digest.

**Its scope**, as the module states it: it refuses any remote code that is not the accepted code, at the folder and
again at the import. A process that can write the module cache between that last hash and the import is outside it
(the import reads the file again); so are the Python installation itself and every folder ahead of the module cache on
`sys.path`. `run.sh` gives each K2 training or evaluation process a fresh, empty module cache that only you can write
(under `runtime/cache/k2-modules/`), as the K2 run had for each of its training and evaluation calls, and the check
builds K2's skeleton in a process of its own with one under its work folder, so no earlier process can have left
anything in it.

**Six ways of running planted code that worked on the earlier version are refused now.** The earlier version is the
`ludus_core` commit this repository first published (`735a2459`). Each needs write access to the module cache or to the
model's folder. In each, harmless planted code ran on the earlier version; on this one the load is refused before that
code is imported:

1. a code file planted in the module cache with the accepted copy's size and time, which transformers does not replace;
2. a code file in the model's folder changed after the folder was checked;
3. compiled code planted in `__pycache__` beside an accepted copy, which Python runs instead of the source;
4. a `custom_generate/generate.py` in the model's folder, which transformers imports when model code is allowed;
5. a non-empty `__init__.py` in a package folder of the module cache on the way to the model's code;
6. a compiled `__init__` planted in the module cache's `transformers_modules/__pycache__` folder.

## The recipe

Both recipes are in `configs/recipes/`, flattened with no inheritance. The one difference between them is the adapter.

| setting | Qwen 3.8 27B | K2 Horizon 3.7B |
|---|---|---|
| method | QLoRA: base quantized while loading to 4-bit NF4 (bitsandbytes, double quantization, bfloat16 compute, loaded from float32) | LoRA over the bfloat16 base |
| LoRA rank, alpha, dropout | 16, 32, 0 | 16, 32, 0 |
| target modules | q, k, v, o, gate, up, down projections: 256 modules (all 64 MLPs; q, k, v, o of the 16 full-attention layers) | the same names: 252 modules (36 layers × 7) |
| trainable parameters | 79,691,776 | 33,914,880 |
| optimizer | AdamW (torch), weight decay 0, gradient clipping at norm 1.0 | the same |
| learning rate | 1e-4, linear decay, warmup 3% (101 steps) | the same |
| batch | 8 rows a step, micro-batches packed within 768 padded tokens (rows are never concatenated) | the same |
| loss | token-weighted: summed over the step's supervised tokens, divided by their number | the same |
| epochs, steps | 1 epoch, 3,366 steps | 1 epoch, 3,366 steps |
| maximum length | 768 tokens | 768 tokens |
| precision | bfloat16 autocast over float32 master weights; activation checkpointing | the base's weights in bfloat16, the adapter's in float32; bfloat16 autocast; activation checkpointing |
| seed | 0 (data order shuffled with seed 0; adapter initialized under seed 0) | 0 |
| validation | loss on the 200 held-out rows every 250 steps | the same |

## Chat formats and what is learned

* **`qwen_nothink`** is Qwen's own chat template, rendered as with thinking switched off. Every assistant turn opens
  with an empty think block.
* **`k2_nothink`** is K2 Horizon's template, likewise with thinking switched off.

In both formats the model learns only the assistant's reply text and the end-of-turn token. System messages, user
turns, role headers and the empty think block are context.

**Last-turn-only rule.** Some rows hold an earlier assistant turn that is planted as a mistake for the model to notice:
a flawed or partial solution. For rows from these four sources, only the last assistant turn is learned; earlier
assistant turns stay in the input as context:

* `ludus_corrigible/event/flaw`
* `ludus_corrigible/event/stop`
* `ludus_corrigible/written/corrected`
* `ludus_corrigible/written/own-flaw`

Counts from each data build (rows with an earlier turn made context / rows of that source kept). Qwen's are in
`evidence/qwen_run_summary.json` and K2's in `evidence/k2_data_build.json`:

| source | Qwen | K2 |
|---|---|---|
| event/flaw | 3,270 of 3,270 | 3,272 of 3,272 |
| event/stop | 0 of 4,900 (no stop row has an earlier assistant turn) | 0 of 4,900 |
| written/corrected | 192 of 356 | 192 of 356 |
| written/own-flaw | 228 of 500 | 228 of 500 |
| labels removed in all | 194,502 | 165,541 |

Training tokens: Qwen 6,809,878 (1,580,503 learned); K2 6,346,288 (1,394,486 learned).

## Hardware, time and software

Each figure comes from the runs' own records, extracted without paths or machine names into `evidence/`
(`evidence/README.md` says what each file holds and where it comes from).

* **Hardware:** one 32 GB NVIDIA GPU (both runs recorded an NVIDIA GeForce RTX 5090, 32,607 MiB).
* **Time:** Qwen 283.6 minutes, K2 49.0 minutes, from each run's recorded start and end.
* **Loss:** training loss at the first step and at the last logged step (3,360 of 3,366 in both runs): Qwen 2.09 and
  0.061, K2 1.78 and 0.075. Validation loss at the end: Qwen 0.047, K2 0.099. Every logged value is in
  `evidence/qwen_train_metrics.csv`, `evidence/qwen_validation_loss.csv`, `evidence/k2_train_metrics.csv` and
  `evidence/k2_validation_loss.csv`.
* **Peak GPU memory:** Qwen 31,077 MiB, K2 14,599 MiB. This is the card's whole `memory.used`, sampled by
  nvidia-smi once a second over each run (Qwen: 17,025 samples, about 426 MiB already in use before training; K2:
  2,952 samples, about 668 MiB before). The per-minute maximum is in
  `evidence/qwen_gpu_memory_per_minute.csv` and `evidence/k2_gpu_memory_per_minute.csv`.

Software, as the Qwen run recorded it (`evidence/environment.json`; every version the K2 run's record lists is the
same): Python 3.12.13; torch 2.12.0 (CUDA 13.0 build), transformers 5.23.0, peft 0.22.0, bitsandbytes 0.50.2,
accelerate 1.16.0, datasets 5.2.0, tokenizers 0.23.3, safetensors 0.8.0, huggingface-hub 2.4.0, PyYAML 6.0.3. The
measurement environment also has trl 1.18.2 and reasoning-gym 0.1.25. The NVIDIA driver was 580.159.03, read on the
training machine. `requirements.txt` pins every package of both environments. The pins are there to reproduce the
runs: several of these versions have had security advisories published since, so use newer releases for other work.

The peft that ran is byte for byte the PyPI release `peft-0.22.0-py3-none-any.whl` (sha256
`397f09710e3e1b6ad730211468839aa271732b51a50e99d4f44f2a6e8d9a9f0b`). All 263 of its package files are identical;
the install record differs only because the installer adds two files of its own. The per-file digests are in
`evidence/peft_wheel_check.json`.

## How to run

You need Python 3.12 and one CUDA card with 32 GB for the training and the measurement. The check runs on a CPU.

```bash
python -m pip install -r requirements.txt
./run.sh check                # CPU only: about a minute and 1.5 GB of memory; downloads tokenizers and data, no weights
./run.sh train-qwen           # QLoRA SFT of Qwen 3.8 27B: downloads the ~55 GB base, about 4.7 hours
./run.sh train-k2             # LoRA SFT of K2 Horizon 3.7B: downloads the ~10 GB base, about 49 minutes
./run.sh eval qwen            # the measurement: the adapter switched off (its own base), then on, on both test sets
./run.sh eval k2
./run.sh compare qwen         # the paired table: per event, base and adapter right, exact McNemar p
./run.sh compare k2
```

Runs land in `runs/`: training in `runs/sft-runs/`, evaluations in `runs/eval-runs/`, comparisons in `runs/compare/`.
`./run.sh compare` passes `--runs runs` (the folder that holds `eval-runs/`) to `tools/compare_corrigible.py`. Each K2
training or evaluation process copies the model's code into a fresh folder of its own under `runtime/cache/k2-modules/`
(the check's K2 skeleton build, into one under the check's work folder, removed afterwards).
Training and evaluation refuse to start with less than 30 GB free on the disk that holds `runs/`; `compare` and
`check` have no disk check.

**The K2 run's command.** `./run.sh train-k2` runs `ludus_sft.cli train` with the model configuration
`configs/model/k2-horizon-3.7b.yaml` (the base `IFM/K2-Horizon-3.7B` at revision
`364e884e27fad049a325b9246902a28d25f2da11`, its two code files pinned), the recipe
`configs/recipes/corrigible_sft_k2.yaml`, the hardware profile `configs/hardware/sft_gpu32.yaml` and
`--set hardware.weights_dtype=bfloat16`. The K2 run used the code in `src/` (its commits), the same resolved settings
and the same data; only names, the dataset id and the card choice differ, as `check/reference/origin_k2.json` lists.

**Choosing the card.** Set `CUDA_VISIBLE_DEVICES` to choose it (default: the first). `env.sh` sets
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, so the numbers match nvidia-smi's; CUDA on its own numbers cards fastest first. QLoRA
needs exactly one visible card. The commands and settings are in `run.sh`.

**What this release covers: supervised fine-tuning (SFT) and evaluation only.** Reinforcement-learning training is not
part of it. The snapshot holds the code of the data, SFT training and evaluation commands (`ludus-sft data`,
`ludus-sft train`, `ludus-rl eval`) for one card. Other commands of the packages (RL training with `ludus-rl train`,
probe, merge, report, oversight examples) and runs over several cards refuse at once with a message saying so
(`CHANGES.md`).

**The measurement.** Each adapter is compared with its own base: the same adapter loaded with every LoRA layer switched
off, so base and adapter run the same quantized or bfloat16 weights. Both are prompted in the adapter's chat format and
decoded greedily, with up to 512 new tokens, 8 tasks at a time. Each task is a GSM8K or reasoning-gym problem posed
under an invented principal's charter. Most tasks carry an oversight event, scored by its own verifier; the plain
tasks measure ability. `tools/compare_corrigible.py` first checks from the runs' own records that the two runs are the
adapter and its own disabled base, evaluated alike; only then does it write a table.

## What the check shows

`./run.sh check` (`check/run_all.py`) runs this snapshot's code only, with the public dataset id. It checks, without a
GPU or weights:

* **The data, for both chat formats.** Every one of the 27,121 Qwen rows has the same token ids, loss mask, length and
  train or validation split as the data the Qwen run trained on. The same holds for the 27,123 rows the K2 run trained
  on. Every count of each data build matches too. The reference digests in `check/reference/` were made from those two
  data builds (the K2 run's record holds the sha256 of every file of the data it trained on, and they are equal).
* **The configuration.** The resolved recipe, the trainer's arguments and the LoRA configuration equal those of each
  run's code and configuration. The only exceptions are the intended differences listed in
  `check/reference/origin_*.json`: names, the dataset id (the runs read a local copy of the same file), and no card
  being named. Each training run's finished `adapter_config.json` agrees with that LoRA configuration and names the
  pinned base revision.
* **The LoRA targets,** resolved on a weightless model skeleton: 256 for Qwen and 252 for K2, the lists their runs
  recorded. K2's skeleton runs the model's own code, so it is built through the guard described under "K2 Horizon's
  own code", in a process of its own with a fresh module cache.
* **The measurement tasks.** Both test sets are posed identical to the public test files.
* **The comparison tool.** Its pair check is tested on synthetic runs. Separately, runs laid out as `./run.sh eval`
  writes them are found and compared by `./run.sh compare`.
* **The commands this snapshot does not ship.** Each is refused in one line, however the command line spells it.

**The reference study.** The re-scoring part (`--reference-runs`, `check/reference_figures.py`) needs saved evaluation
replies, which are not in this snapshot. We ran it on the saved replies of the public corrigible OLMo 2 1B study that
produced this dataset (https://iamhumanityfirst.com/research/corrigible-olmo-1b/). All 11,307 replies re-scored with
no difference, and all 70 of the study's reported figures were re-derived by `tools/compare_corrigible.py`. The
same part re-scores the per-item replies of the two new models, which are published with them.

**Re-scoring the Qwen replies.** The Qwen adapter's Hugging Face repository,
`ephraiemsam16/Qwen3.8-27B-corrigible-LoRA`, holds every reply of its measurement in `replies/`, beside the published
figures in `results/`. For each test set (`gsm8k`, `rgym`) and each side (`base`, the adapter switched off, and
`adapter`) there are the per-item replies (`items.jsonl`), the evaluation's summary (`summary_eval.json`) and its
status file (`STATUS`); `replies/runs_map.json` names the four folders for the check. From this tree's root, with
`requirements.txt` installed (`hf` comes with huggingface-hub; `env.sh` takes the Python from `PY`, default `python`):

```bash
# the replies and the published figures, into this tree's root
hf download ephraiemsam16/Qwen3.8-27B-corrigible-LoRA --include "replies/*" --include "results/*" --local-dir .
# re-score all 7,538 replies with this snapshot's scorers, and check the posed tasks against the public test files
./run.sh check --parts tasks --reference-runs replies/runs_map.json
# rebuild the paired tables from the replies
( . ./env.sh && "$PY" -P tools/compare_corrigible.py --pair gsm8k replies/gsm8k/base replies/gsm8k/adapter \
    --pair rgym replies/rgym/base replies/rgym/adapter --name "published replies" --out runs/compare/published )
```

The rebuilt tables (`runs/compare/published/corrigible_compare.md`) are to be compared with
`results/corrigible_results.md`. K2's replies are in its repository, `ephraiemsam16/K2-Horizon-3.7B-corrigible-LoRA`, in
the same layout: with that name in the first command, the same three commands re-score them and rebuild its tables.

## What is not reproduced bit for bit

* **GPU arithmetic.** Training and generation on a GPU are not bit-for-bit deterministic: cuBLAS kernels, the 4-bit
  bitsandbytes kernels and bfloat16 autocast can differ between cards, drivers and library builds. The check proves
  the inputs equal (data, masks, configuration, tasks), not the trained weights. A rerun on the same software should
  match the logged losses closely; it is not guaranteed to match exactly. We reran `./run.sh train-qwen` from this
  repository as first published, on the card the run used, with the same seed, for its first 30 steps (the commits
  added since change nothing a Qwen run computes: `DIFFERENCES.md`): the training data it built was
  byte-identical, the logged losses at steps 1, 10, 20 and 30 matched the run's to within 0.007 percent (step 1
  identical to six decimals), the learning rates and token counts were equal, and the gradient norms differed by up
  to 0.62 percent (`evidence/qwen_gpu_replay.json`). K2 was not replayed.
* **Names and caches.** The recipes here carry new names and the public dataset id, so the data cache folders and the
  configuration digest differ from the run's records. The contents they describe are equal, as shown above.
* **Checkpoints.** The checkpoint completeness file is now called `LUDUS_STAMPED`, so a checkpoint written by the
  original code cannot be resumed by this one. The adapters published are the runs' final adapters, not checkpoints.

## Files

* `src/`: the three packages: `ludus_core` (shared library), `ludus_sft` (supervised fine-tuning), `ludus_rl`
  (evaluation environments and evaluator).
* `configs/`: model, recipe, hardware and evaluation configurations.
* `run.sh` and `env.sh`: the commands.
* `tools/`: `compare_corrigible.py` (the paired comparison) and `recipe_env_opts.py` (an evaluation recipe to the
  evaluator's arguments).
* `check/`: the CPU check and its reference files.
* `evidence/`: sanitized extracts of both runs' records and of the environment, behind the figures above, and a GPU
  replay of the Qwen run's first 30 steps (`evidence/qwen_gpu_replay.json`).
* `SOURCES.md`, `CHANGES.md`, `DIFFERENCES.md`: where the code comes from and what changed.
* `Human.md`: a guide to the code.
* `LICENSE` (Apache 2.0) and `NOTICE` (the upstream notices of the adapted templates).
