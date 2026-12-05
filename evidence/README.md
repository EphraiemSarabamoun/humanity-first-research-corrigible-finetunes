# Evidence for the run figures

Extracts of the two runs' own records (Qwen 3.8 27B and K2 Horizon 3.7B) and of their environment, and a replay of the
Qwen run's first 30 training steps, behind the figures in the top-level README. They hold numbers only: no paths,
machine names or device identifiers. The K2 files hold the same extracts of its run as the `qwen_` files of Qwen's.

| file | what it holds | taken from |
|---|---|---|
| `qwen_train_metrics.csv` | every logged training record: step, loss, gradient norm, learning rate, epoch. A record is written every 10 steps and at step 1; each `loss` is the mean over the steps since the record before it | the run's metrics log, records of kind `train` |
| `qwen_validation_loss.csv` | the validation loss on the 200 held-out rows at each evaluation (every 250 steps and at the end) | the run's metrics log, records of kind `eval` |
| `qwen_run_summary.json` | steps, tokens seen, first and last training loss, the final validation loss, row counts, start and end time (UTC) and minutes, the adapter's parameter counts, the quantization record, the peak GPU memory and how it was sampled, and the data build's counts (rows loaded, decontaminated, too long, kept, held out, tokens, and the last-turn-only counts by source) | the trainer's summary, the run's provenance record (start and end time), the data build's manifest, the GPU memory samples |
| `qwen_gpu_memory_per_minute.csv` | per minute of the run: the largest `memory.used` of the card (MiB), the mean utilization (%) and the number of samples | nvidia-smi, queried once a second for the whole run (`timestamp,memory.used,utilization.gpu`); `memory.used` is the whole card's, so it includes the memory other processes held before training started (426 MiB) |
| `environment.json` | Python and package versions, the peft and bitsandbytes versions the run recorded, the GPU model and memory, and the OS kernel and C library; plus the NVIDIA driver and the CUDA runtime, read on the training machine on 2026-12-04 | the run's provenance record; the NVIDIA kernel module's version file; torch's version module |
| `peft_wheel_check.json` | every file of the PyPI wheel `peft-0.22.0-py3-none-any.whl` with its sha256, beside the sha256 of the copy the runs imported; 263 of 264 equal, the different one being the install record | the wheel downloaded from PyPI on 2026-12-04 (its own sha256 checked against PyPI's), and the imported copy |
| `qwen_gpu_replay.json` | a replay of the run's first 30 training steps: `./run.sh train-qwen` from this repository as first published, on the card the run used, with the same seed, stopped after step 30. Loss, gradient norm, learning rate and tokens seen at steps 1, 10, 20 and 30 beside the run's; the data build's counts and the built files' sha256 on both sides; peak GPU memory beside the run's over the same minutes; wall times; the replay's software and how its environment differed from the run's | the replay's metrics log, data build, provenance record and GPU memory samples (nvidia-smi, once a second); the run's values from `qwen_train_metrics.csv`, `qwen_run_summary.json` and `qwen_gpu_memory_per_minute.csv`, and from the run's metrics log and provenance record (tokens seen, train runtime, the built files' sha256) |
| `k2_data_build.json` | the counts of the data build the K2 run trained on (rows loaded, decontaminated, too long, kept, held out, tokens, and the last-turn-only counts by source) | the data build's manifest; the run's record holds the sha256 of every file of that build |
| `k2_train_metrics.csv` | as `qwen_train_metrics.csv`, for the K2 run | the K2 run's metrics log, records of kind `train` |
| `k2_validation_loss.csv` | as `qwen_validation_loss.csv`, for the K2 run | the K2 run's metrics log, records of kind `eval` |
| `k2_run_summary.json` | as `qwen_run_summary.json`, for the K2 run, with no quantization record: K2 trains over its bfloat16 weights, which `base_dtypes` records (the adapter's are in `adapter_dtypes`) | the K2 run's trainer summary, provenance record, data build manifest and GPU memory samples |
| `k2_gpu_memory_per_minute.csv` | as `qwen_gpu_memory_per_minute.csv`, for the K2 run | nvidia-smi, queried once a second for the whole run (`timestamp,memory.used,utilization.gpu`); the memory other processes held before training started was 668 MiB |

The time in minutes is the run's recorded end time less its start time. The peak GPU memory is the largest of each
run's samples (Qwen: 31,077 MiB of 17,025 samples; K2: 14,599 MiB of 2,952).
