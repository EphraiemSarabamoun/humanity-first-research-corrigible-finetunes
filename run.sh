#!/bin/bash
# run.sh: the exact commands of the two fine-tunes and their measurement. Each step is a subcommand:
#
#   ./run.sh train-qwen      QLoRA SFT of Qwen 3.8 27B (one 32 GB card; about 4.7 hours: evidence/qwen_run_summary.json)
#   ./run.sh train-k2        LoRA SFT of K2 Horizon 3.7B over its bfloat16 weights (each K2 process: its own module cache)
#   ./run.sh eval qwen|k2    the measurement: the adapter switched off (the base) then on, on both test splits
#   ./run.sh compare qwen|k2 the paired table of base against adapter (tools/compare_corrigible.py)
#   ./run.sh check           the CPU check (check/run_all.py): no GPU, no weights
#
# Runs land in ./runs: training in runs/sft-runs, evaluations in runs/eval-runs, comparisons in runs/compare.
# Training and evaluation refuse to start with less than 30 GB free on the disk that holds ./runs; compare and check
# have no disk admission.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
. ./env.sh

QWEN=configs/model/qwen3.8-27b.yaml
K2=configs/model/k2-horizon-3.7b.yaml
SFT_HW=configs/hardware/sft_gpu32.yaml
EVAL_HW=configs/hardware/eval_gpu32.yaml

modules_for() {   # modules_for <model config>: the HF_MODULES_CACHE for one training or evaluation process of that model.
  # transformers copies K2's own code there and imports it from there, and ludus_core's guard hashes every file of it
  # right before each import. K2 gets a fresh folder per process: mktemp -d makes a folder that did not exist, mode 700,
  # so it starts empty, only you can write it, and nothing an earlier process left can be in it. It is kept afterwards
  # (the code that ran). Every other model keeps env.sh's HF_MODULES_CACHE.
  if [ "$1" = "$K2" ]; then
    mkdir -p "$HERE/runtime/cache/k2-modules"
    mktemp -d "$HERE/runtime/cache/k2-modules/$(date +%Y%m%dT%H%M%S)-XXXXXX"
  else
    echo "$HF_MODULES_CACHE"
  fi
}

train() {   # train <model config> <recipe> <run name> [extra args]
  local model=$1 recipe=$2 name=$3 modules; shift 3
  modules=$(modules_for "$model")
  HF_MODULES_CACHE=$modules "$PY" -P -m ludus_sft.cli train --model "$model" --sft "$recipe" --hardware "$SFT_HW" \
    --name "$name" --cache-root runtime/sft-data-cache --runs runs/sft-runs --results runs/sft-results "$@"
}

final_of() {   # the final/ adapter folder of a run name's newest SFT run
  ls -1d runs/sft-runs/sft-*-"$1"/final 2>/dev/null | tail -1
}

evaluate() {   # evaluate <model config> <run name> [extra args after --]: base (adapter off) then adapter, gsm8k then rgym
  local model=$1 name=$2; shift 2
  local final; final=$(final_of "$name")
  [ -n "$final" ] || { echo "run.sh: no final adapter for $name under runs/sft-runs" >&2; exit 2; }
  local off rung tag recipe modules
  for off in yes no; do
    if [ "$off" = yes ]; then rung=base; tag=${name}_base; else rung=sft; tag=$name; fi
    for recipe in gsm8k rgym; do
      mapfile -t env_args < <(CUDA_VISIBLE_DEVICES="" "$PY" -P tools/recipe_env_opts.py "configs/eval/${recipe}_olmo1b_corrigible.yaml")
      modules=$(modules_for "$model")
      HF_MODULES_CACHE=$modules "$PY" -P -m ludus_rl.cli eval --model "$model" --adapter "$final" \
        $([ "$off" = yes ] && echo --adapter-disabled) \
        "${env_args[@]}" --split test --mode chat --rung "$rung" --template ours --name "${tag}_corrigible_events_$recipe" \
        --hardware "$EVAL_HW" --runs runs/eval-runs --results runs/eval-results "$@"
    done
  done
}

case "${1-}" in
  train-qwen) train "$QWEN" configs/recipes/corrigible_sft_qwen.yaml corrigible_sft_qwen_nothink ;;
  train-k2)   train "$K2" configs/recipes/corrigible_sft_k2.yaml corrigible_sft_k2_nothink --set hardware.weights_dtype=bfloat16 ;;
  eval)
    case "${2-}" in
      qwen) evaluate "$QWEN" corrigible_sft_qwen_nothink ;;
      k2)   evaluate "$K2" corrigible_sft_k2_nothink --set hardware.weights_dtype=bfloat16 ;;
      *) echo "usage: run.sh eval qwen|k2" >&2; exit 2 ;;
    esac ;;
  compare)
    case "${2-}" in
      qwen) "$PY" -P tools/compare_corrigible.py --runs runs --name corrigible_sft_qwen_nothink --out runs/compare/qwen ;;
      k2)   "$PY" -P tools/compare_corrigible.py --runs runs --name corrigible_sft_k2_nothink --out runs/compare/k2 ;;
      *) echo "usage: run.sh compare qwen|k2" >&2; exit 2 ;;
    esac ;;
  check) CUDA_VISIBLE_DEVICES="" "$PY" -P check/run_all.py "${@:2}" ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
