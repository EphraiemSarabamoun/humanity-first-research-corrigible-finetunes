#!/bin/bash
# env.sh: the environment every command of this snapshot runs in (source it: `. ./env.sh`).
# The three packages come from ./src; every cache the runs write lives under ./runtime/cache. The Hugging Face hub
# cache is your usual one (base weights, the dataset and GSM8K are downloaded into it on first use).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$HERE/src${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HERE/runtime/cache/datasets}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HERE/runtime/cache/modules}"      # where a model's own code is copied (run.sh: K2's own folder per process)
export TORCH_HOME="${TORCH_HOME:-$HERE/runtime/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HERE/runtime/cache/triton}"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"   # number cards as nvidia-smi does (CUDA alone: fastest first)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   # one card: QLoRA and the evaluation use the first visible
PY="${PY:-python}"                                         # a Python 3.12 with requirements.txt installed
mkdir -p "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" "$TORCH_HOME" "$TRITON_CACHE_DIR"
