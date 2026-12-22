#!/usr/bin/env bash
# Runs every stage for a few steps on CPU. It checks the wiring; its numbers mean nothing and
# go to outputs/smoke/, never to results/.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
run() { uv run --frozen --extra train "$@"; }
run prepare_data
run train_sft --config configs/smoke/sft.yaml
run build_prefs --config configs/smoke/prefs.yaml
run train_dpo --config configs/smoke/dpo.yaml
for system in base sft sft_dpo; do
  run evaluate --config configs/smoke/eval.yaml --system "$system"
done
run judge --config configs/smoke/judge.yaml
echo "smoke run finished"
