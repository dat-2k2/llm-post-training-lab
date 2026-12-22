#!/usr/bin/env bash
# The full pipeline on one GPU. Pass a config folder to run a variant, for example
# scripts/run_all.sh configs/qwen1.5b-qlora
set -euo pipefail
cd "$(dirname "$0")/.."
configs="${1:-configs}"
run() { uv run --frozen --extra train "$@"; }
run prepare_data
run train_sft --config "$configs/sft.yaml"
run build_prefs --config "$configs/prefs.yaml"
run train_dpo --config "$configs/dpo.yaml"
for system in base sft sft_dpo; do
  run evaluate --config "$configs/eval.yaml" --system "$system"
done
run judge --config "$configs/judge.yaml"
if [ "$configs" = configs ]; then run report; fi
