#!/usr/bin/env bash
# Tiny end-to-end demo (~3 min on an M-series Mac): render a small dataset, run the leak check,
# score the untuned model, LoRA-train for 30 steps, score again and print the report.
# The numbers it prints are for a 30-step smoke run, NOT the results in RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
D=runs/demo
mkdir -p "$D"
uv run uiground gen --out "$D/data" --train-per-family 6 --test-per-family 3 --k-train 4 --k-test 2
uv run uiground leakcheck --data "$D/data" --out "$D/split_report.json" > /dev/null
uv run uiground eval --data "$D/data" --split test_heldout --out "$D/zeroshot.jsonl"
uv run uiground eval --data "$D/data" --split test_heldout --baseline center --out "$D/center.jsonl"
uv run uiground train --data "$D/data" --steps 30 --batch 4 --out "$D/lora"
uv run uiground eval --data "$D/data" --split test_heldout --adapter "$D/lora" --out "$D/lora.jsonl"
uv run uiground report center="$D/center.jsonl" zeroshot="$D/zeroshot.jsonl" lora-30step="$D/lora.jsonl" \
  --pair zeroshot lora-30step --boot 500
