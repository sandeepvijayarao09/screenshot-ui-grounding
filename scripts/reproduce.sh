#!/usr/bin/env bash
# Full reproduction of RESULTS.md on one Apple-silicon Mac (MPS). Roughly: data 5 min, train ~45-80 min per run,
# eval ~5 min per split for SmolVLM, ~30+ min per split for Qwen2.5-VL-3B.
set -euo pipefail
cd "$(dirname "$0")/.."
P=results/preds
mkdir -p "$P" runs

# 1. dataset: 8 train families x 250 pages, 75 pages per family for each test split
uv run uiground gen --out data --train-per-family 250 --test-per-family 75 --k-train 6 --k-test 3
uv run uiground leakcheck --data data --out results/split_report.json

# 2. reference baselines + zero-shot models
for s in heldout seen; do
  uv run uiground eval --split test_$s --baseline random --out $P/random-$s.jsonl
  uv run uiground eval --split test_$s --baseline center --out $P/center-$s.jsonl
  uv run uiground eval --split test_$s --out $P/zeroshot-$s.jsonl
  uv run uiground eval --split test_$s --model Qwen/Qwen2.5-VL-3B-Instruct --out $P/qwen3b-$s.jsonl
done

# 3. LoRA fine-tune (text LoRA r=16 + trainable connector), 1500 steps x batch 8 = 1 epoch
uv run uiground train --steps 1500 --batch 8 --out runs/lora-text
for s in heldout seen; do
  uv run uiground eval --split test_$s --adapter runs/lora-text --out $P/lora-$s.jsonl
done

# 4. report + failure gallery
uv run uiground report random=$P/random-heldout.jsonl center=$P/center-heldout.jsonl zeroshot=$P/zeroshot-heldout.jsonl \
  qwen3b-zeroshot=$P/qwen3b-heldout.jsonl lora=$P/lora-heldout.jsonl --pair zeroshot lora --json results/report-heldout.json
uv run uiground report random=$P/random-seen.jsonl center=$P/center-seen.jsonl zeroshot=$P/zeroshot-seen.jsonl \
  qwen3b-zeroshot=$P/qwen3b-seen.jsonl lora=$P/lora-seen.jsonl --pair zeroshot lora --json results/report-seen.json
uv run uiground examples --preds $P/lora-heldout.jsonl --out docs/failures --n 8
uv run python scripts/extra_stats.py   # Qwen-3B vs LoRA paired diffs, LoRA layout prior -> results/extra_stats.json
