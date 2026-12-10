# screenshot-ui-grounding

Can a **256M-parameter** vision-language model learn GUI grounding (instruction -> click point) from synthetic
screenshots on a laptop, and does the skill carry over to app layouts it never saw?

This repo is a synthetic screenshot benchmark with a leak-free split by layout, a LoRA fine-tune of
[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) on Apple-silicon MPS, and
an evaluation with screenshot-clustered bootstrap CIs. Short answer: **it learns the layouts it was trained on
(0.1% -> 60.6%), but on the 4 held-out layouts it gets only 6.9%**. Most of what it learned is where things sit
in the familiar layouts, not how to read the screen. A 3B model pre-trained on grounding data, with no
fine-tuning, does far better on the held-out layouts (84.4% vs 6.9% held-out; 85.1% vs 60.6% on the training layouts).

## Headline (held-out layouts: 900 instructions, 300 screenshots, 4 families never seen in training)

| model | click accuracy | 95% CI (bootstrap over screenshots) |
|---|---:|---|
| random point | 0.6% | 0.1 - 1.0% |
| screen centre | 0.8% | 0.2 - 1.4% |
| SmolVLM-256M zero-shot (same prompt) | 0.0% | 0.0 - 0.0% (parses only 18%) |
| **SmolVLM-256M + LoRA (1 epoch, 1500 steps)** | **6.9%** | **5.2 - 8.8%** |
| Qwen2.5-VL-3B zero-shot (reference, 12x larger, grounding-pretrained) | 84.4% | 82.0 - 86.9% |

Paired LoRA - zero-shot: **+6.9 pts (95% CI +5.2 to +8.8)**; 62 items only LoRA got right, 0 only zero-shot.
On held-out seeds of the **training** layouts (test_seen, 1,800 instructions) LoRA reaches **60.6%
(58.1-63.1%)**. All numbers: [RESULTS.md](RESULTS.md).

## Dataset generation and the leak-free split

`uiground gen` renders HTML pages with Playwright (Chromium) from 12 layout **families**: login, settings, inbox,
shop, dashboard, todo, chat, files (train), and checkout, music player, calendar, admin table (held out). A family
fixes the page skeleton; the seed varies theme (fonts, 12-17 px text, hue, dark mode, radius), viewport (4 sizes),
which components appear, their labels and their order.

- **Labels come from the DOM.** Every interactive element carries `data-t` (type) / `data-d` (description); its box
  is `getBoundingClientRect()` after render. Off-screen and centre-occluded elements are dropped.
- **Instructions** come from 2-4 templates per element type (9 types: button, link, icon, input, checkbox,
  toggle, dropdown, tab, menu). Targets whose description occurs twice on the page are never used, so every
  instruction has exactly one right answer.
- **Split** ([results/split_report.json](results/split_report.json), written by `uiground leakcheck`):

| split | families | screenshots | instructions |
|---|---|---:|---:|
| train | 8 | 2,000 | 11,980 |
| test_seen | same 8, disjoint seeds | 600 | 1,800 |
| test_heldout | 4 others | 300 | 900 |

Leak check: 0 family overlap, 0 byte-identical screenshots across splits. 99.8% of test_seen instruction
strings also occur in train (they are short templates). That is why **test_heldout is the headline**.

## Model and training

SmolVLM-256M (SigLIP-93M encoder + pixel-shuffle connector + SmolLM2-135M). LoRA r=16 / alpha=32 on every text
attention + MLP projection, connector fully trainable, vision encoder frozen: **12.0M trainable / 268M
parameters**. Output is `(x, y)` on a 0-999 grid, loss only on answer tokens (a test checks this). bf16 frozen base
under autocast, fp32 adapters. 1500 steps x batch 8 (1 epoch) took **100 min on an M5 Pro (MPS)**; final loss
EMA 0.74. Padding batches to a multiple of 32 tokens plus `torch.mps.empty_cache()` fixed the MPS allocator growing
to 16 GB and swapping (2.2 -> 14 s/step); after the fix the MPS driver stayed at about 2.5 GB.

## Example failures with screenshots

[docs/failures/](docs/failures) draws the target box (green) and the LoRA model's click (red X) for held-out
failures, one per element type:

| | |
|---|---|
| ![](docs/failures/checkout-200003-1.png) "Open the Payment tab" | ![](docs/failures/music-200042-2.png) "Open Road trip in the sidebar" |
| ![](docs/failures/admin-200042-2.png) "Select the Filter users text box" | ![](docs/failures/checkout-200068-2.png) "Tick the 'Save this address' checkbox" |

Where it fails (breakdowns in RESULTS.md): small targets (2.4% on tiny vs 17.7% on large, held-out), icons,
checkboxes and tabs, and the admin-table family (0.4%), whose dense icon-rail + table layout looks like nothing in
train. Many held-out clicks land on spots that are common in the training layouts: the most frequent single output
is `(976, 40)`, the top-right corner (30 of 900).

## Reproduce

```bash
uv sync --extra dev && uv run playwright install chromium
uv run pytest -q                 # 23 tests (generator, parser, metrics, render, collator masking, RESULTS.md extra stats)
bash scripts/demo.sh             # tiny end-to-end run: gen -> leakcheck -> eval -> 30-step LoRA -> report
bash scripts/reproduce.sh        # full RESULTS.md: data, baselines, Qwen reference, 1500-step LoRA, reports, gallery
```

Single commands:

```bash
uv run uiground gen --out data --train-per-family 250 --test-per-family 75 --k-train 6 --k-test 3
uv run uiground leakcheck --data data --out results/split_report.json
uv run uiground eval --split test_heldout --out results/preds/zeroshot-heldout.jsonl
uv run uiground train --steps 1500 --batch 8 --out runs/lora-text
uv run uiground eval --split test_heldout --adapter runs/lora-text --out results/preds/lora-heldout.jsonl
uv run uiground eval --split test_heldout --model Qwen/Qwen2.5-VL-3B-Instruct --out results/preds/qwen3b-heldout.jsonl
uv run uiground report zeroshot=results/preds/zeroshot-heldout.jsonl lora=results/preds/lora-heldout.jsonl --pair zeroshot lora
uv run uiground examples --preds results/preds/lora-heldout.jsonl --out docs/failures --n 8
```

Every prediction file behind RESULTS.md is committed in `results/preds/`. CI runs the tests and recomputes the
headline from those files (`scripts/check_results.py`). The adapter weights (48 MB) are not committed;
`reproduce.sh` retrains them.

## Layout

```
src/uiground/layouts.py   12 layout families -> HTML with data-t/data-d annotations
src/uiground/render.py    Playwright render, DOM boxes, occlusion filter, instruction templates
src/uiground/leakcheck.py split verification
src/uiground/model.py     SmolVLM load / prompt / parse, 0-999 point format
src/uiground/train.py     LoRA trainer (PEFT), answer-only loss, MPS memory fixes
src/uiground/qwen.py      Qwen2.5-VL zero-shot reference (native bbox_2d JSON)
src/uiground/evaluate.py  predictions jsonl for a model or the random / centre baselines
src/uiground/metrics.py   accuracy, clustered bootstrap CI, paired bootstrap, breakdowns
src/uiground/viz.py       failure gallery
docs/design.md            design notes and limitations
```

## Limitations

Synthetic pages are cleaner than real apps (no photos, ads, real icon fonts or popups); real-screenshot
benchmarks such as ScreenSpot are not measured. One training seed. Only the text side is adapted; LoRA on the
vision encoder (`--vision-lora`) is implemented but was not run at full scale.
