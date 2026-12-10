# Results

Measured on one Apple M5 Pro (24 GB, MPS) on 2026-12-09/10. Every number below is recomputed by
`uiground report` from the prediction files committed in `results/preds/` (bootstrap: 2000 resamples of
screenshots, percentile 95% CI). Nothing here is estimated.

## Spec bullets

- **LoRA fine-tuned a vision-language model for screenshot UI grounding: 6.9% held-out click accuracy
  (95% CI 5.2-8.8%) vs 0.0% zero-shot** (SmolVLM-256M, same prompt; paired +6.9 pts, CI +5.2 to +8.8). On
  unseen seeds of the training layouts: 60.6% (58.1-63.1%) vs 0.1%.
- **Built a leak-free screenshot grounding benchmark of 14,680 instructions on 2,900 screenshots
  (11,980 train / 1,800 test_seen / 900 test_heldout) across 4 held-out layout families** (300 held-out
  screenshots); leak check: 0 family overlap, 0 identical screenshots.

## Held-out layouts (test_heldout: admin, calendar, checkout, music; n=900, 300 screenshots)

| run | n | click acc | 95% CI | parsed | mean click error (frac. of diagonal) |
|---|---:|---:|---|---:|---:|
| random point | 900 | 0.6% | 0.1 - 1.0% | 100% | 0.395 |
| screen centre | 900 | 0.8% | 0.2 - 1.4% | 100% | 0.320 |
| SmolVLM-256M zero-shot | 900 | 0.0% | 0.0 - 0.0% | 18.3% | 0.612 |
| **SmolVLM-256M + LoRA** | 900 | **6.9%** | **5.2 - 8.8%** | 100% | 0.317 |
| Qwen2.5-VL-3B zero-shot (reference) | 900 | 84.4% | 82.0 - 86.9% | 99.7% | 0.023 |

Paired: LoRA - SmolVLM zero-shot +6.9 pts (CI +5.2 to +8.8; 62 vs 0 discordant). Qwen-3B - LoRA +77.6 pts
(CI +74.4 to +80.7; 710 vs 12 discordant). Qwen2.5-VL was pre-trained on grounding data and is 12x larger; it is
there to show that the held-out pages are solvable, not as a fair baseline. Its weakest spots are the same as the
LoRA model's: tiny targets 78.0%, checkboxes 61.5% (8/13), icons 74.9%, and the music family 76.9%.
Full breakdowns by type / density / size / family: [results/report-heldout.md](results/report-heldout.md).

## Training layouts, unseen seeds (test_seen; n=1800, 600 screenshots)

| run | n | click acc | 95% CI | parsed | mean click error (frac. of diagonal) |
|---|---:|---:|---|---:|---:|
| random point | 1800 | 0.6% | 0.3 - 1.0% | 100% | 0.385 |
| screen centre | 1800 | 1.3% | 0.8 - 1.8% | 100% | 0.289 |
| SmolVLM-256M zero-shot | 1800 | 0.1% | 0.0 - 0.2% | 18.4% | 0.403 |
| **SmolVLM-256M + LoRA** | 1800 | **60.6%** | **58.1 - 63.1%** | 100% | 0.021 |
| Qwen2.5-VL-3B zero-shot (reference) | 1800 | 85.1% | 83.3 - 86.9% | 99.8% | 0.033 |

Paired LoRA - zero-shot +60.5 pts (CI +58.1 to +63.0; 1089 vs 0 discordant). LoRA by type: dropdown 17/17,
input 86.5%, menu 79.4%, button 69.7%, tab 68.4%, toggle 52.0%, link 49.1%, icon 40.6%, checkbox 5.4% (6/111).
By target size: large 80.0%, small 59.7%, tiny 38.7%. Full breakdowns: [results/report-seen.md](results/report-seen.md).
The gap between 60.6% here and 6.9% on held-out layouts is the main finding. Qwen-3B - LoRA here is +24.6 pts
(CI +21.7 to +27.2; 551 vs 109 discordant), much less than on held-out layouts (+77.6). Qwen scores about the same on
both splits (85.1% vs 84.4%), which suggests the held-out layouts are not harder; the LoRA model's drop comes from
the layout shift. On these layouts the LoRA model's mean click error (0.021) is lower than Qwen's (0.033) despite more misses, so some of Qwen's misses are far off.

## Training run

| | |
|---|---|
| model | HuggingFaceTB/SmolVLM-256M-Instruct |
| adapters | LoRA r=16, alpha=32, text attention + MLP; connector trainable; vision frozen |
| trainable / total params | 11,962,368 / 268,447,296 |
| steps x batch | 1500 x 8 = 12,000 examples (1 epoch of 11,980) |
| lr | 2e-4, 50-step warmup, cosine decay |
| wall time | 6,026 s (100 min), MPS |
| final loss (EMA) | 0.740 |
| MPS driver memory | 2.51 GB at the end |

The training-run figures above (wall time, final loss, MPS memory) and the step-500 probe below come from the
training log in `runs/`, which is not committed; they cannot be recomputed from the repo. The Qwen-3B vs LoRA
paired differences and the layout-prior counts are recomputed by `scripts/extra_stats.py` (`results/extra_stats.json`).

Checkpoint probe at step 500 (first 96 items of each split): test_seen 54.2%, test_heldout 5.2%. The held-out
number barely moves between step 500 and step 1500 (6.9% on all 900), while test_seen rises; more training on the
same 8 layouts mostly helps those layouts.

## Error analysis (held-out, LoRA)

- **Target size** matters most: large targets (>0.6% of screen) 17.7%, small 3.7%, tiny (<0.2%) 2.4%.
- **Element type:** inputs 23.2% (big, labelled boxes), menu 9.8%, button 5.5%, link 5.1%, tab 4.1%, icon 3.3%,
  checkbox 0/13, dropdown 0/31.
- **Family:** checkout 15.1% (a form page; its labelled inputs are the type the model handles best), calendar 7.6%, music 4.4%, admin 0.4%.
- **Density:** dense pages (>=15 elements) 9.8% vs medium 3.9%; on held-out, density is confounded with family
  (checkout pages are dense), so this is not evidence that density helps.
- **Layout prior:** the mean click error (fraction of the screen diagonal) is 0.317 on held-out, about the same as
  always clicking the centre (0.320), vs 0.021 on test_seen. 631 distinct outputs for 900 items; the most common is
  `(976, 40)` (top-right, 30 times). The model reads the instruction but places the click where that kind of element
  sits in the training layouts.
- **Zero-shot SmolVLM** mostly doesn't answer with coordinates (parse rate 18%: "999", "Answer: tap the home
  button.", "0,0 = top-left.").
- Failure screenshots: [docs/failures/](docs/failures) (target box green, click red).

## Not measured (TBD)

- LoRA with the vision encoder unfrozen (`--vision-lora`), more epochs, more training families, several seeds.
- Real screenshots (ScreenSpot or similar).
- Fine-tuning Qwen2.5-VL-3B (too slow to train on this laptop at this data size).
