# Design notes

## Goal
Measure whether a *small* open vision-language model can learn GUI grounding (instruction -> click point) from
synthetic screenshots, and whether that skill transfers to app layouts it never saw. The question is about
transfer, so the split is the most important design decision.

## Dataset
- **Generator.** `src/uiground/layouts.py` defines 12 layout *families* (login, settings, inbox, shop, dashboard,
  todo, chat, file manager / checkout, music player, calendar, admin table). A family fixes the page skeleton
  (centred card, left sidebar, right sidebar, bottom transport bar, 7-column calendar grid, icon rail + table,
  ...). A seed varies everything else: theme (8 font stacks, 12-17 px, hue, dark mode, radius, padding),
  viewport (4 sizes), which components appear, how many, their labels, and their order.
- **Labels come from the DOM, not from a detector.** Every interactive element carries `data-t` (type) and
  `data-d` (description). After Playwright renders the page, `getBoundingClientRect()` gives the box. Elements
  that are partly off-screen or occluded at their centre (`elementFromPoint`) are dropped.
- **Instructions.** 2-4 templates per element type ("Tick the 'Remember me' checkbox", "Press the share icon").
  Targets whose description appears twice on the page (case-insensitive, across types) are never used, so each
  instruction has exactly one correct element.
- **Split.** `train` = 8 families, `test_seen` = the same 8 families with seeds from a disjoint range,
  `test_heldout` = the 4 other families. `uiground leakcheck` verifies no family overlap and no byte-identical
  screenshot across splits, and reports how many test_seen instruction strings also occur in train (they are
  short templated strings, so many do; that is why test_heldout is the headline number).

## Model and training
- **Model.** SmolVLM-256M-Instruct (SigLIP-93M vision encoder + pixel-shuffle connector + SmolLM2-135M).
  Small enough to LoRA-train on a laptop GPU (Apple M5 Pro, MPS) (one epoch, 1500 steps x batch 8, took 100 min).
- **Images.** Processor `longest_edge=1024` -> 2x2 tiles of 512 px + one global view = 320 visual tokens.
  The default (2048) gives 4x larger sequences; 512 makes 12 px text unreadable.
- **Output format.** `(x, y)` integers on a 0-999 grid relative to width/height, so viewport size does not
  matter. Target = centre of the element box. Loss is only on the answer tokens (checked by a test).
- **Adapters.** LoRA r=16, alpha=32 on every attention and MLP projection of the text model; the connector is
  fully trainable (`modules_to_save`). The vision encoder is frozen. 12.0M trainable / 268M total parameters.
- **Precision.** bf16 frozen base under `torch.autocast`, fp32 LoRA/connector weights and AdamW states.
- **MPS memory.** Variable-length batches made the MPS allocator cache grow to 16 GB in 80 steps and pushed the
  Mac into swap (2.2 -> 14 s/step). Padding to a multiple of 32 tokens and `torch.mps.empty_cache()` every 10
  steps keeps it at about 3.5 GB and 1.65 s/step.

## Evaluation
- **Metric.** Click accuracy = predicted point lies inside the target's bounding box. Unparseable output counts
  as a miss (parse rate is reported separately).
- **Uncertainty.** 95% percentile bootstrap CIs that resample *screenshots*, not instructions, because the 3
  instructions on one screenshot are correlated. Model comparisons use a paired bootstrap on the same items and
  also report the discordant counts.
- **References.** Random point and screen centre (floor), untuned SmolVLM-256M with the same prompt (the
  spec's zero-shot baseline), and untuned Qwen2.5-VL-3B-Instruct asked for a JSON bbox in its native grounding
  format (a model 12x larger that was pre-trained on grounding data, to put the small model's number in context).
- **Breakdowns.** Element type, family, screen density (interactive elements on the page: <=9, 10-14, >=15)
  and target size (box area as a share of the screen).

## Non-goals / limitations
- Synthetic pages are cleaner than real apps: no images, ads, real icon sets, or overlapping popups. Accuracy
  on ScreenSpot-style real screenshots is not measured here.
- Single-step grounding only; no multi-step agent loop.
- One training seed for the headline run (training takes 100 min on this laptop); seed variance is not measured.
