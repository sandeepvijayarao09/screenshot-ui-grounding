"""Render layout families with Playwright, read element boxes from the DOM, and write instruction records.

Output layout (``data/<split>/``)::

    images/<family>-<seed>.png
    records.jsonl   one line per instruction:
        {id, split, family, seed, image, width, height, instruction, type, desc, bbox:[x0,y0,x1,y1] (px),
         n_elements, target_area_frac}

Splits (leak-free by layout family):
    train         TRAIN_FAMILIES, seeds [0, n_train)
    test_seen     TRAIN_FAMILIES, seeds [100000, 100000 + n_test)   (new pages, seen layouts)
    test_heldout  HELDOUT_FAMILIES, seeds [200000, 200000 + n_test) (layouts never seen in training)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .layouts import HELDOUT_FAMILIES, TRAIN_FAMILIES, page_html

COLLECT_JS = """
() => {
  const out = [];
  const W = window.innerWidth, H = window.innerHeight;
  for (const el of document.querySelectorAll('[data-t]')) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    if (r.left < 0 || r.top < 0 || r.right > W || r.bottom > H) continue;   // fully on screen only
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    const top = document.elementFromPoint(cx, cy);
    if (!top || !(top === el || el.contains(top) || top.contains(el))) continue;  // occluded
    out.push({type: el.dataset.t, desc: el.dataset.d, bbox: [r.left, r.top, r.right, r.bottom]});
  }
  return out;
}
"""

TEMPLATES = {
    "button": ["Click the '{d}' button", "Press {d}", "Tap the {d} button", "Hit '{d}'"],
    "link": ["Open the '{d}' link", "Go to {d}", "Click on {d}"],
    "icon": ["Click the {d} icon", "Tap the {d} button", "Press the {d} icon"],
    "input": ["Click the {d} field", "Focus the {d} input", "Select the {d} text box"],
    "checkbox": ["Tick the '{d}' checkbox", "Check {d}", "Toggle the {d} checkbox"],
    "toggle": ["Flip the switch for {d}", "Click the {d} toggle", "Turn {d} on or off"],
    "dropdown": ["Open the {d} dropdown", "Click the {d} menu"],
    "tab": ["Switch to the {d} tab", "Open the {d} tab"],
    "menu": ["Open {d} in the sidebar", "Click {d} in the menu", "Go to {d}"],
}

SPLITS = {
    "train": (TRAIN_FAMILIES, 0),
    "test_seen": (TRAIN_FAMILIES, 100_000),
    "test_heldout": (HELDOUT_FAMILIES, 200_000),
}


def make_instructions(elements: list[dict], rng: random.Random, k: int) -> list[dict]:
    """Pick up to k unambiguous targets and phrase an instruction for each."""
    counts: dict[str, int] = {}
    for el in elements:
        key = el["desc"].strip().lower()
        counts[key] = counts.get(key, 0) + 1
    unique = [el for el in elements if counts[el["desc"].strip().lower()] == 1 and el["desc"].strip()]
    rng.shuffle(unique)
    out = []
    for el in unique[:k]:
        tpl = rng.choice(TEMPLATES[el["type"]])
        out.append({**el, "instruction": tpl.format(d=el["desc"])})
    return out


def render_split(split: str, out_dir: Path, n_per_family: int, k_per_image: int) -> int:
    from playwright.sync_api import sync_playwright

    families, seed0 = SPLITS[split]
    d = out_dir / split
    (d / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with sync_playwright() as p, open(d / "records.jsonl", "w") as f:
        browser = p.chromium.launch()
        page = browser.new_page()
        for fam in sorted(families):
            for seed in range(seed0, seed0 + n_per_family):
                html, (w, h) = page_html(fam, seed)
                page.set_viewport_size({"width": w, "height": h})
                page.set_content(html, wait_until="load")
                els = page.evaluate(COLLECT_JS)
                if len(els) < 2:
                    continue
                name = f"{fam}-{seed}.png"
                page.screenshot(path=str(d / "images" / name))
                rng = random.Random(f"instr:{fam}:{seed}")
                for i, ins in enumerate(make_instructions(els, rng, k_per_image)):
                    x0, y0, x1, y1 = ins["bbox"]
                    rec = {"id": f"{fam}-{seed}-{i}", "split": split, "family": fam, "seed": seed,
                           "image": f"images/{name}", "width": w, "height": h,
                           "instruction": ins["instruction"], "type": ins["type"], "desc": ins["desc"],
                           "bbox": [round(v, 1) for v in ins["bbox"]], "n_elements": len(els),
                           "target_area_frac": round((x1 - x0) * (y1 - y0) / (w * h), 6)}
                    f.write(json.dumps(rec) + "\n")
                    n += 1
        browser.close()
    return n


def load(data_dir: Path, split: str) -> list[dict]:
    path = data_dir / split / "records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
