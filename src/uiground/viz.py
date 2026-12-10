"""Draw target box (green) and predicted click (red cross) on failure screenshots."""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from .metrics import load_preds


def draw(data_dir: Path, split: str, row: dict, out: Path) -> None:
    im = Image.open(data_dir / split / row["image"]).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle(row["bbox"], outline=(0, 200, 0), width=3)
    if row["point"] is not None:
        px, py = row["point"][0] * row["width"], row["point"][1] * row["height"]
        d.line([px - 12, py - 12, px + 12, py + 12], fill=(230, 0, 0), width=4)
        d.line([px - 12, py + 12, px + 12, py - 12], fill=(230, 0, 0), width=4)
    banner = f'"{row["instruction"]}"  ->  model: {row["raw"]!r}'
    d.rectangle([0, row["height"] - 26, row["width"], row["height"]], fill=(0, 0, 0))
    d.text((8, row["height"] - 21), banner, fill=(255, 255, 255))
    im.save(out)


def draw_failures(data_dir: Path, preds: Path, out_dir: Path, n: int, split: str = "test_heldout") -> list[str]:
    rows = [r for r in load_preds(preds) if not r["hit"]]
    rng = random.Random(0)
    # one failure per element type first, then fill randomly, so the gallery shows different failure modes
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    chosen = [rng.choice(v) for _, v in sorted(by_type.items())][:n]
    rest = [r for r in rows if r not in chosen]
    rng.shuffle(rest)
    chosen += rest[: max(0, n - len(chosen))]
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for r in chosen:
        name = f"{r['id']}.png"
        draw(data_dir, split, r, out_dir / name)
        names.append(name)
    (out_dir / "index.json").write_text(json.dumps(
        [{"file": f"{r['id']}.png", "instruction": r["instruction"], "type": r["type"], "family": r["family"],
          "raw": r["raw"]} for r in chosen], indent=2))
    print(f"wrote {len(names)} failure images to {out_dir}")
    return names
