"""Run a model (or a reference baseline) over a split and write one prediction per instruction."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from .model import hit, parse_point
from .render import load as load_records

KEEP = ("id", "family", "type", "desc", "instruction", "bbox", "width", "height", "n_elements", "target_area_frac", "image")


def run_eval(a) -> dict:
    data = Path(a.data)
    recs = load_records(data, a.split)
    if a.limit:
        recs = recs[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    if a.baseline:
        rng = random.Random(0)
        for r in recs:
            pt = (rng.random(), rng.random()) if a.baseline == "random" else (0.5, 0.5)
            rows.append({**{k: r[k] for k in KEEP}, "raw": "", "point": pt, "hit": hit(pt, r["bbox"], r["width"], r["height"])})
    elif "qwen" in a.model.lower():
        from . import qwen
        from .model import open_image, pick_device
        dev = pick_device(a.device)
        model, proc = qwen.load(a.model, dev)
        bs = 4
        for i in range(0, len(recs), bs):
            chunk = recs[i:i + bs]
            ims = [open_image(data, a.split, r["image"]) for r in chunk]
            for r, (raw, pt) in zip(chunk, qwen.predict(model, proc, dev, ims, [r["instruction"] for r in chunk])):
                rows.append({**{k: r[k] for k in KEEP}, "raw": raw, "point": pt,
                             "hit": hit(pt, r["bbox"], r["width"], r["height"])})
            if (i // bs) % 20 == 0:
                print(f"[eval] {len(rows)}/{len(recs)} acc={sum(x['hit'] for x in rows) / len(rows):.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
    else:
        from .model import load, open_image, predict
        model, proc, dev = load(a.model, a.adapter, a.device, a.image_edge)
        bs = 8
        for i in range(0, len(recs), bs):
            chunk = recs[i:i + bs]
            ims = [open_image(data, a.split, r["image"]) for r in chunk]
            raws = predict(model, proc, dev, ims, [r["instruction"] for r in chunk])
            for r, raw in zip(chunk, raws):
                pt = parse_point(raw)
                rows.append({**{k: r[k] for k in KEEP}, "raw": raw, "point": pt,
                             "hit": hit(pt, r["bbox"], r["width"], r["height"])})
            if (i // bs) % 10 == 0:
                acc = sum(x["hit"] for x in rows) / len(rows)
                print(f"[eval] {len(rows)}/{len(recs)} acc={acc:.3f} {time.time() - t0:.0f}s", flush=True)
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    acc = sum(x["hit"] for x in rows) / max(1, len(rows))
    parsed = sum(x["point"] is not None for x in rows) / max(1, len(rows))
    summary = {"split": a.split, "n": len(rows), "accuracy": acc, "parse_rate": parsed,
               "seconds": round(time.time() - t0, 1), "model": a.baseline or a.model, "adapter": a.adapter}
    print(json.dumps(summary))
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary
