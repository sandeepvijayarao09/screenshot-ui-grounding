"""Numbers quoted in RESULTS.md that the per-split reports do not contain.

* Qwen2.5-VL-3B minus LoRA, paired over items with a screenshot-clustered bootstrap (both splits);
* the LoRA model's distinct click outputs on test_heldout and its most common output.

Reads only the committed prediction files; writes results/extra_stats.json.
Usage: python scripts/extra_stats.py [--out results/extra_stats.json]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from uiground.metrics import load_preds, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "results" / "preds"


def layout_prior(rows: list[dict]) -> dict:
    c = collections.Counter(r["raw"] for r in rows)
    raw, n = c.most_common(1)[0]
    return {"n_items": len(rows), "distinct_outputs": len(c), "most_common": raw, "most_common_count": n}


def compute(preds_dir: Path = PREDS, n_boot: int = 2000) -> dict:
    out = {}
    for split in ("heldout", "seen"):
        lora = load_preds(preds_dir / f"lora-{split}.jsonl")
        qwen = load_preds(preds_dir / f"qwen3b-{split}.jsonl")
        out[f"qwen3b_minus_lora_{split}"] = paired_bootstrap(lora, qwen, n_boot=n_boot)
    out["lora_heldout_layout_prior"] = layout_prior(load_preds(preds_dir / "lora-heldout.jsonl"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "extra_stats.json"))
    a = ap.parse_args()
    res = compute()
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
