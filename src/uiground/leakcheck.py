"""Leak checks for the dataset: family-disjoint splits and no duplicate page renders across splits."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .render import load


def split_report(data_dir: Path) -> dict:
    out: dict = {"splits": {}}
    fams, hashes = {}, {}
    for split in ("train", "test_seen", "test_heldout"):
        recs = load(data_dir, split)
        images = sorted({r["image"] for r in recs})
        fams[split] = {r["family"] for r in recs}
        hashes[split] = {hashlib.sha256((data_dir / split / im).read_bytes()).hexdigest() for im in images}
        n_el = Counter()
        for r in {r["image"]: r for r in recs}.values():
            n_el[r["n_elements"]] += 1
        out["splits"][split] = {
            "instructions": len(recs), "screenshots": len(images), "families": sorted(fams[split]),
            "by_type": dict(Counter(r["type"] for r in recs)),
            "elements_per_screenshot": {"min": min(n_el), "max": max(n_el),
                                        "mean": round(sum(k * v for k, v in n_el.items()) / sum(n_el.values()), 2)},
        }
    out["heldout_family_overlap_with_train"] = sorted(fams["train"] & fams["test_heldout"])
    out["identical_screenshots_train_vs_test_seen"] = len(hashes["train"] & hashes["test_seen"])
    out["identical_screenshots_train_vs_test_heldout"] = len(hashes["train"] & hashes["test_heldout"])
    train_ins = {(r["family"], r["instruction"]) for r in load(data_dir, "train")}
    out["test_seen_instruction_strings_also_in_train"] = round(
        sum((r["family"], r["instruction"]) in train_ins for r in load(data_dir, "test_seen")) / len(load(data_dir, "test_seen")), 3)
    return out


def main(data_dir: str = "data", out: str = "results/split_report.json") -> None:
    rep = split_report(Path(data_dir))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
