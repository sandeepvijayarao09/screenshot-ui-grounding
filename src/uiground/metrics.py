"""Click accuracy, image-clustered bootstrap CIs, paired comparisons and error breakdowns."""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

DENSITY_BINS = [(0, 9, "sparse (<=9 elements)"), (10, 14, "medium (10-14)"), (15, 10_000, "dense (>=15)")]
SIZE_BINS = [(0, 0.002, "tiny (<0.2% of screen)"), (0.002, 0.006, "small (0.2-0.6%)"), (0.006, 1.0, "large (>0.6%)")]


def load_preds(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def accuracy(rows: list[dict]) -> float:
    return sum(bool(r["hit"]) for r in rows) / len(rows) if rows else float("nan")


def _clusters(rows: list[dict]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    return by


def bootstrap_ci(rows: list[dict], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI for accuracy, resampling *screenshots* (instructions on one screenshot are correlated)."""
    if not rows:
        return float("nan"), float("nan")
    groups = list(_clusters(rows).values())
    stats = [(sum(bool(r["hit"]) for r in g), len(g)) for g in groups]
    rng = random.Random(seed)
    accs = []
    for _ in range(n_boot):
        h = n = 0
        for _ in range(len(stats)):
            a, b = stats[rng.randrange(len(stats))]
            h += a
            n += b
        accs.append(h / n)
    accs.sort()
    return accs[int(alpha / 2 * n_boot)], accs[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]


def paired_bootstrap(a: list[dict], b: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Accuracy(b) - accuracy(a) on the same instructions, resampling screenshots."""
    bi = {r["id"]: r for r in b}
    pairs = [(r, bi[r["id"]]) for r in a if r["id"] in bi]
    groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ra, rb in pairs:
        groups[ra["image"]].append((int(bool(ra["hit"])), int(bool(rb["hit"]))))
    g = [(sum(y - x for x, y in v), len(v)) for v in groups.values()]
    diff = sum(d for d, _ in g) / sum(n for _, n in g)
    rng = random.Random(seed)
    ds = []
    for _ in range(n_boot):
        s = n = 0
        for _ in range(len(g)):
            d, k = g[rng.randrange(len(g))]
            s += d
            n += k
        ds.append(s / n)
    ds.sort()
    only_a = sum(1 for ra, rb in pairs if ra["hit"] and not rb["hit"])
    only_b = sum(1 for ra, rb in pairs if rb["hit"] and not ra["hit"])
    return {"n": len(pairs), "diff": diff, "ci": (ds[int(0.025 * n_boot)], ds[min(n_boot - 1, int(0.975 * n_boot))]),
            "only_a": only_a, "only_b": only_b}


def bucket(value: float, bins) -> str:
    for lo, hi, name in bins:
        if lo <= value <= hi:  # first match wins
            return name
    return bins[-1][2]


def mean_center_error(rows: list[dict]) -> float:
    """Mean distance (fraction of screen diagonal) from the predicted point to the target centre; parsed rows only."""
    ds = []
    for r in rows:
        if r["point"] is None:
            continue
        x0, y0, x1, y1 = r["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        px, py = r["point"][0] * r["width"], r["point"][1] * r["height"]
        ds.append(math.hypot(px - cx, py - cy) / math.hypot(r["width"], r["height"]))
    return sum(ds) / len(ds) if ds else float("nan")


def breakdown(rows: list[dict], key) -> dict[str, dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    return {k: {"n": len(v), "acc": accuracy(v)} for k, v in sorted(by.items())}


def summarize(rows: list[dict], n_boot: int = 2000) -> dict:
    lo, hi = bootstrap_ci(rows, n_boot)
    return {
        "n": len(rows), "screenshots": len(_clusters(rows)), "accuracy": accuracy(rows), "ci95": [lo, hi],
        "parse_rate": sum(r["point"] is not None for r in rows) / len(rows),
        "mean_center_error_diag": mean_center_error(rows),
        "by_type": breakdown(rows, lambda r: r["type"]),
        "by_family": breakdown(rows, lambda r: r["family"]),
        "by_density": breakdown(rows, lambda r: bucket(r["n_elements"], DENSITY_BINS)),
        "by_target_size": breakdown(rows, lambda r: bucket(r["target_area_frac"], SIZE_BINS)),
    }


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report_cli(a) -> dict:
    named = {}
    for spec in a.preds:
        name, path = spec.split("=", 1)
        named[name] = load_preds(path)
    out = {name: summarize(rows, a.boot) for name, rows in named.items()}
    print("| run | n | screenshots | click acc | 95% CI | parsed | mean centre err (diag) |")
    print("|---|---:|---:|---:|---|---:|---:|")
    for name, s in out.items():
        print(f"| {name} | {s['n']} | {s['screenshots']} | {_pct(s['accuracy'])} | {_pct(s['ci95'][0])} - {_pct(s['ci95'][1])} "
              f"| {_pct(s['parse_rate'])} | {s['mean_center_error_diag']:.3f} |")
    for dim in ("by_type", "by_density", "by_target_size", "by_family"):
        keys = sorted({k for s in out.values() for k in s[dim]})
        print(f"\n| {dim[3:]} | n | " + " | ".join(out) + " |")
        print("|---|---:|" + "---:|" * len(out))
        for k in keys:
            n = next(s[dim][k]["n"] for s in out.values() if k in s[dim])
            print(f"| {k} | {n} | " + " | ".join(_pct(s[dim][k]["acc"]) if k in s[dim] else "-" for s in out.values()) + " |")
    if a.pair:
        pa = paired_bootstrap(named[a.pair[0]], named[a.pair[1]], a.boot)
        out["paired"] = {"a": a.pair[0], "b": a.pair[1], **pa}
        print(f"\npaired {a.pair[1]} - {a.pair[0]}: {100 * pa['diff']:+.1f} pts (95% CI {100 * pa['ci'][0]:+.1f} to "
              f"{100 * pa['ci'][1]:+.1f}), n={pa['n']}, only {a.pair[0]} right={pa['only_a']}, only {a.pair[1]} right={pa['only_b']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=2))
    return out
