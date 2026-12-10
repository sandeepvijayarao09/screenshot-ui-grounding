"""CI guard: recomputing the report from committed predictions must reproduce the RESULTS.md headline.

Usage: python scripts/check_results.py report.json
"""
from __future__ import annotations

import json
import sys

# Headline numbers in RESULTS.md (held-out layouts, n=900 instructions on 300 screenshots).
EXPECTED = {"zeroshot": 0.0, "lora": 62 / 900}


def main(path: str) -> None:
    rep = json.loads(open(path).read())
    bad = []
    for name, acc in EXPECTED.items():
        got = rep[name]["accuracy"]
        if abs(got - acc) > 1e-9 or rep[name]["n"] != 900:
            bad.append(f"{name}: accuracy {got:.4f} n={rep[name]['n']} (expected {acc:.4f}, n=900)")
    p = rep.get("paired")
    if not p or p["only_b"] != 62 or p["only_a"] != 0 or not p["ci"][0] > 0:
        bad.append(f"paired lora - zeroshot changed: {p}")
    if bad:
        print("RESULTS MISMATCH:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print(f"ok: zeroshot {EXPECTED['zeroshot']:.1%}, lora {EXPECTED['lora']:.1%}, paired CI {p['ci'][0]:+.3f}..{p['ci'][1]:+.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
