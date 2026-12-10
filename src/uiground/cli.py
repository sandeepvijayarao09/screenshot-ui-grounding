"""uiground CLI: gen | eval | train | report | examples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="uiground")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="render the synthetic screenshot dataset")
    g.add_argument("--out", default="data")
    g.add_argument("--train-per-family", type=int, default=250)
    g.add_argument("--test-per-family", type=int, default=60)
    g.add_argument("--k-train", type=int, default=6, help="instructions per training screenshot")
    g.add_argument("--k-test", type=int, default=3, help="instructions per test screenshot")

    ev = sub.add_parser("eval", help="predict click points and score them")
    ev.add_argument("--data", default="data")
    ev.add_argument("--split", default="test_heldout")
    ev.add_argument("--model", default="HuggingFaceTB/SmolVLM-256M-Instruct")
    ev.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for zero-shot)")
    ev.add_argument("--baseline", choices=["random", "center"], default=None, help="non-model reference baselines")
    ev.add_argument("--prompt", choices=["finetune", "zeroshot"], default=None)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--out", required=True, help="predictions jsonl")
    ev.add_argument("--device", default=None)
    ev.add_argument("--image-edge", type=int, default=None)

    tr = sub.add_parser("train", help="LoRA fine-tune")
    tr.add_argument("--data", default="data")
    tr.add_argument("--model", default="HuggingFaceTB/SmolVLM-256M-Instruct")
    tr.add_argument("--out", default="runs/lora")
    tr.add_argument("--steps", type=int, default=1500)
    tr.add_argument("--batch", type=int, default=8)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--rank", type=int, default=16)
    tr.add_argument("--vision-lora", action="store_true", help="also put LoRA on the vision encoder")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default=None)
    tr.add_argument("--image-edge", type=int, default=None)
    tr.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    tr.add_argument("--limit", type=int, default=None)

    rp = sub.add_parser("report", help="accuracy + bootstrap CIs + breakdowns for prediction files")
    rp.add_argument("preds", nargs="+", help="name=path.jsonl")
    rp.add_argument("--pair", nargs=2, metavar=("A", "B"), help="paired bootstrap B - A")
    rp.add_argument("--boot", type=int, default=2000)
    rp.add_argument("--json", default=None)

    ex = sub.add_parser("examples", help="draw predicted vs target boxes for failures")
    ex.add_argument("--data", default="data")
    ex.add_argument("--preds", required=True)
    ex.add_argument("--out", default="docs/failures")
    ex.add_argument("--n", type=int, default=8)

    lc = sub.add_parser("leakcheck", help="verify the split is leak-free and write results/split_report.json")
    lc.add_argument("--data", default="data")
    lc.add_argument("--out", default="results/split_report.json")

    a = ap.parse_args(argv)
    if a.cmd == "gen":
        from .render import render_split
        out = Path(a.out)
        counts = {
            "train": render_split("train", out, a.train_per_family, a.k_train),
            "test_seen": render_split("test_seen", out, a.test_per_family, a.k_test),
            "test_heldout": render_split("test_heldout", out, a.test_per_family, a.k_test),
        }
        (out / "summary.json").write_text(json.dumps(counts, indent=2))
        print(json.dumps(counts))
    elif a.cmd == "eval":
        from .evaluate import run_eval
        run_eval(a)
    elif a.cmd == "train":
        from .train import train
        train(a)
    elif a.cmd == "report":
        from .metrics import report_cli
        report_cli(a)
    elif a.cmd == "leakcheck":
        from .leakcheck import main as lc_main
        lc_main(a.data, a.out)
    elif a.cmd == "examples":
        from .viz import draw_failures
        draw_failures(Path(a.data), Path(a.preds), Path(a.out), a.n)


if __name__ == "__main__":
    main()
