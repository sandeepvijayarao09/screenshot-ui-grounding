"""LoRA fine-tuning of a small VLM to emit "(x, y)" click points for UI instructions."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image

from .model import DEFAULT_EDGE, chat_prompt, format_target, pick_device, to_target
from .render import load as load_records

TEXT_TARGETS = r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
VISION_TARGETS = r".*vision_model.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$"
END = "<end_of_utterance>"


class Collator:
    """Builds a right-padded batch whose labels cover only the answer tokens."""

    def __init__(self, processor, data_dir: Path):
        self.p = processor
        self.data_dir = data_dir

    def answer(self, r: dict) -> str:
        return " " + format_target(*to_target(r["bbox"], r["width"], r["height"])) + END

    def __call__(self, batch: list[dict]) -> dict:
        tok = self.p.tokenizer
        tok.padding_side = "right"
        texts = [chat_prompt(self.p, r["instruction"]) + self.answer(r) for r in batch]
        ims = [[Image.open(self.data_dir / "train" / r["image"]).convert("RGB")] for r in batch]
        enc = self.p(text=texts, images=ims, return_tensors="pt", padding=True, pad_to_multiple_of=32)
        labels = torch.full_like(enc["input_ids"], -100)
        lengths = enc["attention_mask"].sum(1)
        for i, r in enumerate(batch):
            n = len(tok(self.answer(r), add_special_tokens=False)["input_ids"])
            end = int(lengths[i])
            labels[i, end - n:end] = enc["input_ids"][i, end - n:end]
        enc["labels"] = labels
        return dict(enc)


def build_model(model_id: str, rank: int, vision_lora: bool, device: str, dtype: str = "bf16",
                image_edge: int | None = None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    proc.image_processor.size = {"longest_edge": image_edge or DEFAULT_EDGE}
    # Frozen base in bf16 (about 2x faster on MPS); LoRA + connector weights are kept in fp32 for the optimiser.
    base_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=base_dtype)
    target = f"({TEXT_TARGETS})|({VISION_TARGETS})" if vision_lora else TEXT_TARGETS
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=target,
                     modules_to_save=["connector"])
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.to(device)
    return model, proc


def lr_at(step: int, total: int, base: float, warmup: int = 50) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))


def train(a) -> dict:
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = pick_device(a.device)
    data = Path(a.data)
    recs = load_records(data, "train")
    if a.limit:
        recs = recs[: a.limit]
    model, proc = build_model(a.model, a.rank, a.vision_lora, device, a.dtype, a.image_edge)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[train] {len(recs)} examples, trainable {n_train / 1e6:.2f}M / {n_all / 1e6:.1f}M params, device={device}", flush=True)

    loader = torch.utils.data.DataLoader(recs, batch_size=a.batch, shuffle=True, collate_fn=Collator(proc, data),
                                         num_workers=4, persistent_workers=True, drop_last=True,
                                         generator=torch.Generator().manual_seed(a.seed))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")
    model.train()
    step, t0, ema = 0, time.time(), None
    while step < a.steps:
        for batch in loader:
            if step >= a.steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            if a.dtype == "bf16":
                batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.steps, a.lr)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(a.dtype == "bf16")):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            lv = loss.item()
            ema = lv if ema is None else 0.95 * ema + 0.05 * lv
            if step % 10 == 0 or step == 1:
                rec = {"step": step, "loss": round(lv, 4), "ema": round(ema, 4), "lr": opt.param_groups[0]["lr"],
                       "elapsed_s": round(time.time() - t0, 1)}
                if device == "mps":
                    # variable-length batches make the MPS allocator cache grow without bound (16 GB by step 80
                    # in the first attempt, which pushed the Mac into swap); release cached blocks regularly.
                    torch.mps.empty_cache()
                    rec["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step % 50 == 0 or step == 1:
                    print(f"[train] {rec}", flush=True)
            if step % 500 == 0 and step < a.steps:
                model.save_pretrained(out / f"ckpt-{step}")
    model.save_pretrained(out)
    summary = {"steps": step, "batch": a.batch, "examples_seen": step * a.batch, "lr": a.lr, "rank": a.rank,
               "vision_lora": a.vision_lora, "trainable_params": n_train, "total_params": n_all,
               "final_loss_ema": ema, "train_seconds": round(time.time() - t0, 1), "device": device,
               "train_examples": len(recs), "model": a.model}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return summary
