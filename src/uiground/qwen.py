"""Zero-shot reference: Qwen2.5-VL (pre-trained with grounding data) asked for a JSON bbox in resized-image pixels."""
from __future__ import annotations

import re

import torch
from PIL import Image

PROMPT = ('In this screenshot of a web app, find the UI element to interact with for the instruction: "{instruction}". '
          'Output its bbox coordinates in JSON format.')

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def load(model_id: str, device: str, max_pixels: int = 1024 * 28 * 28):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    return model, proc


def parse(text: str, w: int, h: int) -> tuple[float, float] | None:
    """Centre of the first bbox_2d (or first point) in resized-pixel coordinates -> normalised [0, 1]."""
    m = re.search(r"bbox_2d\"?\s*:\s*\[([^\]]*)\]", text) or re.search(r"\[([^\[\]]*)\]", text)
    nums = [float(x) for x in _NUM.findall(m.group(1) if m else text)]
    if len(nums) >= 4:
        x, y = (nums[0] + nums[2]) / 2, (nums[1] + nums[3]) / 2
    elif len(nums) >= 2:
        x, y = nums[0], nums[1]
    else:
        return None
    x, y = x / w, y / h
    return (x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None


@torch.no_grad()
def predict(model, proc, device: str, images: list[Image.Image], instructions: list[str]) -> list[tuple[str, tuple | None]]:
    msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instruction=i)}]}]
            for i in instructions]
    texts = [proc.apply_chat_template(m, add_generation_prompt=True) for m in msgs]
    proc.tokenizer.padding_side = "left"
    inputs = proc(text=texts, images=images, return_tensors="pt", padding=True).to(device)
    out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    gen = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    res = []
    for k, g in enumerate(gen):
        _, gh, gw = inputs["image_grid_thw"][k].tolist()
        res.append((g.strip(), parse(g, gw * 14, gh * 14)))
    return res
