"""Model loading, prompt formatting, click-point parsing and generation for small VLMs (SmolVLM family)."""
from __future__ import annotations

import re
from pathlib import Path

import torch
from PIL import Image

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_EDGE = 1024  # processor longest_edge: 1024 -> 2x2 tiles + global image = 5 x 64 visual tokens

PROMPT = ("You are looking at a screenshot of a web app. Instruction: {instruction}\n"
          "Where should the mouse click? Answer only with the point as (x, y), where x and y are integers from 0 to "
          "999 measured relative to the screenshot width and height (0,0 = top-left).")


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_target(bbox: list[float], width: int, height: int) -> tuple[int, int]:
    """Training target = box centre in the 0-999 grid."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    return min(999, max(0, int(cx * 1000))), min(999, max(0, int(cy * 1000)))


def format_target(x: int, y: int) -> str:
    return f"({x}, {y})"


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_point(text: str) -> tuple[float, float] | None:
    """Parse the first two numbers as a point; returns normalised (x, y) in [0, 1] or None.

    Accepts the trained "(x, y)" 0-999 format, 0-1 floats, and 4-number boxes (uses the box centre).
    """
    nums = [float(n) for n in _NUM.findall(text)]
    if len(nums) < 2:
        return None
    if len(nums) >= 4 and nums[2] > nums[0] and nums[3] > nums[1]:
        x, y = (nums[0] + nums[2]) / 2, (nums[1] + nums[3]) / 2
    else:
        x, y = nums[0], nums[1]
    scale = 1.0 if (x <= 1.0 and y <= 1.0) else 1000.0
    x, y = x / scale, y / scale
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return x, y


def hit(point: tuple[float, float] | None, bbox: list[float], width: int, height: int) -> bool:
    if point is None:
        return False
    px, py = point[0] * width, point[1] * height
    x0, y0, x1, y1 = bbox
    return x0 <= px <= x1 and y0 <= py <= y1


def load(model_id: str = DEFAULT_MODEL, adapter: str | None = None, device: str | None = None,
         image_edge: int | None = None, dtype: torch.dtype | None = None):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = pick_device(device)
    dtype = dtype or (torch.bfloat16 if device != "cpu" else torch.float32)
    processor = AutoProcessor.from_pretrained(model_id)
    edge = image_edge or DEFAULT_EDGE
    processor.image_processor.size = {"longest_edge": edge}
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()
    return model, processor, device


def chat_prompt(processor, instruction: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": PROMPT.format(instruction=instruction)}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


@torch.no_grad()
def predict(model, processor, device: str, images: list[Image.Image], instructions: list[str],
            max_new_tokens: int = 16) -> list[str]:
    prompts = [chat_prompt(processor, ins) for ins in instructions]
    processor.tokenizer.padding_side = "left"
    inputs = processor(text=prompts, images=[[im] for im in images], return_tensors="pt", padding=True).to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return [t.strip() for t in processor.batch_decode(gen, skip_special_tokens=True)]


def open_image(data_dir: Path, split: str, rel: str) -> Image.Image:
    return Image.open(data_dir / split / rel).convert("RGB")
