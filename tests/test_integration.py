"""Integration: render real pages with Playwright and check the boxes; check label masking with the real processor."""
import json
from pathlib import Path

import pytest

from uiground.render import load, render_split


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    n = render_split("test_heldout", out, n_per_family=1, k_per_image=3)
    render_split("train", out, n_per_family=1, k_per_image=2)
    return out, n


def test_render_boxes_inside_viewport(tiny):
    out, n = tiny
    recs = load(out, "test_heldout")
    assert n == len(recs) > 0
    for r in recs:
        x0, y0, x1, y1 = r["bbox"]
        assert 0 <= x0 < x1 <= r["width"] and 0 <= y0 < y1 <= r["height"]
        assert (out / "test_heldout" / r["image"]).exists()
        assert r["family"] in {"admin", "calendar", "checkout", "music"}


def test_collator_labels_only_answer(tiny):
    pytest.importorskip("transformers")
    from transformers import AutoProcessor
    from uiground.train import Collator
    try:
        proc = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct")
    except Exception as e:  # offline CI without the processor files
        pytest.skip(f"processor unavailable: {e}")
    proc.image_processor.size = {"longest_edge": 512}
    out, _ = tiny
    recs = load(out, "train")[:2]
    col = Collator(proc, out)
    b = col(recs)
    for i, r in enumerate(recs):
        lab = b["labels"][i]
        assert proc.tokenizer.decode(lab[lab != -100]) == col.answer(r)
