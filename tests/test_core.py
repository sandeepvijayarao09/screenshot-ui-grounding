import random

import pytest

from uiground.layouts import ALL_FAMILIES, HELDOUT_FAMILIES, TRAIN_FAMILIES, page_html
from uiground.metrics import bootstrap_ci, bucket, DENSITY_BINS, paired_bootstrap, summarize
from uiground.model import format_target, hit, parse_point, to_target
from uiground.render import make_instructions


def test_families_disjoint():
    assert not set(TRAIN_FAMILIES) & set(HELDOUT_FAMILIES)
    assert len(ALL_FAMILIES) == 12


def test_page_html_deterministic_and_seed_dependent():
    a, vpa = page_html("login", 3)
    b, vpb = page_html("login", 3)
    c, _ = page_html("login", 4)
    assert a == b and vpa == vpb
    assert a != c


@pytest.mark.parametrize("fam", sorted(ALL_FAMILIES))
def test_every_family_has_annotated_elements(fam):
    html, _ = page_html(fam, 0)
    assert html.count('data-t="') >= 3


def test_parse_point_formats():
    assert parse_point("(500, 250)") == (0.5, 0.25)
    assert parse_point("x=0.5, y=0.25") == (0.5, 0.25)
    assert parse_point("[100, 100, 300, 200]") == (0.2, 0.15)  # box -> centre
    assert parse_point("Click the button") is None
    assert parse_point("(1500, 20)") is None  # off-screen


def test_target_roundtrip_hits_box():
    bbox, w, h = [100, 40, 180, 70], 1024, 640
    x, y = to_target(bbox, w, h)
    assert format_target(x, y) == f"({x}, {y})"
    assert hit(parse_point(format_target(x, y)), bbox, w, h)
    assert not hit((0.9, 0.9), bbox, w, h)
    assert not hit(None, bbox, w, h)


def test_instructions_skip_ambiguous_targets():
    els = [{"type": "button", "desc": "Save", "bbox": [0, 0, 10, 10]},
           {"type": "link", "desc": "save", "bbox": [20, 0, 30, 10]},
           {"type": "icon", "desc": "search", "bbox": [40, 0, 50, 10]}]
    out = make_instructions(els, random.Random(0), 5)
    assert [o["desc"] for o in out] == ["search"]
    assert "search" in out[0]["instruction"]


def _rows(hits, per_image=3):
    return [{"id": str(i), "image": f"im{i // per_image}", "hit": h, "type": "button", "family": "f",
             "n_elements": 12, "target_area_frac": 0.003, "point": (0.5, 0.5), "bbox": [0, 0, 10, 10],
             "width": 100, "height": 100} for i, h in enumerate(hits)]


def test_bootstrap_ci_brackets_accuracy():
    rows = _rows([True] * 60 + [False] * 40)
    lo, hi = bootstrap_ci(rows, 500)
    assert lo < 0.6 < hi
    assert summarize(rows, 200)["accuracy"] == 0.6


def test_paired_bootstrap_sign():
    a = _rows([False] * 50 + [True] * 50)
    b = _rows([True] * 90 + [False] * 10)
    p = paired_bootstrap(a, b, 500)
    assert p["diff"] == pytest.approx(0.4)
    assert p["ci"][0] > 0
    assert p["only_b"] == 50 and p["only_a"] == 10


def test_density_buckets():
    assert bucket(4, DENSITY_BINS).startswith("sparse")
    assert bucket(12, DENSITY_BINS).startswith("medium")
    assert bucket(24, DENSITY_BINS).startswith("dense")
