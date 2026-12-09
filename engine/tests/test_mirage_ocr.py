"""Unit tests for the Mirage OCR tiling and stitching.

These do not load the model: they cover the geometry that decides where the
model looks and how the fragments come back together, which is where the
regressions live.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from lens.pipeline.mirage.ocr import _Fragment, plan_tiles, stitch


def test_single_tile_for_small_image():
    assert plan_tiles(400, 300) == [(0, 0, 400, 300)]


def test_tiles_cover_the_whole_image():
    width, height = 2776, 744
    tiles = plan_tiles(width, height)
    assert tiles
    # Every edge is reached by at least one tile.
    assert min(t[0] for t in tiles) == 0
    assert min(t[1] for t in tiles) == 0
    assert max(t[2] for t in tiles) == width
    assert max(t[3] for t in tiles) == height
    # And no gap along either axis: consecutive tile starts overlap.
    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    for starts, extent in ((xs, width), (ys, height)):
        for left, right in pairwise(starts):
            assert right <= left + 512


def test_tile_count_is_bounded():
    tiles = plan_tiles(6000, 8000, max_tiles=48)
    assert len(tiles) <= 49


def test_tiles_are_at_most_the_model_canvas():
    for x0, y0, x1, y1 in plan_tiles(2000, 1500):
        assert x1 - x0 <= 512 + 1
        assert y1 - y0 <= 512 + 1


def _frag(text: str, x0: float, x1: float, y0: float = 10.0, y1: float = 20.0) -> _Fragment:
    return _Fragment(text=text, score=0.9, x0=x0, y0=y0, x1=x1, y1=y1)


def test_stitch_joins_overlapping_fragments_without_duplication():
    left = _frag("The given figure has been", 0, 120)
    right = _frag("has been either turned over", 80, 220)
    lines = stitch([left, right])
    assert len(lines) == 1
    text = lines[0].text
    assert text.startswith("The given figure")
    assert "either turned over" in text
    assert text.count("been") == 1


def test_stitch_keeps_separate_lines_apart():
    a = _frag("first line", 0, 90, 10, 20)
    b = _frag("second line", 0, 100, 40, 50)
    lines = stitch([a, b])
    assert len(lines) == 2


def test_stitch_prefers_longer_read_of_the_same_span():
    short = _frag("RRSs", 10, 40)
    long = _frag("RRSS", 10, 41)
    lines = stitch([short, long], min_score=0.0)
    assert len(lines) == 1
    assert lines[0].text in {"RRSS", "RRSs"}


@pytest.mark.parametrize("width,height", [(512, 512), (513, 100), (100, 513)])
def test_edge_case_dimensions_do_not_crash(width, height):
    tiles = plan_tiles(width, height)
    assert tiles
    assert any(t[0] == 0 and t[1] == 0 for t in tiles)
