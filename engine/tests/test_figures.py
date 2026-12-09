"""Tests for drawn-figure and marker analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lens.pipeline.diagrams.figures import _sector, find_figure_panels

PRIVATE = Path(__file__).resolve().parents[2] / "samples" / "private" / "math_rotation.png"


@pytest.mark.parametrize(
    "angle,expected",
    [
        (0, "right"),
        (45, "bottom-right"),
        (90, "bottom"),
        (135, "bottom-left"),
        (180, "left"),
        (225, "top-left"),
        (270, "top"),
        (315, "top-right"),
        (-90, "top"),
    ],
)
def test_sector_mapping(angle, expected):
    assert _sector(angle) == expected


def test_text_page_has_no_figures():
    img = Image.fromarray(np.full((400, 600, 3), 255, np.uint8))
    assert find_figure_panels(img) == []


@pytest.mark.skipif(not PRIVATE.exists(), reason="private acceptance image not available")
def test_math_rotation_markers():
    """The acceptance case: five hexagrams with a circle and a cross each."""
    from lens.pipeline.diagrams.figures import extract_figures

    img = Image.open(PRIVATE).convert("RGB")
    figures, notes = extract_figures(img)

    assert len(figures) == 5
    assert all(fig.point_count == 5 for fig in figures)

    expected = [
        {"circle": "left", "cross": "top"},
        {"circle": "bottom-right", "cross": "top-right"},
        {"circle": "top-right", "cross": "top-left"},
        {"circle": "top-left", "cross": "top-right"},
        {"circle": "right", "cross": "bottom"},
    ]
    for fig, want in zip(figures, expected):
        got = {m.kind: m.position for m in fig.markers}
        assert got == want, f"{got} != {want}"

    # The crosses are more uncertain than the circles; do not claim otherwise.
    for fig in figures:
        by_kind = {m.kind: (m.confidence or 0) for m in fig.markers}
        assert by_kind["circle"] > by_kind["cross"]
    assert notes == []
