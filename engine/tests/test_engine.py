"""Unit tests for the deterministic stages.

These do not need OCR models, so they run in a second and pin down the rules
that are easy to break silently: the schema, the exporter modes, table cells
from a grid, and the relationship evidence rules.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

from lvb.errors import (
    CorruptImageError,
    ImageTooLargeError,
    ImageTooSmallError,
    UnsupportedFormatError,
)
from lvb.ir import (
    BBox,
    Document,
    EngineInfo,
    ImageMeta,
    Region,
    Relationship,
    Table,
    TableCell,
)
from lvb.pipeline.export import markdown as exporter
from lvb.pipeline.image_io.loader import load_image
from lvb.pipeline.relationships import relations
from lvb.pipeline.validation.validator import validate


def _png(size=(400, 300), colour="white") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------
# loader
# --------------------------------------------------------------------------


def test_loader_rejects_unsupported_extension():
    with pytest.raises(UnsupportedFormatError):
        load_image(data=b"whatever", filename="notes.txt")


def test_loader_rejects_corrupt_image():
    with pytest.raises(CorruptImageError):
        load_image(data=b"not really a png", filename="broken.png")


def test_loader_rejects_tiny_image():
    with pytest.raises(ImageTooSmallError):
        load_image(data=_png((8, 8)), filename="tiny.png")


def test_loader_normalises_mode_and_reports_meta():
    payload = load_image(data=_png(), filename="shot.png")
    assert payload.meta.width == 400 and payload.meta.height == 300
    assert payload.meta.filename == "shot.png"
    assert payload.work.mode in {"RGB", "L"}


def test_loader_enforces_pixel_limit():
    from lvb.config import Limits

    limits = Limits(max_pixels=1000)
    with pytest.raises(ImageTooLargeError):
        load_image(data=_png((400, 300)), filename="big.png", limits=limits)


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------


def test_bbox_normalises_and_measures():
    box = BBox(x0=-0.2, y0=0.1, x1=1.4, y1=0.9)
    assert box.x0 == 0.0 and box.x1 == 1.0
    assert box.width == pytest.approx(1.0)
    assert box.area == pytest.approx(0.8)


def test_bbox_rejects_inverted_box():
    with pytest.raises(ValueError):
        BBox(x0=0.6, y0=0.1, x1=0.4, y1=0.9)


def test_confidence_band_thresholds():
    from lvb.ir import confidence_band

    assert confidence_band(0.95) == "high"
    assert confidence_band(0.70) == "medium"
    assert confidence_band(0.20) == "needs_review"
    assert confidence_band(None) == "needs_review"


# --------------------------------------------------------------------------
# relationships
# --------------------------------------------------------------------------


def _text(rid: str, box: tuple[float, float, float, float], text: str) -> Region:
    return Region(id=rid, kind="text", bbox=BBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]), text=text)


def _obj(rid: str, box: tuple[float, float, float, float]) -> Region:
    return Region(id=rid, kind="object", bbox=BBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]), label="shape")


def test_no_proximity_relationships_without_evidence():
    """A label next to a shape, with no connector, must not become a fact."""
    regions = [
        _text("t1", (0.05, 0.05, 0.20, 0.09), "Mitochondrion"),
        _obj("o1", (0.25, 0.10, 0.40, 0.20)),
    ]
    rels, notes = relations.reconstruct(regions, types=["diagram"])
    assert rels == []
    assert any("No connector or container" in n.text for n in notes)


def test_leader_line_links_label_to_object_at_its_far_end():
    connector = Region(
        id="c1", kind="shape", bbox=BBox(x0=0.20, y0=0.07, x1=0.30, y1=0.15),
        attributes={"p0": [0.20, 0.07], "p1": [0.30, 0.15], "length_px": 60.0},
    )
    regions = [
        _text("t1", (0.02, 0.05, 0.18, 0.09), "Nucleus"),
        connector,
        _obj("o1", (0.29, 0.13, 0.45, 0.25)),
    ]
    rels, _ = relations.reconstruct(regions, types=["diagram"])
    assert [(r.relation, r.target) for r in rels] == [("points_to", "o1")]


def test_nested_object_is_reported_as_inside():
    regions = [
        _obj("outer", (0.10, 0.10, 0.60, 0.60)),
        _obj("inner", (0.20, 0.20, 0.30, 0.30)),
    ]
    # A large frame (> 0.15 of the image) is deliberately not reported as a
    # container: "the whole page contains it" does not help the reader.
    regions[0].attributes["area_frac"] = 0.10
    regions[1].attributes["area_frac"] = 0.01
    rels, _ = relations.reconstruct(regions, types=["diagram"])
    assert any(r.source == "inner" and r.target == "outer" for r in rels)


def test_no_leader_lines_for_screenshots():
    connector = Region(
        id="c1", kind="shape", bbox=BBox(x0=0.2, y0=0.2, x1=0.3, y1=0.3),
        attributes={"p0": [0.2, 0.2], "p1": [0.3, 0.3], "length_px": 40.0},
    )
    regions = [_text("t1", (0.02, 0.18, 0.18, 0.22), "Save"), connector]
    rels, notes = relations.reconstruct(regions, types=["screenshot"])
    assert rels == [] and notes == []


def test_merge_lines_recovers_the_direction_of_a_staircase_stroke():
    """A shallow arrow reaches Hough as horizontal pieces; merge must see one line.

    If the pieces stay separate, the one nearest the label ends on whatever
    large outline it happens to touch, and a label points at the whole cell
    outline instead of the organelle beside it.
    """
    from lvb.pipeline.vision import Segment, merge_lines

    fragments = []
    for i in range(8):
        x0 = 100 + i * 34
        y0 = 300 - i * 4.8
        fragments.append(Segment(x0, y0, x0 + 40, y0 - 0.2, 40.0, -0.3))

    merged = merge_lines(fragments, angle_tol=3.0, offset_tol=4.0, gap_tol=30.0)
    assert len(merged) == 1
    line = merged[0]
    assert line.length > 250
    assert -8.5 < line.angle < -6.0
    left, right = sorted((line.x0, line.x1))
    assert left < 105 and right > 370


def test_merge_lines_keeps_parallel_strokes_apart():
    """Two separate rules 40 px apart must not become one."""
    from lvb.pipeline.vision import Segment, merge_lines

    merged = merge_lines(
        [
            Segment(100, 100, 400, 100, 300, 0.0),
            Segment(100, 140, 400, 140, 300, 0.0),
        ],
        angle_tol=3.0,
        offset_tol=4.0,
        gap_tol=30.0,
    )
    assert len(merged) == 2


# --------------------------------------------------------------------------
# table
# --------------------------------------------------------------------------


def test_table_cells_index_and_render():
    table = Table(
        id="table_1",
        bbox=BBox(x0=0.1, y0=0.1, x1=0.9, y1=0.5),
        n_rows=2,
        n_cols=2,
        cells=[
            TableCell(row=0, col=0, text="Week"),
            TableCell(row=0, col=1, text="Height"),
            TableCell(row=1, col=0, text="1"),
            TableCell(row=1, col=1, text="4"),
        ],
        header_row=True,
        confidence=0.9,
    )
    doc = Document(
        session_id="s", image=ImageMeta(width=100, height=100, filename="t.png", format="png"),
        engine=EngineInfo(version="0.0.0", ocr_backend="rapidocr"),
        tables=[table],
    )
    body = exporter.render(doc, exporter.MODE_DETAILED)
    assert "| Week | Height |" in body
    assert "| 1    | 4      |" in body


# --------------------------------------------------------------------------
# exporter
# --------------------------------------------------------------------------


def _doc() -> Document:
    return Document(
        session_id="abc",
        image=ImageMeta(width=800, height=600, filename="sample.png", format="png"),
        engine=EngineInfo(version="0.0.0", ocr_backend="rapidocr"),
        image_types=["diagram"],
        type_confidence=0.8,
        regions=[
            Region(id="ln_1", kind="text", bbox=BBox(x0=0.1, y0=0.1, x1=0.4, y1=0.15),
                   text="Cell wall", confidence=0.94),
            Region(id="ln_2", kind="text", bbox=BBox(x0=0.1, y0=0.2, x1=0.4, y1=0.25),
                   text="nucleas", confidence=0.41),
        ],
        relationships=[
            Relationship(source="ln_1", relation="points_to", target="obj_1",
                         confidence=0.9, status="observed", basis="arrow"),
        ],
    )


def test_detailed_mode_has_every_section_and_flags_weak_text():
    body = exporter.render(_doc(), exporter.MODE_DETAILED)
    assert "## Extracted text" in body
    assert "[low-confidence read]" in body
    assert "## Relationships" in body
    assert "Do not invent missing visual details" in body


def test_concise_mode_is_shorter_than_detailed():
    doc = _doc()
    detailed = exporter.render(doc, exporter.MODE_DETAILED)
    concise = exporter.render(doc, exporter.MODE_CONCISE)
    assert len(concise) < len(detailed)
    assert "Image context (concise)" in concise


def test_text_only_mode_is_just_the_text():
    body = exporter.render(_doc(), exporter.MODE_TEXT)
    assert body.startswith("# Extracted text")
    assert "Cell wall" in body
    assert "Relationship" not in body


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        exporter.render(_doc(), "fancy")


def test_token_estimate_scales_with_length():
    assert exporter.token_estimate("") == 0
    short = exporter.token_estimate("one two three")
    long = exporter.token_estimate("one two three " * 200)
    assert 0 < short < long


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def test_validator_drops_zero_area_regions_and_reports():
    doc = _doc()
    doc.regions.append(
        Region(id="bad", kind="text", bbox=BBox(x0=0.5, y0=0.5, x1=0.5, y1=0.5), text="x")
    )
    issues = validate(doc)
    assert any("zero-area" in i for i in issues)
    assert all(r.id != "bad" for r in doc.regions)


def test_validator_drops_dangling_relationships():
    doc = _doc()
    doc.regions.append(_obj("obj_1", (0.6, 0.1, 0.8, 0.3)))
    doc.relationships.append(
        Relationship(source="missing", relation="points_to", target="obj_1",
                     confidence=0.5, status="candidate", basis="geometry")
    )
    issues = validate(doc)
    assert any("missing" in i for i in issues)
    assert len(doc.relationships) == 1


def test_validator_keeps_uncertainties_for_flagged_regions():
    doc = _doc()
    validate(doc)
    assert doc.uncertainties, "low-confidence text must surface as an uncertainty"
