"""Unit tests for the deterministic stages.

These do not need OCR models, so they run in a second and pin down the rules
that are easy to break silently: the schema, the exporter modes, table cells
from a grid, and the relationship evidence rules.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from lens.errors import (
    CorruptImageError,
    ImageTooLargeError,
    ImageTooSmallError,
    UnsupportedFormatError,
)
from lens.ir import (
    BBox,
    Document,
    EngineInfo,
    ImageMeta,
    Region,
    Relationship,
    Table,
    TableCell,
)
from lens.pipeline.classification.classifier import classify
from lens.pipeline.export import markdown as exporter
from lens.pipeline.image_io.loader import load_image
from lens.pipeline.ocr.base import OcrLine
from lens.pipeline.relationships import relations
from lens.pipeline.validation.validator import validate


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
    from lens.config import Limits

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
    from lens.ir import confidence_band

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


def test_unresolved_leader_lines_with_equal_geometry_do_not_crash():
    """Sorting unlinked connectors must never fall through to comparing Regions.

    Two arrows with the same length leaving the same point are a realistic tie
    (merged Hough fragments produce exact duplicates), and tuple sorting used to
    compare the Region objects themselves.
    """
    def line(rid: str) -> Region:
        return Region(
            id=rid, kind="shape", bbox=BBox(x0=0.18, y0=0.07, x1=0.40, y1=0.07),
            attributes={"p0": [0.18, 0.07], "p1": [0.40, 0.07], "length_px": 100.0},
        )

    regions = [
        _text("t1", (0.02, 0.05, 0.18, 0.09), "Nucleus"),
        line("c1"),
        line("c2"),
    ]
    rels, notes = relations.reconstruct(regions, types=["diagram"])
    assert rels == []
    assert len(notes) == 1 and "target is unclear" in notes[0].text


def test_formula_symbols_are_not_leader_line_labels():
    """A formula is not a page of mislabelled arrows.

    OCR of ζ(s) = Σ 1/n^s gives four symbol tokens and a fraction rule. Each
    token used to earn its own "target is unclear" note, so one equation
    produced four uncertainties and a confident "labelled diagram".
    """
    arrow = Region(
        id="c1", kind="shape", bbox=BBox(x0=0.83, y0=0.07, x1=0.95, y1=0.60),
        attributes={"p0": [0.85, 0.07], "p1": [0.95, 0.60], "length_px": 250.0},
    )
    regions = [
        _text("t1", (0.03, 0.03, 0.08, 0.12), "1"),
        _text("t2", (0.45, 0.03, 0.62, 0.13), "ζ(s)"),
        _text("t3", (0.78, 0.03, 0.85, 0.12), "ns"),
        _text("t4", (0.03, 0.80, 0.15, 0.90), "n=1"),
        _obj("o1", (0.45, 0.30, 0.75, 0.60)),
        arrow,
    ]
    rels, notes = relations.reconstruct(regions, types=["diagram"])
    assert rels == []
    assert [n.severity for n in notes] == ["low"]
    assert "formula" in notes[0].text


def test_formula_image_is_not_classified_as_a_labelled_diagram():
    img = Image.new("RGB", (640, 400), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((300, 120, 520, 260), outline=(60, 130, 70), width=4)
    d.line((360, 300, 520, 300), fill=(30, 30, 30), width=4)

    def line(text: str, box: tuple[float, float, float, float]) -> OcrLine:
        x0, y0, x1, y1 = box
        return OcrLine(
            text=text,
            score=0.9,
            bbox=BBox(x0=x0 / 640, y0=y0 / 400, x1=x1 / 640, y1=y1 / 400),
            px_box=box,
        )

    lines = [
        line("1", (30, 20, 50, 50)),
        line("ζ(s)", (300, 20, 380, 55)),
        line("ns", (500, 20, 540, 52)),
        line("n=1", (30, 340, 80, 370)),
    ]
    result = classify(img, lines)
    assert "diagram" not in result.image_types
    assert result.features["wordy_labels"] == 0.0
    assert result.confidence < 0.8, "a symbol-only page should not be confident"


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
    from lens.pipeline.vision import Segment, merge_lines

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
    from lens.pipeline.vision import Segment, merge_lines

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


def test_validator_groups_short_low_confidence_values():
    """Six one-character notes are noise; one grouped note is a warning."""
    doc = _doc()
    for index, value in enumerate(["1", "2", "3", "4", "5", "6"]):
        doc.regions.append(
            Region(
                id=f"num_{index}",
                kind="text",
                bbox=BBox(x0=0.1, y0=0.6 + index * 0.03, x1=0.12, y1=0.62 + index * 0.03),
                text=value,
                confidence=0.5,
            )
        )
    validate(doc)
    grouped = [u for u in doc.uncertainties if "distinct values" in u.text]
    assert len(grouped) == 1
    assert "1, 2, 3, 4, 5, 6" in grouped[0].text
    assert not any("“3”" in u.text for u in doc.uncertainties)
