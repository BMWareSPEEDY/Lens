"""Stage 5c - diagrams: objects, connectors, and false-text detection.

The unit of work is: what visual *things* exist, and which text is attached to
them. Labels are never linked to objects by proximity alone - there must be a
leader line or containment - because a wrong link is worse than a missing one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from lens.ir import BBox, Region
from lens.pipeline import vision

NAMED_COLOURS = {
    "green": (70, 140, 70),
    "light green": (150, 200, 150),
    "blue": (70, 110, 200),
    "light blue": (170, 200, 235),
    "red": (200, 70, 70),
    "orange": (230, 150, 60),
    "yellow": (220, 200, 90),
    "purple": (140, 90, 170),
    "grey": (140, 140, 140),
    "black": (40, 40, 40),
}

# Glyphs that OCR happily "reads" out of circles, brackets and cell outlines.
FALSE_TEXT_GLYPHS = set("Oo0QCD()[]{}|._-—~")


@dataclass
class DiagramExtraction:
    objects: list[Region] = field(default_factory=list)
    connectors: list[Region] = field(default_factory=list)
    text_inside: list[tuple[str, str]] = field(default_factory=list)
    false_text: list[str] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)


def _colour_name(rgb: tuple[int, int, int]) -> str:
    best, dist = "grey", 1e9
    for name, ref in NAMED_COLOURS.items():
        d = sum((a - b) ** 2 for a, b in zip(rgb, ref))
        if d < dist:
            best, dist = name, d
    return best


def _describe(circularity: float, aspect: float, outline: bool = False,
              area_frac: float = 0.0, extent: float = 0.0) -> str:
    roundness = min(aspect, 1 / aspect) if aspect > 0 else 0.0
    if outline and area_frac > 0.15:
        return "large outlined boundary"
    # How much of its box the contour fills separates the shape families: an
    # ellipse sits near pi/4 (0.79), a rectangle near 1.0. Doing this before
    # looking at aspect is what keeps an elongated chloroplast an oval and a
    # square tile a square on a non-square page.
    if extent >= 0.86:
        if 0.92 <= aspect <= 1.09:
            return "outlined square" if outline else "square"
        if roundness >= 0.55:
            return "rounded outlined region" if outline else "rounded structure"
    elif extent >= 0.65:
        return "oval outlined region" if outline else "oval structure"
    if roundness >= 0.72:
        return "oval outlined region" if outline else "oval structure"
    if roundness >= 0.55:
        return "rounded outlined region" if outline else "rounded structure"
    if outline:
        return "outlined region"
    if aspect > 2.2:
        return "elongated region"
    if aspect < 0.45:
        return "tall region"
    return "filled region"


def extract_diagram(
    img: Image.Image,
    regions: list[Region],
    *,
    types: list[str],
) -> DiagramExtraction:
    if "diagram" not in types and "screenshot" not in types and "worksheet" not in types and "document" not in types:
        return DiagramExtraction()

    w, h = img.size
    out = DiagramExtraction()

    shapes = vision.filled_shapes(img, max_area_frac=0.60)
    candidates: list[tuple[dict, Region]] = []
    for s in shapes:
        x, y, cw, ch = s["bbox"]
        aspect = cw / max(1.0, ch)
        bbox = BBox(x0=x / w, y0=y / h, x1=(x + cw) / w, y1=(y + ch) / h)
        # A shape that fills nearly the whole frame is the page, not an object.
        if bbox.area > 0.6:
            continue
        candidates.append((s, bbox))

    # Merge duplicates: thresholding often produces the outer stroke and the
    # inner stroke of the same drawn shape as two contours.
    merged: list[tuple[dict, BBox]] = []
    for s, bbox in sorted(candidates, key=lambda c: -c[1].area):
        dup = False
        for kept_s, kept_box in merged:
            if bbox.iou(kept_box) > 0.55:
                dup = True
                break
            inside = _containment(kept_box, bbox)
            same_colour = sum(
                (a - b) ** 2 for a, b in zip(s["colour"], kept_s["colour"])
            ) < 70 ** 2
            # Only a *same-size* duplicate is merged. A small shape inside a big
            # one is a genuine nested object (nucleus inside a cell), not a
            # second contour of the same outline.
            if inside > 0.90 and same_colour and bbox.area > 0.55 * kept_box.area:
                dup = True
                break
        if not dup:
            merged.append((s, bbox))

    # Drop blobs that are really text: a text line can survive as one contour.
    text_boxes = [r.bbox for r in regions if r.kind == "text" and (r.text or "").strip()]
    for s, bbox in merged:
        if bbox.area <= 0.02:
            covered = 0.0
            for tb in text_boxes:
                ix0, iy0 = max(bbox.x0, tb.x0), max(bbox.y0, tb.y0)
                ix1, iy1 = min(bbox.x1, tb.x1), min(bbox.y1, tb.y1)
                covered += max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if bbox.area > 0 and covered / bbox.area > 0.5:
                continue
        # Aspect must come from pixels: normalised coordinates are relative to
        # two different page dimensions, so a square tile looks oval on a 4:3
        # page and a circle looks square on a very wide one.
        cw_px, ch_px = s["bbox"][2], s["bbox"][3]
        aspect = cw_px / max(1.0, ch_px)
        label = _describe(s["circularity"], aspect, outline=s.get("outline", False),
                          area_frac=s["area_frac"], extent=s.get("extent", 0.0))
        colour = _colour_name(s["colour"])
        out.objects.append(
            Region(
                id=f"obj_{len(out.objects) + 1}",
                kind="object",
                bbox=bbox,
                label=f"{colour} {label}",
                confidence=0.75 if s["area_frac"] > 0.01 else 0.55,
                source="shapes",
                attributes={
                    "colour_rgb": list(s["colour"]),
                    "circularity": round(s["circularity"], 3),
                    "area_frac": round(s["area_frac"], 4),
                    "outline": s.get("outline", False),
                },
            )
        )

    # Leader lines / callouts: mid-length segments that are not page rules,
    # text strokes, or the outline of a shape we already detected.
    segs = vision.merge_lines(
        vision.ink_segments(img, min_len_px=max(16, int(min(w, h) * 0.02))),
        angle_tol=3.0,
        offset_tol=4.0,
        gap_tol=30.0,
    )
    text_box_list = [r.bbox for r in regions if r.kind == "text" and (r.text or "").strip()]
    object_boxes = [
        o.bbox for o in out.objects
        if float(o.attributes.get("area_frac", 1.0)) < 0.15
    ]
    for seg in segs:
        if seg.length < 20 or seg.length > 0.75 * max(w, h):
            continue
        x0, y0, x1, y1 = seg.x0 / w, seg.y0 / h, seg.x1 / w, seg.y1 / h
        bbox = BBox(x0=min(x0, x1), y0=min(y0, y1), x1=max(x0, x1), y1=max(y0, y1))
        # Ignore segments glued to the frame edge: page borders, UI bars.
        if bbox.width > 0.9 or bbox.height > 0.9:
            continue

        samples = [
            (x0 + (x1 - x0) * t / 6, y0 + (y1 - y0) * t / 6) for t in range(7)
        ]
        # Strokes inside a text line are letter shapes, not callouts.
        if sum(any(tb.contains_point(px, py, pad=0.002) for tb in text_box_list)
               for px, py in samples) >= 5:
            continue
        # Strokes that run along a detected shape are that shape's own outline.
        if sum(any(ob.contains_point(px, py, pad=0.002) for ob in object_boxes)
               for px, py in samples) >= 5:
            continue
        out.connectors.append(
            Region(
                id=f"con_{len(out.connectors) + 1}",
                kind="shape",
                bbox=bbox,
                label="line segment",
                confidence=0.8,
                source="segments",
                attributes={
                    "p0": [round(x0, 4), round(y0, 4)],
                    "p1": [round(x1, 4), round(y1, 4)],
                    "angle_deg": round(seg.angle, 1),
                    "length_px": round(seg.length, 1),
                },
            )
        )

    # Text enclosed by an object box: a label *inside* a shape.
    for r in regions:
        if r.kind != "text" or not (r.text or "").strip():
            continue
        for obj in out.objects:
            if obj.bbox.area > 0 and _containment(obj.bbox, r.bbox) > 0.85:
                out.text_inside.append((r.id, obj.id))
                break

    # OCR sometimes reads a drawn circle as the letter O. Flag it, don't print it.
    for r in regions:
        if r.kind != "text" or not (r.text or "").strip():
            continue
        text = (r.text or "").strip()
        if len(text) > 2:
            continue
        if not set(text) <= FALSE_TEXT_GLYPHS:
            continue
        overlapping = [o for o in out.objects if o.bbox.iou(r.bbox) > 0.45]
        if not overlapping:
            continue
        obj = max(overlapping, key=lambda o: o.bbox.iou(r.bbox))
        if r.bbox.area / max(1e-9, obj.bbox.area) > 0.35:
            out.false_text.append(r.id)
            obj.attributes["ocr_misread_as"] = text
            out.uncertainties.append(
                f"The characters “{text}” were read out of a drawn shape "
                f"({obj.label}), so they are treated as graphics, not text."
            )

    if out.objects and len(out.objects) > 40:
        out.uncertainties.append(
            "This image contains many separate shapes; the object list may include "
            "decorative elements."
        )
    return out


def _containment(outer: BBox, inner: BBox) -> float:
    ix0, iy0 = max(outer.x0, inner.x0), max(outer.y0, inner.y0)
    ix1, iy1 = min(outer.x1, inner.x1), min(outer.y1, inner.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / max(1e-9, inner.area)
