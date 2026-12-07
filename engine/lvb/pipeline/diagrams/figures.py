"""Figure panels: a drawn shape plus the small markers attached to it.

Reasoning worksheets ask questions like "which option is the given figure
rotated?". Answering one needs three facts: what the figure is, which markers
sit on it, and where those markers sit relative to the figure's centre.

A captioning model can name the figure ("six-pointed star") but not measure the
marker positions reliably. Geometry can measure them but cannot name the shape.
This module uses both: Mirage names the figure when it is available, and contour
geometry locates the markers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from lvb.ir import BBox, FigureInfo, FigureMarker
from lvb.pipeline import vision

# Marker outlines are small loops. The thresholds are relative to the figure's
# own size, so the analyser works on a phone photo and a screenshot alike.
_MIN_MARKER_FRAC = 0.004      # of the figure's area
_MAX_MARKER_FRAC = 0.22
_CIRCLE_MIN_ROUNDNESS = 0.78

_FIGURE_CHOICES = [
    "six-pointed star",
    "five-pointed star",
    "four-pointed star",
    "triangle",
    "square",
    "circle",
    "other",
]


def _sector(angle_deg: float) -> str:
    a = angle_deg % 360.0
    if 22.5 <= a < 67.5:
        return "bottom-right"
    if 67.5 <= a < 112.5:
        return "bottom"
    if 112.5 <= a < 157.5:
        return "bottom-left"
    if 157.5 <= a < 202.5:
        return "left"
    if 202.5 <= a < 247.5:
        return "top-left"
    if 247.5 <= a < 292.5:
        return "top"
    if 292.5 <= a < 337.5:
        return "top-right"
    return "right"


@dataclass
class _Marker:
    kind: str
    angle: float
    position: str
    box: tuple[int, int, int, int]
    score: float


@dataclass
class _Panel:
    box: tuple[int, int, int, int]
    point_count: int | None = None
    markers: list[_Marker] = field(default_factory=list)
    confidence: float = 0.0


def _figure_centre_and_radius(
    contours: list[np.ndarray], hierarchy: np.ndarray
) -> tuple[float, float, float, np.ndarray, list[np.ndarray]] | None:
    """Find the outer figure, its largest interior loop, and the figure radius."""
    externals = [
        (i, c) for i, c in enumerate(contours) if hierarchy[0][i][3] == -1
    ]
    if not externals:
        return None
    _, outer = max(externals, key=lambda item: cv2.contourArea(item[1]))
    outer_area = cv2.contourArea(outer)
    if outer_area <= 0:
        return None

    holes = [
        c
        for i, c in enumerate(contours)
        if hierarchy[0][i][3] != -1 and cv2.contourArea(c) > max(60.0, 0.004 * outer_area)
    ]
    if not holes:
        return None
    central = max(holes, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(central)
    cx, cy = x + bw / 2.0, y + bh / 2.0

    points = outer.reshape(-1, 2)
    radius = float(np.max(np.hypot(points[:, 0] - cx, points[:, 1] - cy)))
    if radius <= 4:
        return None
    return cx, cy, radius, outer, holes


def _analyse_panel(img: Image.Image, box: tuple[int, int, int, int]) -> _Panel | None:
    x0, y0, x1, y1 = box
    crop_img = img.crop((x0, y0, x1, y1))
    ink = vision.ink_mask(crop_img)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Drop the panel border so it cannot be mistaken for the figure.
    ink[:2, :] = 0
    ink[-2:, :] = 0
    ink[:, :2] = 0
    ink[:, -2:] = 0
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None
    found = _figure_centre_and_radius(contours, hierarchy)
    if found is None:
        return None
    cx, cy, radius, outer, holes = found

    panel = _Panel(box=box)

    # Point count from the central loop: a hexagram encloses a hexagon, a
    # pentagram a pentagon. Approximating the hull is steadier than counting
    # the jagged outer stroke, which the attached markers distort.
    central = max(holes, key=cv2.contourArea)
    hull = cv2.convexHull(central)
    approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
    if 4 <= len(approx) <= 8:
        panel.point_count = len(approx)

    circle: _Marker | None = None
    for hole in holes:
        if hole is central:
            continue
        area = cv2.contourArea(hole)
        if area < _MIN_MARKER_FRAC * cv2.contourArea(outer) or area > _MAX_MARKER_FRAC * cv2.contourArea(outer):
            continue
        bx, by, bw, bh = cv2.boundingRect(hole)
        mx, my = bx + bw / 2.0, by + bh / 2.0
        dist = float(np.hypot(mx - cx, my - cy))
        if dist < 0.25 * radius:
            continue
        angle = float(np.degrees(np.arctan2(my - cy, mx - cx)))
        perimeter = cv2.arcLength(hole, True)
        if perimeter <= 0:
            continue
        roundness = 4 * np.pi * area / (perimeter * perimeter)
        aspect = bw / max(1.0, bh)
        if roundness > _CIRCLE_MIN_ROUNDNESS and 0.7 < aspect < 1.4:
            marker = _Marker("circle", angle, _sector(angle), (bx, by, bw, bh), roundness)
            if circle is None or marker.score > circle.score:
                circle = marker

    # The cross is not a closed loop: it sits across the figure's outline, so
    # its stroke merges into the figure and it never appears as a hole. It is
    # found instead from its shaded fill, which the figure's own lines cut into
    # two or three short arms clustered around one radial direction.
    cross = _find_cross(np.asarray(crop_img), cx, cy, radius)

    panel.markers = [m for m in (circle, cross) if m is not None]
    panel.confidence = 0.8 if panel.markers else 0.55
    return panel


def _fill_mask(crop: np.ndarray) -> np.ndarray:
    """Mask of light shaded fills: not the white page, not the dark strokes.

    Worksheet figures often shade small regions (star points, markers) with a
    pale tint. That tint survives anti-aliasing better than a colour match: it
    only has to be light, not white, and slightly chromatic.
    """
    arr = crop.astype(np.int16)
    luma = arr.mean(axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    return ((luma > 195) & (luma < 250) & (chroma >= 6)).astype(np.uint8)


def _find_cross(
    crop: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
) -> _Marker | None:
    """Locate a cross-shaped marker from its shaded fill.

    A cross drawn across a figure's outline merges into the figure's stroke, so
    it has no closed loop of its own. Its fill, however, is cut by the figure's
    lines into two or three short arms. Those arms are much smaller than the
    figure's own shaded regions and cluster around one radial direction, which
    is the cross's position.
    """
    fill = _fill_mask(crop)
    count, _, stats, cents = cv2.connectedComponentsWithStats(fill, 8)
    radius = max(radius, 1.0)
    comps: list[tuple[int, float, float, float, int]] = []
    for k in range(1, count):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        mx, my = float(cents[k][0]), float(cents[k][1])
        dist = float(np.hypot(mx - cx, my - cy))
        if not (0.30 * radius <= dist <= 1.30 * radius):
            continue
        comps.append((area, mx, my, dist, k))
    if len(comps) < 3:
        return None

    largest = max(c[0] for c in comps)
    arms = [c for c in comps if c[0] <= 0.45 * largest and c[3] >= 0.42 * radius]
    if len(arms) < 2:
        return None

    angles = [float(np.degrees(np.arctan2(c[2] - cy, c[1] - cx))) for c in arms]

    def near(a: float, b: float) -> bool:
        return abs((a - b + 180.0) % 360.0 - 180.0) <= 35.0

    best: list[int] = []
    for i in range(len(arms)):
        group = [j for j in range(len(arms)) if near(angles[i], angles[j])]
        if len(group) > len(best):
            best = group
    if len(best) < 2:
        return None

    vx = sum(np.cos(np.radians(angles[j])) for j in best)
    vy = sum(np.sin(np.radians(angles[j])) for j in best)
    angle = float(np.degrees(np.arctan2(vy, vx)))
    spread = max(abs((angles[j] - angle + 180.0) % 360.0 - 180.0) for j in best)
    if spread > 50.0:
        return None

    boxes = [stats[arms[j][4]] for j in best]
    left = min(int(b[cv2.CC_STAT_LEFT]) for b in boxes)
    top = min(int(b[cv2.CC_STAT_TOP]) for b in boxes)
    right = max(int(b[cv2.CC_STAT_LEFT] + b[cv2.CC_STAT_WIDTH]) for b in boxes)
    bottom = max(int(b[cv2.CC_STAT_TOP] + b[cv2.CC_STAT_HEIGHT]) for b in boxes)
    trust = min(0.9, 0.5 + 0.08 * len(best) - 0.004 * spread)
    return _Marker(
        "cross", angle, _sector(angle), (left, top, right - left, bottom - top), trust
    )


def find_figure_panels(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Locate drawn figures that stand on their own, in reading order.

    The reliable anchor is a *closed interior loop*: a polygon-shaped hole with
    a fill that is neither a rectangle (table cell) nor a circle (radio button).
    A star, a polygon and most icons enclose exactly one such loop. The panel is
    the loop's box grown until it contains the strokes that extend from it.
    """
    w, h = img.size
    ink = vision.ink_mask(img)
    contours, hierarchy = cv2.findContours(
        ink, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []
    image_area = float(w * h)
    holes: list[tuple[int, int, int, int]] = []

    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] == -1:
            continue  # this is a stroke, not an enclosed interior
        hx, hy, hw, hh = cv2.boundingRect(contour)
        if hw < 20 or hh < 20:
            continue
        hole_box = float(hw * hh)
        if hole_box < 0.0003 * image_area or hole_box > 0.05 * image_area:
            continue
        area = cv2.contourArea(contour)
        if area <= 0:
            continue
        fill = area / hole_box
        if not (0.60 <= fill <= 0.88):
            continue  # a full rectangle (cell) or a sliver (stroke gap)
        if not (0.6 <= hw / max(1.0, hh) <= 1.7):
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        roundness = 4 * np.pi * area / (perimeter * perimeter)
        if not (0.62 <= roundness <= 0.82):
            continue  # too elongated (sliver) or too round (dot, radio button)
        hull = cv2.convexHull(contour)
        vertices = len(cv2.approxPolyDP(hull, 0.03 * perimeter, True))
        if not (4 <= vertices <= 7):
            continue
        holes.append((hx, hy, hw, hh))

    # One panel per loop; drop loops whose centre already has a panel.
    panels: list[tuple[int, int, int, int]] = []
    for hx, hy, hw, hh in sorted(holes, key=lambda b: -b[2] * b[3]):
        cx, cy = hx + hw / 2.0, hy + hh / 2.0
        if any(
            abs(cx - (px + ex) / 2.0) < 0.3 * max(ex - px, ey - py)
            and abs(cy - (py + ey) / 2.0) < 0.3 * max(ex - px, ey - py)
            for px, py, ex, ey in panels
        ):
            continue
        # Points of a star extend beyond its central polygon by about this much.
        side = max(hw, hh) * 2.0
        x0 = max(0, round(cx - side / 2))
        y0 = max(0, round(cy - side / 2))
        x1 = min(w, round(cx + side / 2))
        y1 = min(h, round(cy + side / 2))
        if x1 - x0 < 32 or y1 - y0 < 32:
            continue
        if x1 - x0 > 0.30 * w or y1 - y0 > 0.65 * h:
            continue
        panels.append((x0, y0, x1, y1))

    panels.sort(key=lambda b: (round(b[1] / max(1.0, h) * 8), b[0]))
    return panels[:12]


def _shape_from_points(point_count: int | None) -> str | None:
    """Fallback shape name when no captioning model is available.

    The central loop is a polygon, but anti-aliasing merges corners, so its
    vertex count is a hint about the shape class, not an exact point count.
    Only Mirage claims a specific star; geometry says "star-shaped" at most.
    """
    if point_count is not None and 4 <= point_count <= 8:
        return "star-shaped figure"
    return None


def _mirage_shape(engine, crop: Image.Image) -> str | None:
    """Ask Mirage to name the figure; only accept a confident answer."""
    if engine is None:
        return None
    try:
        result = engine.extract(crop, {"figure": {"enum": _FIGURE_CHOICES}})
        value = (result.get("form") or {}).get("figure") or {}
        choice = value.get("value")
        probability = max((value.get("probabilities") or {"": 0}).values(), default=0)
        if isinstance(choice, str) and choice != "-" and choice != "other" and probability >= 0.6:
            return choice
    except Exception:  # noqa: BLE001 - naming is a bonus, never fatal
        return None
    return None


def extract_figures(
    img: Image.Image,
    *,
    engine=None,
    max_panels: int = 12,
) -> tuple[list[FigureInfo], list[str]]:
    """Return figure descriptions plus plain-language uncertainty notes."""
    w, h = img.size
    figures: list[FigureInfo] = []
    notes: list[str] = []

    for index, box in enumerate(find_figure_panels(img)[:max_panels], start=1):
        try:
            panel = _analyse_panel(img, box)
        except Exception:  # noqa: BLE001,S112 - one bad panel must not fail the image
            continue
        if panel is None or not panel.markers:
            continue
        crop = img.crop(box)
        shape = _mirage_shape(engine, crop) or _shape_from_points(panel.point_count)

        markers: list[FigureMarker] = []
        x0, y0, x1, y1 = box
        for marker in panel.markers:
            mx, my, mw, mh = marker.box
            markers.append(
                FigureMarker(
                    kind=marker.kind if marker.kind in {"circle", "cross"} else "unknown",
                    position=marker.position,
                    angle_deg=round(marker.angle, 1),
                    bbox=BBox(
                        x0=(x0 + mx) / w,
                        y0=(y0 + my) / h,
                        x1=(x0 + mx + mw) / w,
                        y1=(y0 + my + mh) / h,
                    ),
                    confidence=round(min(1.0, marker.score), 3),
                )
            )
        figures.append(
            FigureInfo(
                id=f"fig_{len(figures) + 1}",
                bbox=BBox(x0=x0 / w, y0=y0 / h, x1=x1 / w, y1=y1 / h),
                shape=shape,
                markers=markers,
                point_count=panel.point_count,
                confidence=panel.confidence,
            )
        )

    if figures and not any(f.shape for f in figures):
        notes.append(
            "Small drawn figures were found, but their exact shape could not be "
            "named; the marker positions below are measured from the outline."
        )
    return figures, notes
