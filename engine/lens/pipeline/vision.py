"""Shared geometry helpers for the structure stages.

All functions work on the *working* image (max 2400 px) and return pixel
coordinates; callers normalise against the same image size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class Segment:
    x0: float
    y0: float
    x1: float
    y1: float
    length: float
    angle: float          # degrees, -90..90

    @property
    def is_horizontal(self) -> bool:
        return abs(self.angle) <= 4.0

    @property
    def is_vertical(self) -> bool:
        return abs(abs(self.angle) - 90.0) <= 4.0


def to_gray(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)


def background_colour(img: Image.Image) -> tuple[int, int, int]:
    arr = np.asarray(img.convert("RGB"))[::3, ::3].reshape(-1, 3)
    quant = (arr // 8).astype(np.int32)
    packed = quant[:, 0] * 1024 + quant[:, 1] * 32 + quant[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    q = quant[packed == values[counts.argmax()]][0]
    return int(q[0] * 8 + 4), int(q[1] * 8 + 4), int(q[2] * 8 + 4)


def ink_mask(img: Image.Image, *, invert_for_dark_bg: bool = True) -> np.ndarray:
    """Boolean mask of everything that is not the page/UI background."""
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    bg = np.array(background_colour(img), dtype=np.int16)
    dist = np.abs(arr - bg).sum(axis=2)
    mask = dist > 60
    if invert_for_dark_bg and bg.sum() < 200:
        mask = ~mask
    return mask.astype(np.uint8)


def long_segments(
    img: Image.Image,
    *,
    min_len_frac: float = 0.12,
    max_gap: int = 6,
    threshold: int = 60,
) -> list[Segment]:
    """Straight segments long enough to be a rule, axis, border or table line."""
    gray = to_gray(img)
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    min_len = max(24, int(min(w, h) * min_len_frac))
    raw = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=threshold,
        minLineLength=min_len, maxLineGap=max_gap,
    )
    out: list[Segment] = []
    if raw is None:
        return out
    for x0, y0, x1, y1 in raw.reshape(-1, 4):
        length = float(np.hypot(x1 - x0, y1 - y0))
        angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        out.append(Segment(float(x0), float(y0), float(x1), float(y1), length, angle))
    out.sort(key=lambda s: -s.length)
    return out


def merge_collinear(segments: list[Segment], tol: int = 4) -> list[Segment]:
    """Merge near-duplicate parallel segments (Hough returns many per line)."""
    merged: list[Segment] = []
    for seg in segments:
        dup = False
        for m in merged:
            if seg.is_horizontal and m.is_horizontal and abs(seg.y0 - m.y0) <= tol:
                dup = True
                break
            if seg.is_vertical and m.is_vertical and abs(seg.x0 - m.x0) <= tol:
                dup = True
                break
        if not dup:
            merged.append(seg)
    return merged


def ink_segments(
    img: Image.Image,
    *,
    min_len_px: int = 14,
    threshold: int = 14,
    dark_below: int = 175,
    max_gap: int = 3,
) -> list[Segment]:
    """Hough over the binarised ink, not over Canny edges.

    Canny misses thin diagonal callout lines that cross a coloured shape, which
    is exactly what diagram arrows are. Working on the ink mask finds them.
    """
    gray = to_gray(img)
    mask = (gray < dark_below).astype(np.uint8) * 255
    # A shallow 2 px line is a staircase of short runs; Hough fragments it into
    # pieces that are too short to be useful. A 3x3 dilation turns the staircase
    # into a solid band so one segment covers the whole stroke.
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    raw = cv2.HoughLinesP(
        mask, 1, np.pi / 360, threshold=threshold,
        minLineLength=min_len_px, maxLineGap=max_gap,
    )
    out: list[Segment] = []
    if raw is None:
        return out
    for x0, y0, x1, y1 in raw.reshape(-1, 4):
        length = float(np.hypot(x1 - x0, y1 - y0))
        angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        out.append(Segment(float(x0), float(y0), float(x1), float(y1), length, angle))
    out.sort(key=lambda s: -s.length)
    return out


def _angle_gap(a: float, b: float) -> float:
    diff = abs((a % 180.0) - (b % 180.0))
    return min(diff, 180.0 - diff)


def _point_segment_distance(px: float, py: float, seg: Segment) -> float:
    dx, dy = seg.x1 - seg.x0, seg.y1 - seg.y0
    denom = dx * dx + dy * dy
    if denom <= 1e-9:
        return math.hypot(px - seg.x0, py - seg.y0)
    t = ((px - seg.x0) * dx + (py - seg.y0) * dy) / denom
    t = min(1.0, max(0.0, t))
    return math.hypot(px - (seg.x0 + t * dx), py - (seg.y0 + t * dy))


def _segment_gap(a: Segment, b: Segment) -> float:
    """Shortest distance between two strokes (0 when they touch or cross)."""
    return min(
        min(_point_segment_distance(px, py, b) for px, py in ((a.x0, a.y0), (a.x1, a.y1))),
        min(_point_segment_distance(px, py, a) for px, py in ((b.x0, b.y0), (b.x1, b.y1))),
    )


def _fit_line(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    arr = np.asarray(points, dtype=float)
    cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    if len(arr) < 2:
        return cx, cy, 1.0, 0.0
    _, _, vt = np.linalg.svd(arr - (cx, cy), full_matrices=False)
    return cx, cy, float(vt[0][0]), float(vt[0][1])


def _endpoints(seg: Segment) -> tuple[tuple[float, float], tuple[float, float]]:
    return (seg.x0, seg.y0), (seg.x1, seg.y1)


def merge_lines(
    segments: list[Segment],
    *,
    angle_tol: float = 4.0,
    offset_tol: float = 6.0,
    gap_tol: float = 40.0,
) -> list[Segment]:
    """Join Hough fragments that lie on one line.

    HoughLinesP returns several short pieces for a single drawn stroke, and a
    callout arrow that passes over a shape is split where the shape interrupts
    it. Merging fragments *before* measuring endpoints is what lets a label be
    attached to the structure at the true end of its arrow.

    Two fragments join when they abut (their strokes touch) or when both lie on
    the same infinite line, the gap along that line is small, and the combined
    midpoints stay straight. The straightness check is what stops a shallow
    arrow - which Hough reports as a staircase of horizontal pieces - from being
    left as a dozen separate 20 px strokes; fitting the fragments instead of
    trusting any single one recovers the true direction.
    """
    groups: list[list[Segment]] = []
    lines: list[tuple[float, float, float, float]] = []

    for seg in sorted(segments, key=lambda s: -s.length):
        placed = False
        for gi, group in enumerate(groups):
            seed = group[0]
            loose = _angle_gap(seg.angle, seed.angle) <= angle_tol + 8.0
            if not loose:
                continue

            abuts = any(
                _segment_gap(seg, other) <= offset_tol + 2.0 for other in group
            )
            cx, cy, dx, dy = lines[gi]
            if not abuts:
                # Near-duplicate of the same stroke, not necessarily touching.
                if _angle_gap(seg.angle, seed.angle) > angle_tol:
                    continue
                far = max(
                    abs((px - cx) * dy - (py - cy) * dx) for px, py in _endpoints(seg)
                )
                if far > offset_tol:
                    continue

            proj = [(px - cx) * dx + (py - cy) * dy for px, py in _endpoints(seg)]
            spans = [
                (min((p[0] - cx) * dx + (p[1] - cy) * dy for p in _endpoints(other)),
                 max((p[0] - cx) * dx + (p[1] - cy) * dy for p in _endpoints(other)))
                for other in group
            ]
            group_lo = min(s[0] for s in spans)
            group_hi = max(s[1] for s in spans)
            gap = max(0.0, min(proj) - group_hi, group_lo - max(proj))
            if gap > gap_tol:
                continue

            candidate = group + [seg]
            line = _fit_line(
                [p for other in candidate for p in _endpoints(other)]
            )
            lcx, lcy, ldx, ldy = line
            residual = max(
                abs((px - lcx) * ldy - (py - lcy) * ldx)
                for other in candidate
                for px, py in (((other.x0 + other.x1) / 2, (other.y0 + other.y1) / 2),)
            )
            if residual > 4.5:
                continue

            group.append(seg)
            lines[gi] = line
            placed = True
            break
        if not placed:
            groups.append([seg])
            lines.append(_fit_line(list(_endpoints(seg))))

    merged: list[Segment] = []
    for group, line in zip(groups, lines):
        if len(group) == 1:
            merged.append(group[0])
            continue
        cx, cy, dx, dy = line
        projections = [
            (px - cx) * dx + (py - cy) * dy
            for other in group
            for px, py in _endpoints(other)
        ]
        lo, hi = min(projections), max(projections)
        length = hi - lo
        if length < 4:
            continue
        x0, y0 = cx + lo * dx, cy + lo * dy
        x1, y1 = cx + hi * dx, cy + hi * dy
        angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        merged.append(Segment(x0, y0, x1, y1, length, angle))

    merged.sort(key=lambda s: -s.length)
    return merged


def find_rectangles(img: Image.Image, *, min_area_frac: float = 0.004,
                    max_area_frac: float = 0.95) -> list[tuple[int, int, int, int]]:
    """Connected rectangular-ish blocks: dialog boxes, cards, cells, panels."""
    mask = ink_mask(img)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    total = float(h * w)
    boxes = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < total * min_area_frac or area > total * max_area_frac:
            continue
        fill = cv2.contourArea(c) / max(1.0, float(area))
        if fill < 0.55:
            continue
        aspect = cw / max(1, ch)
        if aspect > 12 or aspect < 1 / 12:
            continue
        boxes.append((x, y, cw, ch))
    boxes.sort(key=lambda b: -b[2] * b[3])
    return boxes


def filled_shapes(img: Image.Image, *, min_area_frac: float = 0.0012,
                  max_area_frac: float = 0.60) -> list[dict]:
    """Candidate diagram objects: solid colour blobs and large outlined regions.

    A ring (cell wall, vacuole outline) is separated from a filled blob by
    measuring how much of its contour area is actually ink. Text is rejected
    because individual glyphs are far below the area floor, and merged text
    runs have low ink density *and* extreme aspect.
    """
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1]
    val = hsv[..., 2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    masks = {
        "coloured": ((sat > 45) & (val > 40)).astype(np.uint8),
        "dark": ((gray < 150) & (sat <= 45)).astype(np.uint8),
    }

    total = float(h * w)
    out: list[dict] = []
    for kind, mask in masks.items():
        mask = cv2.morphologyEx(mask * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            continue
        hierarchy = hierarchy[0]
        for i, contour in enumerate(contours):
            if hierarchy[i][3] != -1:
                continue  # only outer contours
            area = cv2.contourArea(contour)
            if area < total * min_area_frac or area > total * max_area_frac:
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            if min(cw, ch) < 10:
                continue
            aspect = cw / max(1, ch)
            if aspect > 8 or aspect < 1 / 8:
                continue

            child_area = 0.0
            child = hierarchy[i][2]
            while child != -1:
                child_area += cv2.contourArea(contours[child])
                child = hierarchy[child][0]
            is_ring = child_area > 0.45 * area

            filled = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(filled, [contour], -1, 255, thickness=-1)
            ink = float(((mask > 0) & (filled > 0)).sum())
            ink_density = ink / max(1.0, area)

            if not is_ring and ink_density < 0.55:
                continue  # thin strokes, underline, merged text
            if is_ring and aspect > 5:
                continue

            peri = cv2.arcLength(contour, True)
            circularity = float(4 * np.pi * area / (peri * peri)) if peri > 0 else 0.0
            patch = rgb[y:y + ch, x:x + cw].reshape(-1, 3)
            if kind == "coloured":
                sel = (cv2.cvtColor(rgb[y:y + ch, x:x + cw], cv2.COLOR_RGB2HSV)[..., 1] > 45)
                sample = patch[sel.reshape(-1)] if sel.any() else patch
            else:
                sample = patch
            mean_rgb = sample.mean(axis=0) if sample.size else np.array([128, 128, 128])
            out.append(
                {
                    "kind": kind,
                    "outline": bool(is_ring),
                    "bbox": (x, y, cw, ch),
                    "area_frac": area / total,
                    "circularity": circularity if not is_ring else 0.0,
                    # How much of the bounding box the contour fills. A circle
                    # sits near pi/4 (0.79); a square sits near 1.0, which is how
                    # a tile is told apart from an ellipse.
                    "extent": round(area / max(1.0, cw * ch), 3),
                    "ink_density": round(ink_density, 3),
                    "colour": (int(mean_rgb[0]), int(mean_rgb[1]), int(mean_rgb[2])),
                    "contour": contour,
                }
            )
    out.sort(key=lambda o: -o["area_frac"])
    return out


def arrowheads(img: Image.Image, min_len_frac: float = 0.03) -> list[dict]:
    """Detect line segments whose end has more ink than the line body."""
    segments = long_segments(img, min_len_frac=min_len_frac, threshold=45)
    if not segments:
        return []
    gray = to_gray(img)
    mask = (gray < 140).astype(np.uint8)
    out = []
    for seg in segments:
        for tip in ((seg.x1, seg.y1), (seg.x0, seg.y0)):
            x, y = int(tip[0]), int(tip[1])
            x0, y0 = max(0, x - 14), max(0, y - 14)
            patch = mask[y0:y + 14, x0:x + 14]
            if patch.size == 0:
                continue
            if patch.mean() > 0.22:
                out.append({"segment": seg, "tip": (float(x), float(y)),
                            "thickness": float(patch.mean())})
                break
    return out
