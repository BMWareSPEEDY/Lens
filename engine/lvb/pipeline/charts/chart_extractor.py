"""Stage 5b - charts.

Deterministic chart reading: find the axis pair, attach tick labels and axis
titles by geometry, find the plot area, then read legend swatches and series
colours. Trends are measured from the image, never invented.

What this deliberately does *not* do is guess numeric values that are not
printed: without a calibrated scale and a reliable pixel-per-unit mapping, a
read value would be a fabrication. The output says so explicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from lvb.ir import AxisInfo, BBox, ChartInfo, ChartSeries, Region
from lvb.pipeline import vision


@dataclass
class ChartExtraction:
    chart: ChartInfo
    extra_regions: list[Region] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)


def _norm_box(px: tuple[float, float, float, float], w: int, h: int) -> BBox:
    # Segments keep the direction Hough returned them in, so a vertical axis
    # often arrives bottom-to-top. A box, unlike a vector, has no direction.
    x0, y0, x1, y1 = px
    return BBox(
        x0=min(x0, x1) / w,
        y0=min(y0, y1) / h,
        x1=max(x0, x1) / w,
        y1=max(y0, y1) / h,
    )


def _hue_distance(a: int, b: int) -> int:
    d = abs(a - b)
    return min(d, 360 - d)


def _rgb_to_hue(rgb: tuple[int, int, int]) -> int:
    arr = np.uint8([[list(rgb)]])
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[0, 0]
    return int(hsv[0]) * 2  # OpenCV hue is 0..179


def _series_colours(plot: np.ndarray, *, min_share: float = 0.0015) -> list[dict]:
    """Distinct saturated colours that plausibly encode data."""
    if plot.size == 0:
        return []
    hsv = cv2.cvtColor(plot, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(np.int32) * 2
    sat = hsv[..., 1]
    val = hsv[..., 2]
    mask = (sat > 70) & (val > 45)
    total = float(plot.shape[0] * plot.shape[1])
    if mask.sum() < total * min_share:
        return []

    hues = hue[mask]
    sats = sat[mask]
    vals = val[mask]
    # Weighted histogram over 12 hue bins.
    bins = (hues // 15).astype(np.int32)
    counts = np.bincount(bins, minlength=24)
    out = []
    for b in np.argsort(-counts):
        share = counts[b] / mask.sum()
        if share < min_share * 8:
            continue
        sel = bins == b
        if sel.sum() < 8:
            continue
        h_med = int(np.median(hues[sel]))
        s_med = int(np.median(sats[sel]))
        v_med = int(np.median(vals[sel]))
        if s_med < 70:
            continue
        rgb = cv2.cvtColor(
            np.uint8([[[h_med // 2, s_med, v_med]]]), cv2.COLOR_HSV2RGB
        )[0, 0]
        colour = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        if any(_hue_distance(_rgb_to_hue(colour), _rgb_to_hue(c["colour"])) < 18 for c in out):
            continue
        out.append({"colour": colour, "share": float(share), "hue": _rgb_to_hue(colour)})
    return out[:6]


def _trace_trend(plot: np.ndarray, colour: tuple[int, int, int]) -> str:
    """Mean y of pixels close to `colour`, left third versus right third."""
    if plot.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(plot, cv2.COLOR_RGB2HSV)
    target = cv2.cvtColor(
        np.uint8([[[colour[0], colour[1], colour[2]]]]), cv2.COLOR_RGB2HSV
    )[0, 0]
    dh = np.abs(hsv[..., 0].astype(np.int32) - int(target[0]))
    dh = np.minimum(dh, 180 - dh)
    mask = (dh <= 12) & (hsv[..., 1] > 55) & (hsv[..., 2] > 40)
    if mask.sum() < 60:
        return "unknown"
    h, w = mask.shape
    left = mask[:, : max(1, w // 3)]
    right = mask[:, -max(1, w // 3):]
    if left.sum() < 10 or right.sum() < 10:
        return "unknown"
    ly = float(np.argwhere(left)[:, 0].mean())
    ry = float(np.argwhere(right)[:, 0].mean())
    delta = (ly - ry) / h  # positive means rising (y decreases to the right)
    if delta > 0.06:
        return "rising"
    if delta < -0.06:
        return "falling"
    return "flat"


def _legend_swatches(img: Image.Image, regions: list[Region], plot: BBox) -> list[dict]:
    """Small saturated patches immediately left of a text region = legend key.

    Readers differ in where they put the left edge of a legend label: some start
    after the coloured handle, some fold the handle into the text box and return
    it as a leading "•". Both are checked, so a legend still links to its colour
    whichever reader ran.
    """
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    found: list[dict] = []
    for r in regions:
        if r.kind != "text" or not r.text:
            continue
        bands = [
            (r.bbox.x0 - 0.035, r.bbox.x0),       # handle sits left of the text
            (r.bbox.x0, r.bbox.x0 + 0.055),       # handle folded into the text box
        ]
        y0 = int(r.bbox.y0 * h)
        y1 = int(r.bbox.y1 * h)
        if y1 <= y0:
            continue
        for left, right in bands:
            x0 = int(left * w)
            x1 = int(right * w) - 1
            if x1 <= max(0, x0):
                continue
            patch = arr[max(0, y0):y1, max(0, x0):x1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            strong = (hsv[..., 1] > 90) & (hsv[..., 2] > 50)
            # A legend handle is a thin line or a small marker, so only a small
            # share of the patch is coloured. Requiring a dense patch misses
            # every matplotlib legend.
            if strong.sum() < 10 or strong.mean() < 0.06:
                continue
            mean_rgb = patch[strong].mean(axis=0)
            name = re.sub(r"^[\s•·*\-–—]+", "", (r.text or "").strip())
            found.append(
                {
                    "region_id": r.id,
                    "name": name or (r.text or "").strip(),
                    "colour": (int(mean_rgb[0]), int(mean_rgb[1]), int(mean_rgb[2])),
                    "in_plot": plot.contains_point(r.bbox.cx, r.bbox.cy, pad=0.02),
                }
            )
            break
    return found


def extract_chart(
    img: Image.Image,
    regions: list[Region],
    *,
    types: list[str],
) -> ChartExtraction | None:
    if "chart" not in types:
        return None

    w, h = img.size
    segs = vision.merge_lines(vision.long_segments(img, min_len_frac=0.25), gap_tol=8.0)
    h_segs = [s for s in segs if s.is_horizontal and s.length > w * 0.25]
    v_segs = [s for s in segs if s.is_vertical and s.length > h * 0.25]
    if not h_segs or not v_segs:
        return ChartExtraction(
            chart=ChartInfo(chart_type="unknown", confidence=0.2),
            uncertainties=["No chart axes were found, so the chart could not be read reliably."],
        )

    # The bottom spine is the horizontal rule nearest the bottom of the frame;
    # the y axis is the vertical rule that meets it on the left.
    x_axis = max(h_segs, key=lambda s: (max(s.y0, s.y1), s.length))
    x_left = min(x_axis.x0, x_axis.x1)
    y_axis = min(
        v_segs,
        key=lambda s: abs(min(s.x0, s.x1) - x_left) + 0.001 * s.length,
    )
    if abs(min(y_axis.x0, y_axis.x1) - x_left) > 0.12 * w:
        y_axis = max(v_segs, key=lambda s: s.length)

    # Segments are stored in whichever direction Hough returned them, so take
    # the extremes rather than trusting y0/y1 to be ordered.
    ay = min(y_axis.y0, y_axis.y1)
    xy = min(x_axis.y0, x_axis.y1)
    plot_px = (
        min(y_axis.x0, y_axis.x1),
        min(ay, xy),
        max(s.x1 for s in h_segs),
        max(y_axis.y0, y_axis.y1, x_axis.y0, x_axis.y1),
    )
    if plot_px[2] - plot_px[0] < w * 0.15 or plot_px[3] - plot_px[1] < h * 0.10:
        return None

    plot_bbox = _norm_box(plot_px, w, h)
    plot_arr = np.asarray(img.convert("RGB"))[
        int(plot_px[1]): int(plot_px[3]), int(plot_px[0]): int(plot_px[2])
    ]

    text = [r for r in regions if r.kind == "text" and r.text]

    def is_tick(r: Region) -> bool:
        t = (r.text or "").strip()
        return bool(NUMERIC.match(t)) or (
            len(t) <= 8 and any(ch.isdigit() for ch in t) and len(t.split()) <= 2
        )

    below_all = [
        r for r in text
        if plot_bbox.y1 - 0.01 < r.bbox.cy < plot_bbox.y1 + 0.20
        and plot_bbox.x0 + 0.005 < r.bbox.cx < plot_bbox.x1 + 0.05
    ]
    left_all = [
        r for r in text
        if plot_bbox.x0 - 0.24 < r.bbox.cx < plot_bbox.x0 - 0.002
        and plot_bbox.y0 - 0.02 < r.bbox.cy < plot_bbox.y1 + 0.01
    ]

    def dedupe(items: list[Region]) -> list[Region]:
        seen: set[str] = set()
        out: list[Region] = []
        for r in items:
            key = (r.text or "").strip()
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
        return out

    x_ticks = dedupe(sorted([r for r in below_all if is_tick(r)], key=lambda r: r.bbox.cx))
    y_ticks = dedupe(sorted([r for r in left_all if is_tick(r)], key=lambda r: -r.bbox.cy))

    # Axis titles are the non-numeric labels outside the tick band.
    x_title = None
    non_numeric_below = [r for r in below_all if not is_tick(r)]
    if non_numeric_below:
        x_title = min(non_numeric_below, key=lambda r: abs(r.bbox.cx - plot_bbox.cx))
    y_title = None
    non_numeric_left = [r for r in left_all if not is_tick(r)]
    if non_numeric_left:
        y_title = min(non_numeric_left, key=lambda r: abs(r.bbox.cy - plot_bbox.cy))

    title = None
    above = [r for r in text if r.bbox.y1 < plot_bbox.y0 + 0.005]
    if above:
        title_r = max(above, key=lambda r: r.bbox.height)
        title = (title_r.text or "").strip() or None

    chart_type = _guess_type(plot_arr, plot_px, w, h)
    colours = _series_colours(plot_arr)
    legend = _legend_swatches(img, text, plot_bbox)

    extra_regions: list[Region] = []
    series: list[ChartSeries] = []
    uncertainties: list[str] = []

    # Pair legend names with detected colours; fall back to "unnamed series".
    used = set()
    for entry in legend:
        entry_hue = _rgb_to_hue(entry["colour"])
        match = next(
            (
                c for c in colours
                if _hue_distance(entry_hue, _rgb_to_hue(c["colour"])) < 22
                and id(c) not in used
            ),
            None,
        )
        if match:
            used.add(id(match))
        series.append(
            ChartSeries(
                name=entry["name"],
                evidence="legend swatch colour matched to the plotted stroke"
                if match
                else "legend entry found; colour match uncertain",
                colour_rgb=match["colour"] if match else entry["colour"],
                trend=_trace_trend(plot_arr, (match or entry)["colour"]) if match else "unknown",
                confidence=0.8 if match else 0.45,
            )
        )
        if not match:
            uncertainties.append(
                f"The legend entry “{entry['name']}” could not be matched to a plotted colour."
            )

    for i, c in enumerate(colours):
        if id(c) in used:
            continue
        series.append(
            ChartSeries(
                name=f"unnamed series {len(series) + 1}",
                evidence="colour present in the plot area but not linked to a legend entry",
                colour_rgb=c["colour"],
                trend=_trace_trend(plot_arr, c["colour"]),
                confidence=0.5,
            )
        )

    if series and any(s.name.startswith("unnamed") for s in series):
        uncertainties.append(
            "At least one plotted colour has no readable legend entry; "
            "series names are incomplete."
        )
    if not series:
        uncertainties.append("No distinct data colours were detected inside the plot area.")
    if not x_ticks or not y_ticks:
        uncertainties.append("Axis tick labels were only partially readable.")

    chart = ChartInfo(
        chart_type=chart_type,
        title=title,
        x_axis=AxisInfo(
            label=(x_title.text.strip() if x_title and x_title.text else None),
            ticks=[(r.text or "").strip() for r in x_ticks][:15],
            unit=_unit_of(x_title.text if x_title else None),
            axis_bbox=_norm_box((x_axis.x0, x_axis.y0, x_axis.x1, x_axis.y1), w, h),
        ),
        y_axis=AxisInfo(
            label=(y_title.text.strip() if y_title and y_title.text else None),
            ticks=[(r.text or "").strip() for r in y_ticks][:15],
            unit=_unit_of(y_title.text if y_title else None),
            axis_bbox=_norm_box((y_axis.x0, y_axis.y0, y_axis.x1, y_axis.y1), w, h),
        ),
        series=series,
        plot_bbox=plot_bbox,
        confidence=float(np.clip(0.4 + 0.1 * len(series) + (0.2 if title else 0)
                                 + (0.1 if x_ticks and y_ticks else 0), 0, 0.95)),
    )

    if any(ch.isdigit() for t in chart.x_axis.ticks + chart.y_axis.ticks for ch in t):
        uncertainties.append(
            "Printed tick values were read, but exact plotted values were not "
            "extracted: estimating them from pixels would be a guess."
        )

    return ChartExtraction(chart=chart, extra_regions=extra_regions,
                           uncertainties=uncertainties)


NUMERIC = re.compile(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*(?:%|°|k|m|bn)?\s*$", re.IGNORECASE)


def chart_evidence(img: Image.Image, regions: list[Region]) -> dict:
    """Cheap, explainable test for "this image has chart axes".

    Used by the classifier *before* the chart stage runs, so a chart is routed
    to the chart reader instead of being described as a generic diagram. The
    rule is deliberately narrow: a long horizontal and a long vertical rule that
    meet, with numeric labels sitting along both. Gridlines alone do not qualify.
    """
    w, h = img.size
    segs = vision.merge_lines(vision.long_segments(img, min_len_frac=0.22), gap_tol=10.0)
    hs = [s for s in segs if s.is_horizontal and s.length > 0.28 * w]
    vs = [s for s in segs if s.is_vertical and s.length > 0.28 * h]
    numbers = [
        r for r in regions
        if r.kind == "text" and NUMERIC.match((r.text or "").strip())
    ]
    best = {"axes_found": False, "x_axis": None, "y_axis": None,
            "x_ticks": [], "y_ticks": [], "plot_bbox": None}
    if not hs or not vs or len(numbers) < 3:
        return best

    for hseg in hs:
        hx0, hx1 = min(hseg.x0, hseg.x1), max(hseg.x0, hseg.x1)
        below = [
            r for r in numbers
            if 0 < (r.bbox.y0 * h) - hseg.y0 < 0.14 * h
            and hx0 - 0.02 * w <= r.bbox.cx * w <= hx1 + 0.02 * w
        ]
        if len(below) < 2:
            continue
        for vseg in vs:
            vy0, vy1 = min(vseg.y0, vseg.y1), max(vseg.y0, vseg.y1)
            # The two rules must form a corner: the vertical sits at one end of
            # the horizontal, or spans it.
            near_left = abs(vseg.x0 - hx0) < 0.10 * w
            near_right = abs(vseg.x0 - hx1) < 0.10 * w
            spans = hx0 - 0.02 * w <= vseg.x0 <= hx0 + 0.25 * w
            if not (near_left or near_right or spans):
                continue
            left = [
                r for r in numbers
                if r.bbox.cx * w < vseg.x0 and 0 < (vseg.x0 - r.bbox.x1 * w) < 0.16 * w
                and vy0 - 0.02 * h <= r.bbox.cy * h <= vy1 + 0.02 * h
            ]
            if len(left) < 2:
                # A long y spine with x ticks on it is still a chart even when
                # the reader missed one or two isolated y labels. Numerals at
                # the edge of a screenshot are exactly what OCR tends to drop,
                # and requiring two of them silently demoted real charts to
                # "screenshot".
                sparse_but_clear = (
                    len(left) >= 1
                    and len(below) >= 3
                    and (vy1 - vy0) > 0.45 * h
                )
                if not sparse_but_clear:
                    continue
            score = len(below) + len(left)
            if score <= best.get("_score", 0):
                continue
            best = {
                "axes_found": True,
                "x_axis": hseg,
                "y_axis": vseg,
                "x_ticks": below,
                "y_ticks": left,
                "plot_bbox": BBox(
                    x0=vseg.x0 / w, y0=min(vy0, hseg.y0) / h,
                    x1=hx1 / w, y1=max(vy1, hseg.y0) / h,
                ),
                "_score": score,
            }
    best.pop("_score", None)
    return best


def _unit_of(label: str | None) -> str | None:
    if not label:
        return None
    for opener, closer in (("(", ")"), ("[", "]")):
        if opener in label and closer in label:
            inner = label.split(opener, 1)[1].split(closer, 1)[0].strip()
            if inner:
                return inner
    return None


def _guess_type(plot: np.ndarray, plot_px, w: int, h: int) -> str:
    if plot.size == 0:
        return "unknown"
    pw, ph = plot.shape[1], plot.shape[0]
    hsv = cv2.cvtColor(plot, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1]
    val = hsv[..., 2]
    coloured = ((sat > 80) & (val > 50)).astype(np.uint8) * 255
    if coloured.sum() == 0:
        return "unknown"

    contours, _ = cv2.findContours(coloured, cv2.RETR_EXTERNAL,
                                          cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "unknown"
    areas = np.array([cv2.contourArea(c) for c in contours])
    total_coloured = float((coloured > 0).sum())

    big_round = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < total_coloured * 0.25:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        circ = 4 * np.pi * area / (peri * peri)
        if circ > 0.7 and area > pw * ph * 0.08:
            big_round += 1
    if big_round and len(contours) <= 12:
        return "pie"

    # Bars: a handful of tall solid rectangles.
    bars = 0
    for c in contours[:40]:
        area = cv2.contourArea(c)
        if area < pw * ph * 0.004:
            continue
        _x, _y, cw, ch = cv2.boundingRect(c)
        if ch > ph * 0.15 and cw < pw * 0.2 and area / max(1.0, cw * ch) > 0.8:
            bars += 1
    if bars >= 3:
        return "bar"

    # Line: a stroke that is wide but thin, so its box is mostly empty. A line
    # plot's series can run from the bottom to the top of the plot, so height
    # alone cannot disqualify it.
    spanning = 0
    for c in contours:
        _x, _y, cw, ch = cv2.boundingRect(c)
        if cw <= pw * 0.4:
            continue
        fill_ratio = cv2.contourArea(c) / max(1.0, float(cw * ch))
        if fill_ratio < 0.30:
            spanning += 1
    if spanning >= 1:
        return "line"

    # Scatter: many small separated blobs.
    small = sum(1 for a in areas if 4 <= a < pw * ph * 0.0008)
    if small >= 15 and small > len(contours) * 0.5:
        return "scatter"

    return "unknown"
