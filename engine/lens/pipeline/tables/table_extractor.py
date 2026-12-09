"""Stage 5a - tables.

Two paths, both deterministic:

  ruled      - horizontal/vertical rules are detected and cells are built from
               the resulting grid. High confidence.
  borderless - no rules, but there are >=3 rows of >=3 aligned text columns.
               Lower confidence, marked as inferred in the output.

Cells are filled by assigning OCR regions by overlap, not by nearest-neighbour
guessing, so a value can always be traced back to a source region.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from PIL import Image

from lens.ir import BBox, Region, Table, TableCell
from lens.pipeline import vision


def _cluster(values: list[float], tol: float) -> list[float]:
    if not values:
        return []
    values = sorted(values)
    groups = [[values[0]]]
    for v in values[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def _densest_run(values: list[float]) -> list[float]:
    """Keep the longest run of evenly spaced lines.

    A page usually has stray rules (headings, form blanks) far from the table.
    They must not become phantom rows, so the largest regular sub-grid wins.
    """
    if len(values) < 3:
        return values
    gaps = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    ordered = sorted(gaps)
    median = ordered[len(ordered) // 2] or 1.0
    runs: list[list[float]] = [[values[0]]]
    for gap, value in zip(gaps, values[1:]):
        if 0.35 * median <= gap <= 2.6 * median:
            runs[-1].append(value)
        else:
            runs.append([value])
    return max(runs, key=len)


def _cells_from_grid(
    regions: list[Region],
    xs: list[float],
    ys: list[float],
    *,
    width: int,
    height: int,
) -> tuple[list[TableCell], int, int]:
    n_rows = max(0, len(ys) - 1)
    n_cols = max(0, len(xs) - 1)
    buckets: dict[tuple[int, int], list[Region]] = {}
    for r in regions:
        if r.kind != "text" or not r.text:
            continue
        # Grid lines are in pixels; region boxes are normalised.
        cx, cy = r.bbox.cx * width, r.bbox.cy * height
        for ri in range(n_rows):
            if not (ys[ri] <= cy <= ys[ri + 1]):
                continue
            for ci in range(n_cols):
                if xs[ci] <= cx <= xs[ci + 1]:
                    buckets.setdefault((ri, ci), []).append(r)
                    break
            break

    cells: list[TableCell] = []
    for (ri, ci), members in sorted(buckets.items()):
        members.sort(key=lambda m: (round(m.bbox.cy, 3), m.bbox.x0))
        text = " ".join((m.text or "").strip() for m in members).strip()
        if not text:
            continue
        cells.append(
            TableCell(
                row=ri,
                col=ci,
                text=text,
                confidence=min((m.confidence or 0.0) for m in members) or None,
                region_id=members[0].id,
            )
        )
    return cells, n_rows, n_cols


def extract_ruled_table(img: Image.Image, regions: list[Region]) -> Table | None:
    w, h = img.size
    segs = vision.merge_lines(vision.long_segments(img, min_len_frac=0.18), gap_tol=8.0)
    h_segs = [s for s in segs if s.is_horizontal]
    v_segs = [s for s in segs if s.is_vertical]
    if len(h_segs) < 2 or len(v_segs) < 2:
        return None

    ys = _densest_run(_cluster([s.y0 for s in h_segs], tol=max(4.0, h * 0.008)))
    xs = _densest_run(_cluster([s.x0 for s in v_segs], tol=max(4.0, w * 0.008)))
    if len(ys) < 3 or len(xs) < 3:
        return None

    # The grid must be a real block: adjacent rows/cols close together, and the
    # whole thing reasonably compact rather than scattered rules.
    span_y = ys[-1] - ys[0]
    span_x = xs[-1] - xs[0]
    if span_y < h * 0.06 or span_x < w * 0.15:
        return None
    if span_y > h * 0.98 or span_x > w * 0.99:
        return None

    cells, n_rows, n_cols = _cells_from_grid(regions, xs, ys, width=w, height=h)
    if n_rows < 1 or n_cols < 1:
        return None

    expected = n_rows * n_cols
    fill = len(cells) / expected
    # A plot area's gridlines and a diagram's nested boxes form grids too. A
    # table needs text in a decent share of its cells; otherwise it is a grid,
    # not a table, and calling it one would be a lie.
    if len(cells) < 4 or fill < 0.15:
        return None
    # Rule coverage: how many grid segments have a detected line behind them.
    coverage = min(1.0, (len(h_segs) + len(v_segs)) / max(1.0, (n_rows + 1) + (n_cols + 1)))
    confidence = float(np.clip(0.45 + 0.35 * fill + 0.20 * min(1.0, coverage), 0, 1))

    table = Table(
        id="table_1",
        bbox=BBox(x0=xs[0] / w, y0=ys[0] / h, x1=xs[-1] / w, y1=ys[-1] / h),
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells,
        header_row=_looks_like_header(cells, n_cols),
        confidence=round(confidence, 3),
    )
    if fill < 0.35:
        table.uncertainties.append(
            "Many table cells are empty; some values may sit outside the detected grid."
        )
    return table


def _looks_like_header(cells: list[TableCell], n_cols: int) -> bool:
    first = [c for c in cells if c.row == 0]
    second = [c for c in cells if c.row == 1]
    if not first or not second:
        return False
    first_words = sum(1 for c in first if not any(ch.isdigit() for ch in c.text))
    second_nums = sum(1 for c in second if any(ch.isdigit() for ch in c.text))
    return first_words >= max(1, n_cols // 2) and second_nums >= max(1, n_cols // 3)


def extract_borderless_table(regions: list[Region], img: Image.Image) -> Table | None:
    """Aligned-column fallback. Needs at least 3 rows and 3 columns."""
    w = img.size[0]
    text = [r for r in regions if r.kind == "text" and (r.text or "").strip()]
    if len(text) < 9:
        return None

    # Row bands from vertical overlap of region centres.
    centres = sorted(text, key=lambda r: r.bbox.cy)
    rows: list[list[Region]] = []
    for r in centres:
        if rows:
            row_cy = float(np.mean([x.bbox.cy for x in rows[-1]]))
            tol = max(0.012, 0.7 * float(np.median([x.bbox.height for x in rows[-1]])))
            if abs(r.bbox.cy - row_cy) <= tol:
                rows[-1].append(r)
                continue
        rows.append([r])

    rows = [row for row in rows if len(row) >= 3]
    if len(rows) < 3:
        return None

    # Column centres must be consistent across rows.
    row_majority = max(rows, key=len)
    col_centres = [r.bbox.cx for r in sorted(row_majority, key=lambda r: r.bbox.x0)]
    tol = max(0.02, w and 0.03 * w / w)
    consistent = 0
    for row in rows:
        match = 0
        for r in row:
            if any(abs(r.bbox.cx - c) <= 0.035 for c in col_centres):
                match += 1
        if match >= max(3, len(col_centres) - 1):
            consistent += 1
    if consistent < 3:
        return None

    xs = [0.0]
    for i in range(len(col_centres)):
        if i == 0:
            xs.append((col_centres[0] + col_centres[1]) / 2 if len(col_centres) > 1 else 0.5)
        elif i == len(col_centres) - 1:
            xs.append(1.0)
        else:
            xs.append((col_centres[i] + col_centres[i + 1]) / 2)
    xs = [0.0] + xs[1:-1] + [1.0]
    xs = sorted({round(x, 4) for x in xs})

    ys = [0.0]
    for a, b in pairwise(rows):
        ys.append((max(r.bbox.y1 for r in a) + min(r.bbox.y0 for r in b)) / 2)
    ys.append(1.0)
    ys = sorted({round(y, 4) for y in ys})

    cells, n_rows, n_cols = _cells_from_grid(regions, xs, ys, width=w, height=img.size[1])
    if n_rows < 3 or n_cols < 3:
        return None

    fill = len(cells) / (n_rows * n_cols)
    table = Table(
        id="table_1",
        bbox=BBox(
            x0=min(r.bbox.x0 for r in text),
            y0=min(r.bbox.y0 for r in text),
            x1=max(r.bbox.x1 for r in text),
            y1=max(r.bbox.y1 for r in text),
        ),
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells,
        header_row=_looks_like_header(cells, n_cols),
        confidence=round(float(np.clip(0.35 + 0.3 * fill, 0, 0.7)), 3),
    )
    table.uncertainties.append(
        "No table borders were detected: the rows and columns are inferred from "
        "text alignment, so cell assignment needs review."
    )
    return table


def extract_table(img: Image.Image, regions: list[Region], types: list[str]) -> Table | None:
    if "table" in types:
        ruled = extract_ruled_table(img, regions)
        if ruled:
            return ruled
    borderless = extract_borderless_table(regions, img)
    return borderless
