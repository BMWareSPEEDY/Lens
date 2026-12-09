"""Reading order and text blocks.

OCR gives lines in detector order, which is usually close to reading order but
not guaranteed. This groups lines into blocks (paragraphs, list items, cells)
and assigns a stable reading order, which is what makes the extracted text
useful rather than a bag of words.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lens.pipeline.ocr.base import OcrLine


@dataclass
class TextBlock:
    block_id: str
    line_ids: list[int]
    bbox: tuple[float, float, float, float]  # normalised
    order: int = 0
    text: str = ""


@dataclass
class LayoutResult:
    lines: list[OcrLine] = field(default_factory=list)
    blocks: list[TextBlock] = field(default_factory=list)


def _h_overlap(a: OcrLine, b: OcrLine) -> float:
    lo = max(a.bbox.x0, b.bbox.x0)
    hi = min(a.bbox.x1, b.bbox.x1)
    if hi <= lo:
        return 0.0
    return (hi - lo) / max(1e-6, min(a.bbox.width, b.bbox.width))


def _gap(a: OcrLine, b: OcrLine) -> float:
    """Vertical gap in normalised units (>=0 when separated)."""
    return max(a.bbox.y0 - b.bbox.y1, b.bbox.y0 - a.bbox.y1, 0.0)


def group_lines(
    lines: list[OcrLine],
    *,
    width_px: int,
    height_px: int,
) -> LayoutResult:
    if not lines:
        return LayoutResult([], [])

    heights = sorted(l.height_px for l in lines)
    median_h = heights[len(heights) // 2] or 1.0
    h_norm = median_h / max(1, height_px)

    ordered = sorted(lines, key=lambda l: (round(l.bbox.y0, 4), l.bbox.x0))

    # Union-find over "same paragraph" predicates.
    parent = list(range(len(ordered)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for i, a in enumerate(ordered):
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            if b.bbox.y0 - a.bbox.y0 > 3.0 * h_norm:
                break
            if _h_overlap(a, b) < 0.25:
                continue
            if _gap(a, b) <= 0.75 * h_norm:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(len(ordered)):
        groups.setdefault(find(idx), []).append(idx)

    blocks: list[TextBlock] = []
    for members in groups.values():
        members.sort(key=lambda i: (ordered[i].bbox.y0, ordered[i].bbox.x0))
        x0 = min(ordered[i].bbox.x0 for i in members)
        y0 = min(ordered[i].bbox.y0 for i in members)
        x1 = max(ordered[i].bbox.x1 for i in members)
        y1 = max(ordered[i].bbox.y1 for i in members)
        blocks.append(
            TextBlock(
                block_id="",
                line_ids=members,
                bbox=(x0, y0, x1, y1),
                text="\n".join(ordered[i].text for i in members),
            )
        )

    # Reading order: band blocks by vertical centre, then left to right.
    band = max(h_norm * 1.6, 0.012)
    blocks.sort(key=lambda b: (round(((b.bbox[1] + b.bbox[3]) / 2) / band), b.bbox[0]))
    for n, block in enumerate(blocks, start=1):
        block.block_id = f"block_{n}"
        block.order = n

    return LayoutResult(lines=ordered, blocks=blocks)
