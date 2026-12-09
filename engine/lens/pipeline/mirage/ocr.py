"""Mirage OCR backend: tiled detection plus the model's character reader.

Why tiling is not optional
--------------------------
Mirage encodes an image into a fixed 512 px canvas (a 16x16 feature grid), and
its text detector runs on that canvas. A 2776 px wide worksheet is therefore
seen at about 18% scale, where 12 px text is roughly two pixels tall and is
never detected. Feeding the image in overlapping 512 px tiles keeps the text at
native scale; the fragments are then stitched back into whole lines.

The reader itself crops each detected region from the *original* pixels and
resizes it to a 48 px tall strip, so detection is the only thing tiling has to
fix.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

from PIL import Image

from lens.errors import OcrFailedError
from lens.ir import BBox
from lens.pipeline.mirage.runtime import get_mirage
from lens.pipeline.ocr.base import OcrLine

# 512 px is the model's native canvas. A tile at this size is never downscaled.
DEFAULT_TILE_PX = 512
# 128 px of shared context per axis: enough for a word or two at each seam.
DEFAULT_OVERLAP_PX = 128
# Past this many calls the tile size grows instead, which degrades resolution
# gracefully rather than taking tens of seconds on a huge scan.
DEFAULT_MAX_TILES = 48


@dataclass
class _Fragment:
    text: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


def plan_tiles(
    width: int,
    height: int,
    *,
    tile_px: int = DEFAULT_TILE_PX,
    overlap_px: int = DEFAULT_OVERLAP_PX,
    max_tiles: int = DEFAULT_MAX_TILES,
) -> list[tuple[int, int, int, int]]:
    """Cover the image with overlapping square tiles, edge to edge."""
    if width <= 0 or height <= 0:
        return []
    tile_px = max(64, min(tile_px, max(width, height)))
    if width <= tile_px and height <= tile_px:
        return [(0, 0, width, height)]

    overlap_px = max(0, min(overlap_px, tile_px // 2))
    step = max(1, tile_px - overlap_px)

    def starts(limit: int) -> list[int]:
        out = list(range(0, max(1, limit - overlap_px), step))
        if not out:
            out = [0]
        # Make sure the far edge is covered by a tile that actually reaches it.
        if out[-1] + tile_px < limit:
            out.append(max(0, limit - tile_px))
        return sorted(set(out))

    xs, ys = starts(width), starts(height)
    tiles = [
        (x, y, min(width, x + tile_px), min(height, y + tile_px))
        for y in ys
        for x in xs
    ]
    if len(tiles) > max_tiles:
        # Grow the tiles until the call count fits. Resolution drops, but the
        # result stays bounded instead of freezing the UI on a large poster.
        scale = math.sqrt(len(tiles) / max_tiles)
        grown = min(max(width, height), int(tile_px * scale) + 1)
        if grown > tile_px:
            return plan_tiles(
                width,
                height,
                tile_px=grown,
                overlap_px=int(overlap_px * scale),
                max_tiles=max_tiles + 1,
            )
    return tiles


def _contained(fragment: _Fragment, other: _Fragment) -> bool:
    """True when `fragment` is a shorter read of the same visual span."""
    if len(fragment.text) > len(other.text) + 3:
        return False
    if fragment.x0 < other.x0 - 6 or fragment.x1 > other.x1 + 6:
        return False
    overlap_y = min(fragment.y1, other.y1) - max(fragment.y0, other.y0)
    return overlap_y > 0.5 * min(fragment.height, other.height)


def _same_line(a: _Fragment, b: _Fragment) -> bool:
    overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
    if overlap_y <= 0 or overlap_y / min(a.height, b.height) < 0.55:
        return False
    gap = max(a.x0, b.x0) - min(a.x1, b.x1)
    return gap <= 0.6 * min(a.height, b.height)


def _longest_common(a: str, b: str) -> tuple[int, int, int] | None:
    """Longest common substring as (a_index, b_index, length), case-insensitive."""
    if not a or not b:
        return None
    la, lb = a.lower(), b.lower()
    best_len = 0
    best = None
    # Small windows only: these strings are short, and a full DP table is
    # simpler to reason about than a suffix automaton.
    prev = [0] * (len(lb) + 1)
    for i in range(1, len(la) + 1):
        cur = [0] * (len(lb) + 1)
        for j in range(1, len(lb) + 1):
            if la[i - 1] == lb[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best_len:
                    best_len = cur[j]
                    best = (i - best_len, j - best_len, best_len)
        prev = cur
    return best


def _merge_pair(left: _Fragment, right: _Fragment) -> _Fragment:
    """Join two overlapping reads of the same line into one fragment."""
    if _contained(right, left):
        return left
    if _contained(left, right):
        return right

    overlap_px = max(0.0, left.x1 - right.x0)
    if overlap_px > 0:
        # Restrict the match to the characters that can plausibly sit in the
        # shared pixels; otherwise a repeated phrase elsewhere in the sentence
        # can win and delete the middle of the line.
        left_window = max(3, int(len(left.text) * min(1.0, overlap_px / left.width) * 1.8))
        right_window = max(3, int(len(right.text) * min(1.0, overlap_px / right.width) * 1.8))
        left_tail = left.text[-left_window:]
        right_head = right.text[:right_window]
        match = _longest_common(left_tail, right_head)
        if match and match[2] >= 3:
            i, j, n = match
            text = (
                left.text[: len(left.text) - len(left_tail)]
                + left_tail[: i + n]
                + right_head[j + n :]
                + right.text[len(right_head) :]
            )
            return _Fragment(
                text=text,
                score=max(left.score, right.score),
                x0=min(left.x0, right.x0),
                y0=min(left.y0, right.y0),
                x1=max(left.x1, right.x1),
                y1=max(left.y1, right.y1),
            )

    if right.x0 <= left.x1 + 4:
        # Same pixels, but the two reads disagree. Keep the stronger one; a
        # silent concatenation here is how duplicated words get into output.
        if right.score > left.score + 0.05 or (
            len(right.text) > len(left.text) + 4 and right.score >= left.score - 0.05
        ):
            return right
        return left

    return _Fragment(
        text=left.text + " " + right.text,
        score=max(left.score, right.score),
        x0=min(left.x0, right.x0),
        y0=min(left.y0, right.y0),
        x1=max(left.x1, right.x1),
        y1=max(left.y1, right.y1),
    )


def stitch(fragments: list[_Fragment], *, min_score: float = 0.28) -> list[_Fragment]:
    """Group fragments into lines, then merge each line left to right."""
    if not fragments:
        return []
    usable = [f for f in fragments if f.score >= min_score] or fragments

    # Union-find over "same line, horizontally adjacent".
    n = len(usable)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if _same_line(usable[i], usable[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[_Fragment]] = {}
    for i, fragment in enumerate(usable):
        groups.setdefault(find(i), []).append(fragment)

    lines: list[_Fragment] = []
    for group in groups.values():
        group.sort(key=lambda f: (f.x0, -len(f.text)))
        kept: list[_Fragment] = []
        for fragment in group:
            if any(_contained(fragment, other) for other in kept):
                continue
            kept = [other for other in kept if not _contained(other, fragment)]
            kept.append(fragment)
        kept.sort(key=lambda f: f.x0)
        merged = kept[0]
        for fragment in kept[1:]:
            merged = _merge_pair(merged, fragment)
        lines.append(merged)
    return lines


class MirageOcrBackend:
    """OcrBackend implementation backed by Cactus Mirage."""

    name = "mirage"

    def __init__(
        self,
        min_confidence: float = 0.30,
        *,
        tile_px: int = DEFAULT_TILE_PX,
        overlap_px: int = DEFAULT_OVERLAP_PX,
        max_tiles: int = DEFAULT_MAX_TILES,
        language: str | None = None,
        engine=None,
    ):
        self.min_confidence = min_confidence
        self.tile_px = tile_px
        self.overlap_px = overlap_px
        self.max_tiles = max_tiles
        self.language = language
        self._engine = engine
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------
    def engine(self):
        if self._engine is None:
            self._engine = get_mirage()
        return self._engine

    def warm(self) -> None:
        self.engine()

    # -- OCR -------------------------------------------------------------
    def recognize(self, img: Image.Image) -> list[OcrLine]:
        width, height = img.size
        tiles = plan_tiles(
            width,
            height,
            tile_px=self.tile_px,
            overlap_px=self.overlap_px,
            max_tiles=self.max_tiles,
        )
        fragments: list[_Fragment] = []
        try:
            with self._lock:
                engine = self.engine()
                for x0, y0, x1, y1 in tiles:
                    crop = img.crop((x0, y0, x1, y1))
                    result = engine.describe(
                        crop,
                        sections=["text"],
                        text_conf=max(0.05, self.min_confidence * 0.4),
                        max_text_lines=120,
                        **({"language": self.language} if self.language else {}),
                    )
                    fragments.extend(
                        self._to_fragments(result, crop.size, (x0, y0))
                    )
        except OcrFailedError:
            raise
        except Exception as exc:
            raise OcrFailedError(f"Mirage OCR failed: {exc}") from exc

        lines = stitch(fragments, min_score=max(self.min_confidence, 0.28))
        lines = [line for line in lines if line.text.strip()]
        lines.sort(key=lambda line: (round(line.y0 / max(8.0, line.height * 0.6)), line.x0))

        out: list[OcrLine] = []
        for line in lines:
            text = line.text.strip()
            if not text:
                continue
            bbox = BBox(
                x0=max(0.0, min(1.0, line.x0 / width)),
                y0=max(0.0, min(1.0, line.y0 / height)),
                x1=max(0.0, min(1.0, line.x1 / width)),
                y1=max(0.0, min(1.0, line.y1 / height)),
            )
            if bbox.x1 <= bbox.x0 or bbox.y1 <= bbox.y0:
                continue
            out.append(
                OcrLine(
                    text=text,
                    score=float(line.score),
                    bbox=bbox,
                    px_box=(line.x0, line.y0, line.x1, line.y1),
                )
            )
        return out

    @staticmethod
    def _to_fragments(
        result: dict,
        tile_size: tuple[int, int],
        origin: tuple[int, int],
    ) -> list[_Fragment]:
        tile_w, tile_h = tile_size
        ox, oy = origin
        fragments: list[_Fragment] = []
        for item in result.get("text", []) or []:
            text = (item.get("string") or "").strip()
            box = item.get("bbox") or []
            if not text or len(box) != 4:
                continue
            # Mirage returns 0..1000 coordinates relative to the tile it saw.
            gx0 = ox + box[0] / 1000.0 * tile_w
            gy0 = oy + box[1] / 1000.0 * tile_h
            gx1 = ox + box[2] / 1000.0 * tile_w
            gy1 = oy + box[3] / 1000.0 * tile_h
            if gx1 < gx0:
                gx0, gx1 = gx1, gx0
            if gy1 < gy0:
                gy0, gy1 = gy1, gy0
            fragments.append(
                _Fragment(
                    text=text,
                    score=float(item.get("score") or 0.0),
                    x0=gx0,
                    y0=gy0,
                    x1=gx1,
                    y1=gy1,
                )
            )
        return fragments
