"""Stage 1 - image validation and normalisation.

Rules: never touch the user's file, never trust the extension, always end up
with an RGB working copy plus a preview deadline.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from lens.config import Limits
from lens.errors import (
    CorruptImageError,
    ImageTooLargeError,
    ImageTooSmallError,
    UnsupportedFormatError,
)
from lens.ir import ImageMeta

SUPPORTED_FORMATS = {"PNG", "JPEG", "MPO", "WEBP", "BMP", "TIFF", "GIF"}
_ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


@dataclass
class ImagePayload:
    """The working set of representations for one image."""

    source: Image.Image                 # full-resolution RGB copy
    work: Image.Image                   # downscaled copy used by models
    meta: ImageMeta
    thumbnail_data_url: str
    scale: float                        # work -> source pixel ratio
    extras: dict = field(default_factory=dict)

    def to_source_px(self, x: float, y: float) -> tuple[float, float]:
        return x / self.scale, y / self.scale


def _decode(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except UnidentifiedImageError as exc:
        # The bytes name an image but cannot be decoded. That is corruption,
        # not an unsupported format.
        raise CorruptImageError(str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise CorruptImageError(str(exc)) from exc

    if (img.format or "").upper() not in SUPPORTED_FORMATS:
        raise UnsupportedFormatError(f"format={img.format}")
    return img


def _flatten_alpha(img: Image.Image) -> tuple[Image.Image, bool]:
    """Flatten transparency onto white so OCR never sees undefined pixels."""
    has_alpha = img.mode in {"RGBA", "LA", "PA"} or (
        img.mode == "P" and "transparency" in img.info
    )
    if not has_alpha:
        return img.convert("RGB"), False
    rgba = img.convert("RGBA")
    canvas = Image.new("RGB", rgba.size, (255, 255, 255))
    canvas.paste(rgba, mask=rgba.split()[-1])
    return canvas, True


def _thumbnail(img: Image.Image, max_side: int) -> str:
    thumb = img.copy()
    thumb.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_image(
    data: bytes | None = None,
    path: str | Path | None = None,
    *,
    filename: str | None = None,
    limits: Limits | None = None,
) -> ImagePayload:
    limits = limits or Limits()

    if data is None:
        if path is None:
            raise ValueError("load_image needs data or path")
        p = Path(path)
        filename = filename or p.name
        if p.suffix.lower() not in _ALLOWED_SUFFIXES:
            raise UnsupportedFormatError(p.suffix.lower() or "(no extension)")
        try:
            size_bytes = p.stat().st_size
        except OSError as exc:
            raise CorruptImageError(f"cannot read {p.name}: {exc}") from exc
        if size_bytes > limits.max_bytes:
            raise ImageTooLargeError(
                f"{size_bytes / 1e6:.1f} MB exceeds the "
                f"{limits.max_bytes / 1e6:.0f} MB limit"
            )
        data = p.read_bytes()
    else:
        if filename and Path(filename).suffix.lower() not in _ALLOWED_SUFFIXES:
            raise UnsupportedFormatError(Path(filename).suffix.lower())
        if len(data) > limits.max_bytes:
            raise ImageTooLargeError(
                f"{len(data) / 1e6:.1f} MB exceeds the "
                f"{limits.max_bytes / 1e6:.0f} MB limit"
            )

    raw = _decode(data)
    fmt = (raw.format or "unknown").upper()

    # Pixel budget check happens *before* any expensive conversion.
    w, h = raw.size
    if w * h > limits.max_pixels:
        raise ImageTooLargeError(
            f"{w}x{h} = {w * h / 1e6:.1f} MP exceeds the "
            f"{limits.max_pixels / 1e6:.0f} MP limit"
        )
    if min(w, h) < limits.min_side:
        raise ImageTooSmallError(f"{w}x{h}")

    oriented = ImageOps.exif_transpose(raw)
    orientation_corrected = oriented.size != raw.size or raw.info.get(
        "Orientation", 1
    ) not in (0, 1, None)

    rgb, had_alpha = _flatten_alpha(oriented)
    width, height = rgb.size

    # Working copy: models get a bounded size, never the raw 8k screenshot.
    scale = 1.0
    longest = max(width, height)
    if longest > limits.ocr_max_side:
        scale = limits.ocr_max_side / longest
        work = rgb.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.LANCZOS,
        )
    else:
        work = rgb.copy()

    meta = ImageMeta(
        filename=filename,
        format=fmt,
        width=width,
        height=height,
        mode=raw.mode,
        has_alpha=had_alpha,
        orientation_corrected=orientation_corrected,
        work_width=work.width,
        work_height=work.height,
    )

    return ImagePayload(
        source=rgb,
        work=work,
        meta=meta,
        thumbnail_data_url=_thumbnail(rgb, limits.thumbnail_side),
        scale=scale,
    )
