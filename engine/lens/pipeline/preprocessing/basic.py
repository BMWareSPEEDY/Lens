"""Stage 2 - conditional preprocessing.

Deliberately conservative. Destructive "enhancement" loses faint labels, thin
arrows and colour coding, which are exactly what this product is meant to keep.
Nothing here is applied by default; callers opt in per image class.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance

from lens.pipeline.image_io.loader import ImagePayload


def to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def grey(img: Image.Image) -> Image.Image:
    return img.convert("L")


def background_uniformity(img: Image.Image) -> float:
    """Fraction of pixels near the dominant colour - proxy for "is a screenshot".

    1.0 means a flat sheet / UI background, low values mean photographic.
    """
    arr = to_array(img)
    small = arr[::4, ::4].reshape(-1, 3)
    quant = (small // 16).astype(np.int16)
    packed = quant[:, 0] * 256 + quant[:, 1] * 16 + quant[:, 2]
    _, counts = np.unique(packed, return_counts=True)
    return float(counts.max() / counts.sum())


def colourfulness(img: Image.Image) -> float:
    """Mean saturation in 0..1. Screenshots and documents sit low."""
    hsv = np.asarray(img.convert("HSV"))
    return float(hsv[..., 1].mean() / 255.0)


def edge_density(img: Image.Image) -> float:
    import cv2

    arr = cv2.cvtColor(to_array(img), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(arr, 60, 160)
    return float((edges > 0).mean())


def estimate_skew_degrees(img: Image.Image, max_deg: float = 8.0) -> float:
    """Estimate document skew from near-horizontal line segments.

    Returns 0.0 when there is no trustworthy signal (photos, sparse diagrams).
    """
    import cv2

    arr = cv2.cvtColor(to_array(img), cv2.COLOR_RGB2GRAY)
    arr = cv2.GaussianBlur(arr, (3, 3), 0)
    edges = cv2.Canny(arr, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100,
        minLineLength=max(60, arr.shape[1] // 8), maxLineGap=8,
    )
    if lines is None or len(lines) < 6:
        return 0.0
    angles = []
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        dx, dy = x1 - x0, y1 - y0
        if dx == 0:
            continue
        ang = np.degrees(np.arctan2(dy, dx))
        if abs(ang) <= max_deg:
            angles.append(ang)
    if len(angles) < 6:
        return 0.0
    med = float(np.median(angles))
    return med if abs(med) >= 0.5 else 0.0


def deskew(img: Image.Image, degrees: float) -> Image.Image:
    if abs(degrees) < 0.5:
        return img
    fill = (255, 255, 255)
    if img.mode == "L":
        fill = 255  # type: ignore[assignment]
    return img.rotate(-degrees, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def mild_contrast(img: Image.Image, factor: float = 1.35) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)


def prepare_for_ocr(payload: ImagePayload, image_types: list[str] | None = None) -> Image.Image:
    """Return the image the OCR model should see.

    Screenshots are pixel-perfect already, so they are left alone. Document-like
    images get a skew correction only when the estimate is confident. Photos
    are left alone too: aggressive denoise destroys thin strokes.
    """
    types = image_types or []
    work = payload.work
    if "document" in types or "worksheet" in types:
        skew = estimate_skew_degrees(work)
        if abs(skew) >= 0.5:
            payload.extras["deskew_degrees"] = round(skew, 2)
            return deskew(work, skew)
    return work
