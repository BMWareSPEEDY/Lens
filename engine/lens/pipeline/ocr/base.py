"""OCR backend interface.

Any engine can be plugged in as long as it returns normalised boxes with
confidence. Model-specific code stays behind this boundary (spec section 18).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image

from lens.ir import BBox


@dataclass
class OcrLine:
    text: str
    score: float
    bbox: BBox                      # normalised to the image the model saw
    px_box: tuple[float, float, float, float]
    polygon: list[tuple[float, float]] = field(default_factory=list)
    angle: float | None = None      # 0/180 for the classifier, when available

    @property
    def height_px(self) -> float:
        return self.px_box[3] - self.px_box[1]

    @property
    def width_px(self) -> float:
        return self.px_box[2] - self.px_box[0]


class OcrBackend(Protocol):
    name: str

    def recognize(self, img: Image.Image) -> list[OcrLine]:  # pragma: no cover
        ...

    def warm(self) -> None:
        """Load models so the first real image is not penalised."""
