"""RapidOCR backend: PP-OCR models on ONNX Runtime.

Chosen over PaddleOCR because it ships the same detector/recogniser as ONNX
artefacts: no 1 GB Paddle install, works on Apple silicon from Python 3.13, and
the models load in well under a second.
"""

from __future__ import annotations

import logging
import os
import threading

import numpy as np
from PIL import Image

from lens.errors import OcrFailedError, OcrUnavailableError
from lens.ir import BBox
from lens.pipeline.ocr.base import OcrLine


# RapidOCR configures its own `RapidOCR` logger at import time (INFO, colourised)
# which is noise in a desktop app whose stdout is captured by the shell. It is
# silenced after every construction, because construction resets the level.
def _quiet() -> None:
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)


_quiet()


def _polygon_to_bbox(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


class RapidOcrBackend:
    name = "rapidocr"

    def __init__(self, min_confidence: float = 0.30, use_angle_cls: bool = True):
        self.min_confidence = min_confidence
        self.use_angle_cls = use_angle_cls
        self._engine = None
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------
    def _build(self):
        try:
            from rapidocr import RapidOCR
        except Exception as exc:  # pragma: no cover - import guard
            raise OcrUnavailableError(f"rapidocr import failed: {exc}") from exc

        params = {}
        if not self.use_angle_cls:
            params["Global.use_cls"] = False
        # Keep ONNX Runtime on the CPU: it is fast enough for OCR and avoids
        # fighting the VLM for the GPU on machines that have one busy already.
        params.setdefault("EngineConfig.onnxruntime.use_cuda", False)
        if os.environ.get("LENS_OCR_THREADS"):
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = int(
                os.environ["LENS_OCR_THREADS"]
            )
        try:
            engine = RapidOCR(params=params) if params else RapidOCR()
        except Exception as exc:
            raise OcrUnavailableError(f"rapidocr init failed: {exc}") from exc
        _quiet()
        return engine

    def warm(self) -> None:
        self._engine_instance()

    def _engine_instance(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = self._build()
        return self._engine

    # -- inference -------------------------------------------------------
    def recognize(self, img: Image.Image) -> list[OcrLine]:
        engine = self._engine_instance()
        arr = np.asarray(img.convert("RGB"))
        try:
            result = engine(arr)
        except Exception as exc:
            raise OcrFailedError(f"rapidocr inference failed: {exc}") from exc

        if result is None or result.boxes is None or result.txts is None:
            return []

        w, h = img.size
        lines: list[OcrLine] = []
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            text = (text or "").strip()
            if not text:
                continue
            pts = [(float(p[0]), float(p[1])) for p in box]
            x0, y0, x1, y1 = _polygon_to_bbox(pts)
            if x1 <= x0 or y1 <= y0:
                continue
            lines.append(
                OcrLine(
                    text=text,
                    score=float(score),
                    bbox=BBox(x0=x0 / w, y0=y0 / h, x1=x1 / w, y1=y1 / h),
                    px_box=(x0, y0, x1, y1),
                    polygon=pts,
                )
            )
        return lines
