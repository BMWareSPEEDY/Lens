"""Tesseract fallback backend.

Uses the `tesseract` binary over TSV so no Python wrapper dependency is needed.
Kept because it is tiny and useful as a baseline in benchmarks, not as the
default (its boxes and screenshot accuracy are worse).
"""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
import tempfile

from PIL import Image

from lens.errors import OcrFailedError, OcrUnavailableError
from lens.ir import BBox
from lens.pipeline.ocr.base import OcrLine


class TesseractBackend:
    name = "tesseract"

    def __init__(self, min_confidence: float = 0.30, language: str = "eng"):
        self.min_confidence = min_confidence
        self.language = language

    def _binary(self) -> str:
        path = shutil.which("tesseract")
        if not path:
            raise OcrUnavailableError("the `tesseract` binary is not on PATH")
        return path

    def warm(self) -> None:
        self._binary()

    def recognize(self, img: Image.Image) -> list[OcrLine]:
        binary = self._binary()
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            img.convert("RGB").save(tmp.name, format="PNG")
            try:
                proc = subprocess.run(
                    [binary, tmp.name, "-", "--psm", "3", "tsv"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise OcrFailedError("tesseract timed out") from exc
        if proc.returncode != 0:
            raise OcrFailedError(proc.stderr.strip()[:400] or "tesseract failed")

        w, h = img.size
        rows = list(csv.DictReader(io.StringIO(proc.stdout), delimiter="\t"))
        # Tesseract emits one row per word; rebuild lines by (block, par, line).
        buckets: dict[tuple[str, str, str], list[dict]] = {}
        for row in rows:
            if (row.get("level") or "").strip() != "5":
                continue
            text = (row.get("text") or "").strip()
            if not text:
                continue
            key = (row.get("block_num", ""), row.get("par_num", ""), row.get("line_num", ""))
            buckets.setdefault(key, []).append(row)

        lines: list[OcrLine] = []
        for words in buckets.values():
            words.sort(key=lambda r: int(r["left"]))
            text = " ".join(w["text"].strip() for w in words)
            confs = [float(w["conf"]) for w in words if float(w["conf"]) >= 0]
            score = (sum(confs) / len(confs) / 100.0) if confs else 0.0
            x0 = min(int(w["left"]) for w in words)
            y0 = min(int(w["top"]) for w in words)
            x1 = max(int(w["left"]) + int(w["width"]) for w in words)
            y1 = max(int(w["top"]) + int(w["height"]) for w in words)
            lines.append(
                OcrLine(
                    text=text,
                    score=score,
                    bbox=BBox(x0=x0 / w, y0=y0 / h, x1=x1 / w, y1=y1 / h),
                    px_box=(float(x0), float(y0), float(x1), float(y1)),
                )
            )
        return lines
