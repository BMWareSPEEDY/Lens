"""Apple Vision OCR backend using macOS Vision framework via a cached Swift helper."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from lens.errors import OcrFailedError
from lens.ir import BBox
from lens.pipeline.ocr.base import OcrLine

_SWIFT_SOURCE = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else {
    fputs("Usage: lens_vision_ocr <image_path>\n", stderr)
    exit(2)
}

let imagePath = CommandLine.arguments[1]
guard let nsImage = NSImage(contentsOfFile: imagePath),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image\n", stderr)
    exit(1)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["en-US"]

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fputs("Vision error: \(error)\n", stderr)
    exit(1)
}

struct OcrItem: Codable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

var items: [OcrItem] = []
for obs in request.results ?? [] {
    guard let top = obs.topCandidates(1).first else { continue }
    let box = obs.boundingBox
    items.append(OcrItem(
        text: top.string,
        confidence: top.confidence,
        x: Double(box.origin.x),
        y: Double(box.origin.y),
        width: Double(box.size.width),
        height: Double(box.size.height)
    ))
}

let encoder = JSONEncoder()
if let data = try? encoder.encode(items), let json = String(data: data, encoding: .utf8) {
    print(json)
} else {
    print("[]")
}
"""


def _helper_bin_path() -> Path:
    cache_dir = Path(tempfile.gettempdir()) / "lens_vision_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "lens_vision_ocr"


def _ensure_helper() -> Path:
    bin_path = _helper_bin_path()
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path
    src_path = bin_path.with_suffix(".swift")
    src_path.write_text(_SWIFT_SOURCE, encoding="utf-8")
    try:
        subprocess.run(
            ["swiftc", "-O", str(src_path), "-o", str(bin_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        raise OcrFailedError(f"Failed to compile Apple Vision OCR helper: {exc}") from exc
    return bin_path


class AppleVisionBackend:
    name = "apple_vision"

    def __init__(self, *, min_confidence: float = 0.30):
        self.min_confidence = min_confidence

    def warm(self) -> None:
        _ensure_helper()

    def recognize(self, img: Image.Image) -> list[OcrLine]:
        bin_path = _ensure_helper()
        w, h = img.size
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            img.convert("RGB").save(tmp_path, format="PNG")
            proc = subprocess.run(
                [str(bin_path), str(tmp_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            raw_items = json.loads(proc.stdout or "[]")
        except Exception as exc:
            raise OcrFailedError(f"Apple Vision OCR failed: {exc}") from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        lines: list[OcrLine] = []
        for item in raw_items:
            text = (item.get("text") or "").strip()
            if not text:
                continue
            score = float(item.get("confidence", 0.0))
            if score < self.min_confidence * 0.5:
                continue
            x0 = max(0.0, min(1.0, float(item["x"])))
            bw = max(0.0, float(item["width"]))
            by = float(item["y"])
            bh = max(0.0, float(item["height"]))
            # Vision uses bottom-left origin; convert to top-left origin.
            y0 = max(0.0, min(1.0, 1.0 - (by + bh)))
            x1 = max(x0, min(1.0, x0 + bw))
            y1 = max(y0, min(1.0, 1.0 - by))
            px_box = (x0 * w, y0 * h, x1 * w, y1 * h)
            lines.append(
                OcrLine(
                    text=text,
                    score=score,
                    bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
                    px_box=px_box,
                )
            )
        return lines
