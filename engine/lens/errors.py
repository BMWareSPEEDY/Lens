"""Typed errors surfaced to the UI with actionable messages.

Each error carries a stable code the frontend can switch on, plus a message
written for a human, not a developer.
"""

from __future__ import annotations


class LensError(Exception):
    code = "LENS_E_UNKNOWN"
    stage = "unknown"

    def __init__(self, message: str, *, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail

    def to_dict(self) -> dict:
        payload = {
            "code": self.code,
            "stage": self.stage,
            "message": self.message,
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


class UnsupportedFormatError(LensError):
    code = "LENS_E_FORMAT"
    stage = "load"

    def __init__(self, detail: str | None = None):
        super().__init__(
            "That file is not a supported image. Use PNG, JPEG, WebP, BMP, TIFF or GIF.",
            detail=detail,
        )


class CorruptImageError(LensError):
    code = "LENS_E_CORRUPT"
    stage = "load"

    def __init__(self, detail: str | None = None):
        super().__init__(
            "The image could not be decoded. It may be truncated or corrupted.",
            detail=detail,
        )


class ImageTooLargeError(LensError):
    code = "LENS_E_TOO_LARGE"
    stage = "load"

    def __init__(self, detail: str | None = None):
        super().__init__(
            "This image is larger than the supported size limit. "
            "Resize it or crop the part you need.",
            detail=detail,
        )


class ImageTooSmallError(LensError):
    code = "LENS_E_TOO_SMALL"
    stage = "load"

    def __init__(self, detail: str | None = None):
        super().__init__(
            "This image is too small to analyse usefully.", detail=detail
        )


class OcrUnavailableError(LensError):
    code = "LENS_E_OCR_UNAVAILABLE"
    stage = "ocr"

    def __init__(self, detail: str | None = None):
        super().__init__(
            "The local OCR engine is not available. Re-run the setup step, "
            "then try again.",
            detail=detail,
        )


class OcrFailedError(LensError):
    code = "LENS_E_OCR_FAILED"
    stage = "ocr"

    def __init__(self, detail: str | None = None):
        super().__init__("Text extraction failed for this image.", detail=detail)


class VlmUnavailableError(LensError):
    code = "LENS_E_VLM_UNAVAILABLE"
    stage = "vlm"

    def __init__(self, detail: str | None = None):
        super().__init__(
            "The local vision model is enabled but not reachable. "
            "Start Ollama, or turn the vision model off.",
            detail=detail,
        )


class CancelledError(LensError):
    code = "LENS_E_CANCELLED"
    stage = "pipeline"

    def __init__(self, detail: str | None = None):
        super().__init__("Processing was cancelled.", detail=detail)
