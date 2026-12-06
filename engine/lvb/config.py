"""Engine configuration.

Everything here is a *local* default. Nothing in this module causes a network
call; model downloads happen only inside an OCR backend's first initialisation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Limits:
    """Hard input limits. Exceeding them produces a clear, typed error."""

    max_pixels: int = 40_000_000          # ~40 MP, plenty for screenshots/scans
    max_bytes: int = 40 * 1024 * 1024     # 40 MB file
    min_side: int = 24                    # reject effectively empty images
    ocr_max_side: int = 2400              # downscale ceiling for the OCR model
    thumbnail_side: int = 1200


@dataclass
class EngineConfig:
    # OCR
    ocr_backend: str = "rapidocr"         # "rapidocr" | "tesseract"
    ocr_min_confidence: float = 0.30      # below this, keep the region but flag it
    ocr_use_angle_cls: bool = True

    # Layout / structure
    enable_tables: bool = True
    enable_charts: bool = True
    enable_diagrams: bool = True
    enable_relationships: bool = True

    # Vision-language model (optional, off by default; never used silently)
    enable_vlm: bool = False
    vlm_model: str = field(
        default_factory=lambda: os.environ.get("LVB_VLM_MODEL", "gemma4:e2b")
    )
    vlm_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "LVB_OLLAMA_URL", "http://127.0.0.1:11434"
        )
    )
    vlm_timeout_s: float = 90.0

    # Behaviour
    language_hint: str | None = "en"
    strict_validation: bool = True
    limits: Limits = field(default_factory=Limits)

    @classmethod
    def from_env(cls) -> EngineConfig:
        cfg = cls()
        cfg.ocr_backend = os.environ.get("LVB_OCR_BACKEND", cfg.ocr_backend)
        cfg.enable_vlm = _env_flag("LVB_ENABLE_VLM", cfg.enable_vlm)
        return cfg

    def public(self) -> dict:
        """Config safe to hand to the UI (no secrets exist, but keep it tidy)."""
        return {
            "ocr_backend": self.ocr_backend,
            "enable_tables": self.enable_tables,
            "enable_charts": self.enable_charts,
            "enable_diagrams": self.enable_diagrams,
            "enable_relationships": self.enable_relationships,
            "enable_vlm": self.enable_vlm,
            "vlm_model": self.vlm_model if self.enable_vlm else None,
        }
