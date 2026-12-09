"""Lazy singleton access to the Cactus Mirage runtime.

`cactus.Mirage()` loads a 22 MB weight archive into a shared C++ engine. The
first construction may download the engine and weights from Hugging Face; every
later run reads the cached files. Constructing it once per process keeps the
model resident and avoids paying the load cost per image.

Nothing here is called unless the user has already chosen a Mirage stage.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from lens.errors import OcrUnavailableError

_LOCK = threading.Lock()
_INSTANCE: Any | None = None
_FAILED: str | None = None


def _prepare_environment() -> None:
    # Opt out of telemetry before the package is imported; it reads these at
    # import time.
    os.environ.setdefault("CACTUS_TELEMETRY", "0")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    # Keep the engine from spawning more threads than the pipeline needs; OCR
    # and scene extraction run back to back, not in parallel.
    os.environ.setdefault("CACTUS_NUM_THREADS", "4")


def package_available() -> bool:
    try:
        import cactus  # noqa: F401
    except Exception:  # noqa: BLE001 - an absent optional dependency is not an error
        return False
    return True


def get_mirage():
    """Return the shared Mirage instance, constructing it on first use."""
    global _INSTANCE, _FAILED
    if _INSTANCE is not None:
        return _INSTANCE
    if _FAILED is not None:
        raise OcrUnavailableError(_FAILED)

    with _LOCK:
        if _INSTANCE is not None:
            return _INSTANCE
        _prepare_environment()
        try:
            import cactus
        except Exception as exc:  # pragma: no cover - import guard
            _FAILED = f"cactus-compute is not installed: {exc}"
            raise OcrUnavailableError(_FAILED) from exc
        try:
            _INSTANCE = cactus.Mirage()
        except Exception as exc:  # pragma: no cover - model/cache failure
            _FAILED = (
                "the local Mirage model could not be loaded. Its weights are "
                f"downloaded on first use; check the network once, then retry. ({exc})"
            )
            raise OcrUnavailableError(_FAILED) from exc
    return _INSTANCE


def reset_for_tests() -> None:
    """Drop the cached instance. Used by tests only."""
    global _INSTANCE, _FAILED
    with _LOCK:
        _INSTANCE = None
        _FAILED = None
