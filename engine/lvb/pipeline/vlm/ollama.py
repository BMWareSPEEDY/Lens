"""Optional local vision-language model, via Ollama's HTTP API.

Rules this module enforces:
  * off unless explicitly enabled
  * never the source of extracted text or coordinates
  * output is stored as `VlmNote` (interpretation), never as a region fact
  * a model that is missing or slow degrades to a warning, not a failed job
"""

from __future__ import annotations

import base64
import io
import json
import re

import httpx
from PIL import Image

from lvb.config import EngineConfig
from lvb.ir import VlmNote

PROMPT = """You are helping a text-only AI read an image that cannot be uploaded.

You will receive the image, plus the text an OCR engine already extracted.

Only describe what is visibly supported. Do not guess labels, numbers or
relationships. If something is unreadable, say so.

Return JSON only, with this shape:
{
  "image_kind": "short factual description of what kind of image this is",
  "statements": ["up to 6 short factual observations about visible structure"],
  "ambiguous": ["things a reader should verify"]
}

OCR text follows:
---
<<OCR_TEXT>>
---
"""

# The prompt is a literal JSON example, so it is filled by replacement rather
# than str.format: braces in the example are not placeholders.
OCR_PLACEHOLDER = "<<OCR_TEXT>>"


def _b64_png(img: Image.Image, max_side: int = 1280) -> str:
    copy = img.copy()
    copy.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    copy.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OllamaVlm:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg

    # -- availability ----------------------------------------------------
    def available(self) -> bool:
        try:
            r = httpx.get(f"{self.cfg.vlm_base_url}/api/tags", timeout=2.0, trust_env=False)
            if r.status_code != 200:
                return False
            names = [m.get("name", "") for m in r.json().get("models", [])]
            return any(n == self.cfg.vlm_model or n.startswith(self.cfg.vlm_model + ":")
                       for n in names)
        except Exception:  # noqa: BLE001 - Ollama is optional; absence is not an error
            return False

    def model_present(self) -> bool:
        return self.available()

    # -- inference -------------------------------------------------------
    def annotate(self, img: Image.Image, ocr_text: str) -> tuple[list[VlmNote], str | None]:
        payload = {
            "model": self.cfg.vlm_model,
            "prompt": PROMPT.replace(
                OCR_PLACEHOLDER, ocr_text[:6000] or "(no text extracted)"
            ),
            "images": [_b64_png(img)],
            "stream": False,
            # Reasoning models spend the whole token budget thinking unless
            # asked not to. Ollama rejects the flag for models that do not
            # support it, which is handled below.
            "think": False,
            "options": {"temperature": 0.1, "num_predict": 600},
        }
        try:
            r = httpx.post(
                f"{self.cfg.vlm_base_url}/api/generate",
                json=payload,
                timeout=self.cfg.vlm_timeout_s,
            )
            if r.status_code == 400 and "think" in r.text.lower():
                payload.pop("think", None)
                r = httpx.post(
                    f"{self.cfg.vlm_base_url}/api/generate",
                    json=payload,
                    timeout=self.cfg.vlm_timeout_s,
                )
            r.raise_for_status()
            data = r.json()
            # If a model still reasons, the answer may land in `thinking`.
            body = data.get("response", "") or data.get("thinking", "")
        except Exception as exc:  # noqa: BLE001 - optional stage, never fatal
            return [], f"vision model call failed: {exc}"

        data = _extract_json(body)
        if data is None:
            return [], "vision model returned malformed JSON; its output was discarded"

        notes: list[VlmNote] = []
        kind = (data.get("image_kind") or "").strip()
        if kind:
            notes.append(VlmNote(text=kind, kind="overview",
                                 confidence=0.55, model=self.cfg.vlm_model))
        for s in (data.get("statements") or [])[:6]:
            s = str(s).strip()
            if s:
                notes.append(VlmNote(text=s, kind="object",
                                     confidence=0.5, model=self.cfg.vlm_model))
        for a in (data.get("ambiguous") or [])[:6]:
            a = str(a).strip()
            if a:
                notes.append(VlmNote(text=a, kind="ambiguity",
                                     confidence=0.4, model=self.cfg.vlm_model))
        return notes, None


def _extract_json(raw: str) -> dict | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
