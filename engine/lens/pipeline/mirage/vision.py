"""Mirage scene understanding: what is in the image and how it relates.

This is the semantic layer, not the text layer. OCR is handled by the tiled
backend; this stage names the scene and the non-text objects, and turns Mirage's
scene graph into plain phrases.

Everything it produces is marked as model-assisted in the IR and the Markdown.
A 51M-parameter model is useful for orientation and for drawing attention to a
region, but it is not a measurement instrument.
"""

from __future__ import annotations

import re

from PIL import Image

from lens.errors import VlmUnavailableError
from lens.ir import BBox, SceneInfo, VisualObject
from lens.pipeline.mirage.runtime import get_mirage

# Names that only duplicate what OCR already returns.
_TEXT_NAMES = re.compile(
    r"^(text|text label|label|writing|handwriting|word|text block|text line|"
    r"text box|textbox|line of text|paragraph|sentence|body text|caption|"
    r"heading|title)$",
    re.IGNORECASE,
)

# The page itself. Always present, never informative.
_PAGE_NAMES = re.compile(r"^(document|page|paper|sheet|whiteboard)$", re.IGNORECASE)

MAX_OBJECTS = 20


def _normalise_box(box: list | tuple | None) -> BBox | None:
    if not box or len(box) != 4:
        return None
    x0, y0, x1, y1 = (float(v) / 1000.0 for v in box)
    x0, x1 = sorted((max(0.0, x0), min(1.0, x1)))
    y0, y1 = sorted((max(0.0, y0), min(1.0, y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def _scene_phrase(scene: object) -> str | None:
    if isinstance(scene, str):
        return scene.strip() or None
    if not isinstance(scene, dict):
        return None
    bits = []
    for key, value in scene.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, dict):
            continue
        bits.append(f"{key.replace('_', ' ')}: {value}")
    return " · ".join(bits) or None


def _relation_phrase(predicate: str, subject: str, obj: str) -> str:
    pred = predicate.replace("_", " ")
    if pred in {"part of", "part_of"}:
        return f"{subject} is part of {obj}"
    if pred in {"on", "attached to", "connected to"}:
        return f"{subject} is {pred} {obj}"
    return f"{subject} {pred} {obj}"


class MirageVision:
    """Wrap one `describe(..., sections=["scene", "objects", "relations"])` call."""

    model = "Cactus-Compute/mirage"

    def __init__(self, *, engine=None, max_objects: int = MAX_OBJECTS):
        self._engine = engine
        self.max_objects = max_objects

    def engine(self):
        if self._engine is None:
            self._engine = get_mirage()
        return self._engine

    def warm(self) -> None:
        self.engine()

    def describe(self, img: Image.Image) -> SceneInfo:
        try:
            result = self.engine().describe(
                img,
                sections=["scene", "objects", "relations"],
                max_objects=self.max_objects,
            )
        except Exception as exc:
            raise VlmUnavailableError(f"Mirage scene stage failed: {exc}") from exc

        objects: list[VisualObject] = []
        id_to_name: dict[int, str] = {}
        seen: set[tuple[str, int, int]] = set()
        for raw in result.get("objects", []) or []:
            name = (raw.get("name") or "").strip()
            if not name or _TEXT_NAMES.match(name) or _PAGE_NAMES.match(name):
                # OCR reads text better than a 51M-parameter captioner does, and
                # "document (center) - color: white" describes every page.
                continue
            score = float(raw.get("score") or 0.0)
            if score < 0.45:
                continue
            box = _normalise_box(raw.get("bbox"))
            key = (name.lower(), int((box.x0 if box else 0) * 100), int((box.y0 if box else 0) * 100))
            if key in seen:
                continue
            seen.add(key)
            obj_id = raw.get("id")
            if isinstance(obj_id, int) and name not in id_to_name.values():
                id_to_name.setdefault(obj_id, name)
            description = raw.get("description")
            attributes: dict[str, object] = {}
            if isinstance(description, dict):
                attributes.update(
                    {str(k): v for k, v in description.items() if v not in (None, "")}
                )
            position = raw.get("position")
            if position:
                attributes["position"] = position
            objects.append(
                VisualObject(
                    id=f"vis_{len(objects) + 1}",
                    name=name,
                    position=position if isinstance(position, str) else None,
                    bbox=box,
                    attributes=attributes,
                    confidence=round(score, 3),
                )
            )
            if len(objects) >= self.max_objects:
                break

        relations: list[str] = []
        for rel in result.get("relations", []) or []:
            subject = rel.get("subject")
            obj = rel.get("object")
            predicate = (rel.get("predicate") or "").strip()
            if not predicate or subject not in id_to_name or obj not in id_to_name:
                continue
            phrase = _relation_phrase(predicate, id_to_name[subject], id_to_name[obj])
            if phrase not in relations:
                relations.append(phrase)

        summary = _scene_phrase(result.get("scene"))
        return SceneInfo(
            summary=summary,
            objects=objects,
            relations=relations[:12],
            model=self.model,
        )
