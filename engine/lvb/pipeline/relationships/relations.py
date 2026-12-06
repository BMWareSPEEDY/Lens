"""Stage 6 - relationship reconstruction.

Deterministic geometry only. The rules are intentionally narrow:

  * a label is linked to an object only if a leader line starts at the label and
    ends on the object
  * text fully inside a shape belongs to that shape
  * a shape fully inside another shape is inside it

Anything weaker becomes a stated uncertainty rather than a stored relationship,
which keeps the output honest.
"""

from __future__ import annotations

import math
import re

from lvb.ir import BBox, Region, Relationship, Uncertainty

LABEL_MAX_CHARS = 60

# A callout label is a *name*: "Chloroplast", "Cell wall", "Ventricle". OCR of a
# displayed formula gives symbols instead ("ζ(s)", "ns", "n=1", "1"), which must
# not each be reported as a label whose target is unclear. A word of three Latin
# letters, or two CJK/kana/hangul characters, is the cheapest useful test.
_WORDY = re.compile(r"[^\W\d_]{3,}")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{2,}")


def looks_like_label(text: str) -> bool:
    """True when the text reads as a label rather than an equation fragment."""
    text = text.strip()
    if not text or len(text) > LABEL_MAX_CHARS:
        return False
    return bool(_WORDY.search(text) or _CJK.search(text))


def is_label(region: Region) -> bool:
    text = (region.text or "").strip()
    if not text or len(text) > LABEL_MAX_CHARS:
        return False
    return not (
        text.endswith((".", "?", "!", ":")) and len(text.split()) > 6
    )


def _endpoints(region: Region) -> list[tuple[float, float]]:
    p0 = region.attributes.get("p0")
    p1 = region.attributes.get("p1")
    if not p0 or not p1:
        return []
    return [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]


def _point_box_distance(box: BBox, x: float, y: float) -> float:
    dx = max(box.x0 - x, 0.0, x - box.x1)
    dy = max(box.y0 - y, 0.0, y - box.y1)
    return math.hypot(dx, dy)


def _point_outline_distance(box: BBox, x: float, y: float) -> float:
    """Distance from a point to the box *outline*, not to its filled area.

    A leader line ends on the edge of the structure it names. That edge point is
    also deep inside any enclosing outline, so filled-area distance would always
    prefer the outer boundary. Measuring to the outline instead makes the small
    structure the clear winner.
    """
    if box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1:
        return min(x - box.x0, box.x1 - x, y - box.y0, box.y1 - y)
    return _point_box_distance(box, x, y)


def _find_object_at(
    objects: list[Region], x: float, y: float, pad: float
) -> tuple[Region | None, float]:
    """Pick the structure a pointer endpoint lands on."""
    best: tuple[float, float, Region] | None = None
    for obj in objects:
        dist = _point_outline_distance(obj.bbox, x, y)
        if dist > pad:
            continue
        # Same distance => the smaller, more specific structure wins.
        key = (round(dist / 0.01) * 0.01, obj.bbox.area)
        if best is None or key[0] < best[0] - 1e-9 or (
            abs(key[0] - best[0]) <= 1e-9 and key[1] < best[1]
        ):
            best = (key[0], key[1], obj)
    if best is None:
        return None, 1e9
    return best[2], best[0]


def reconstruct(
    regions: list[Region],
    *,
    types: list[str],
    text_inside: list[tuple[str, str]] | None = None,
) -> tuple[list[Relationship], list[Uncertainty]]:
    objects = [r for r in regions if r.kind == "object"]
    connectors = [r for r in regions if r.kind == "shape" and "p0" in r.attributes]
    texts = [r for r in regions if r.kind == "text" and (r.text or "").strip()]

    relationships: list[Relationship] = []
    uncertainties: list[Uncertainty] = []
    linked_labels: set[str] = set()
    unresolved_labels: set[str] = set()

    # Callout arrows only exist in diagrams and charts. Running the leader-line
    # rules over a screenshot's interface text produces a page of "its target is
    # unclear" noise, which is worse than saying nothing.
    leader_lines = "diagram" in types or "chart" in types

    for text in (texts if leader_lines else []):
        if not is_label(text):
            continue
        # Callout lines start within about one line-height of the label; using a
        # fixed fraction breaks for small and large type alike.
        pad = max(0.02, 1.4 * text.bbox.height)
        resolved: list[tuple[int, float, float, Region, float, float, Region, float]] = []
        unresolved: list[tuple[float, float, Region]] = []
        for con in connectors:
            eps = _endpoints(con)
            if len(eps) != 2:
                continue
            for idx, (px, py) in enumerate(eps):
                dist = _point_box_distance(text.bbox, px, py)
                if dist > pad:
                    continue
                fx, fy = eps[1 - idx]
                # The far end must lead away from the label, not back into it.
                if _point_box_distance(text.bbox, fx, fy) <= dist:
                    continue
                obj, obj_dist = _find_object_at(objects, fx, fy, pad=0.02)
                if obj is None:
                    obj, obj_dist = _find_object_at(objects, fx, fy, pad=0.05)
                seg_len = float(con.attributes.get("length_px", 0))
                if obj is not None:
                    # A specific structure beats the large outline that encloses
                    # it, even if the outline is marginally closer to the label.
                    is_large = 1 if float(
                        obj.attributes.get("area_frac", 1.0)
                    ) >= 0.15 else 0
                    dist_bucket = round(dist / 0.01) * 0.01
                    resolved.append(
                        (is_large, dist_bucket, -seg_len, con, fx, fy, obj, obj_dist)
                    )
                elif seg_len >= 18:
                    unresolved.append((dist, -seg_len, con))

        if not resolved:
            # A symbol cluster is not a mislabelled arrow. Only word-like text
            # earns a "target is unclear" note; otherwise one formula produced
            # four spurious uncertainties, one per token.
            if unresolved and looks_like_label(text.text):
                # Key, not tuple order: equal distance and length would fall
                # through to comparing the Region objects.
                unresolved.sort(key=lambda item: (item[0], item[1]))
                _, _, con = unresolved[0]
                eps = _endpoints(con)
                # Report the endpoint that is farther from the label.
                fx, fy = max(eps, key=lambda p: _point_box_distance(text.bbox, p[0], p[1]))
                unresolved_labels.add(text.id)
                uncertainties.append(
                    Uncertainty(
                        text=(
                            f"The leader line from “{text.text}” ends where no distinct "
                            f"structure was detected, so its target is unclear."
                        ),
                        severity="medium",
                        related_ids=[text.id, con.id],
                    )
                )
            continue

        resolved.sort(key=lambda r: (r[0], r[1], r[2]))
        _, _, _, con, fx, fy, obj, obj_dist = resolved[0]

        inside = obj.bbox.contains_point(fx, fy, pad=0.005)
        confidence = 0.9 if inside and obj_dist == 0 else 0.72 if obj_dist <= 0.02 else 0.55
        if text.confidence is not None:
            confidence *= min(1.0, 0.6 + text.confidence * 0.5)
        status = "observed" if confidence >= 0.78 else "candidate"
        relationships.append(
            Relationship(
                source=text.id,
                relation="points_to",
                target=obj.id,
                confidence=round(min(0.95, confidence), 3),
                status=status,
                basis="arrow" if con.attributes.get("angle_deg") is not None else "geometry",
                note=None if inside else "leader line ends next to the structure, not inside it",
            )
        )
        linked_labels.add(text.id)

    for text_id, obj_id in text_inside or []:
        relationships.append(
            Relationship(
                source=text_id,
                relation="belongs_to",
                target=obj_id,
                confidence=0.85,
                status="observed",
                basis="geometry",
                note="label is drawn inside the shape",
            )
        )
        linked_labels.add(text_id)

    # Containment between objects: report only the *direct* container of each
    # shape, otherwise every label reads as "inside" three nested boxes.
    containers: dict[str, tuple[float, Region]] = {}
    for a in objects:
        best: tuple[float, Region] | None = None
        for b in objects:
            if a.id == b.id or b.bbox.area <= a.bbox.area:
                continue
            # Only talk about nesting inside a *specific* structure. "The cell
            # outline contains everything" is true but useless in an AI prompt.
            b_frac = float(b.attributes.get("area_frac", b.bbox.area))
            if b_frac > 0.15:
                continue
            if a.bbox.iou(b.bbox) > 0.55:
                continue  # duplicate detection, not nesting
            ix0, iy0 = max(a.bbox.x0, b.bbox.x0), max(a.bbox.y0, b.bbox.y0)
            ix1, iy1 = min(a.bbox.x1, b.bbox.x1), min(a.bbox.y1, b.bbox.y1)
            cover = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0) / max(1e-9, a.bbox.area)
            if cover > 0.92 and (best is None or b.bbox.area < best[0]):
                best = (b.bbox.area, b)
        if best is not None:
            containers[a.id] = best

    for a_id, (_, parent) in list(containers.items())[:8]:
        relationships.append(
            Relationship(
                source=a_id,
                relation="inside",
                target=parent.id,
                confidence=0.85,
                status="observed",
                basis="geometry",
                note="bounding box fully enclosed",
            )
        )

    # Never let a diagram read as though everything was understood.
    if "diagram" in types:
        unlinked = [
            t for t in texts
            if is_label(t) and looks_like_label(t.text)
            and t.id not in linked_labels and t.id not in unresolved_labels
        ]
        if unlinked:
            names = [f"“{(t.text or '').strip()}”" for t in unlinked[:4]]
            extra = "" if len(unlinked) <= 4 else f" and {len(unlinked) - 4} more"
            if len(names) == 1:
                joined = names[0]
                subject, verb = "the label", "it refers to"
            else:
                joined = (
                    f"{names[0]} and {names[1]}"
                    if len(names) == 2
                    else ", ".join(names[:-1]) + f" and {names[-1]}"
                )
                subject, verb = "the labels", "they refer to"
            uncertainties.append(
                Uncertainty(
                    text=(
                        f"No connector or container links {subject} {joined}{extra} to "
                        f"a shape, so what {verb} is not established."
                    ),
                    severity="medium",
                    related_ids=[t.id for t in unlinked[:6]],
                )
            )

    # A formula, not a diagram. Say so once instead of pretending the symbols
    # are labels that failed to link.
    if (
        "diagram" in types
        and texts
        and not relationships
        and not any(looks_like_label(t.text) for t in texts)
    ):
        uncertainties.append(
            Uncertainty(
                text=(
                    "The text reads as symbols or a formula rather than labels, "
                    "and no structure could be linked to it."
                ),
                severity="low",
            )
        )

    # Two targets with near-equal evidence is a contradiction, not a fact.
    by_source: dict[str, list[Relationship]] = {}
    for rel in relationships:
        if rel.relation == "points_to":
            by_source.setdefault(rel.source, []).append(rel)
    for source, rels in by_source.items():
        if len(rels) < 2:
            continue
        rels.sort(key=lambda r: -r.confidence)
        if rels[0].confidence - rels[1].confidence < 0.08:
            for rel in rels:
                rel.status = "uncertain"
                rel.confidence = round(min(rel.confidence, 0.55), 3)
            label = next((t.text for t in texts if t.id == source), source)
            uncertainties.append(
                Uncertainty(
                    text=(
                        f"The label “{label}” could point to more than one structure; "
                        f"the association is not resolved."
                    ),
                    severity="high",
                    related_ids=[source] + [r.target for r in rels],
                )
            )

    return relationships, uncertainties
