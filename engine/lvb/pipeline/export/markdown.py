"""Stage 8 - AI-ready Markdown generation.

Deterministic templates only. A language model is not needed to produce this,
and using one here would make unsupported claims easy, which is the opposite of
the product's promise.
"""

from __future__ import annotations

from lvb.ir import ChartSeries, Document, FigureInfo, Region, Relationship

PROMPT_WRAPPER = (
    "You are receiving a text reconstruction of an image, not the original image. "
    "Treat the extracted information as a best-effort representation. Distinguish "
    "stated facts from uncertain interpretations. Do not invent missing visual "
    "details. If the user's question depends on an uncertain detail, ask for "
    "clarification."
)

MODE_DETAILED = "detailed"
MODE_CONCISE = "concise"
MODE_TEXT = "text_only"
MODES = (MODE_DETAILED, MODE_CONCISE, MODE_TEXT)

TYPE_LABELS = {
    "screenshot": "Screenshot / UI capture",
    "document": "Document or scanned page",
    "worksheet": "Worksheet",
    "diagram": "Labelled diagram",
    "chart": "Chart",
    "table": "Table",
    "photograph": "Photograph",
    "unknown": "Unknown or mixed content",
}


def _type_line(doc: Document) -> str:
    if not doc.image_types:
        return TYPE_LABELS["unknown"]
    names = [TYPE_LABELS.get(t, t.title()) for t in doc.image_types]
    if len(names) == 1:
        return names[0]
    return "Mixed content: " + " + ".join(names)


def _band_word(band: str) -> str:
    return {
        "high": "high confidence",
        "medium": "medium confidence",
        "needs_review": "needs review",
    }[band]


def _rel_phrase(rel: Relationship, regions: dict[str, Region]) -> str:
    src = regions.get(rel.source)
    dst = regions.get(rel.target)
    src_text = (src.text or src.label or rel.source) if src else rel.source
    dst_text = (dst.label or dst.text or rel.target) if dst else rel.target

    if rel.relation == "points_to":
        base = f"“{src_text}” points to {dst_text}"
    elif rel.relation == "belongs_to":
        base = f"“{src_text}” is written inside {dst_text}"
    elif rel.relation == "inside":
        base = f"The {dst_text} contains the {src_text}"
    elif rel.relation == "same_series":
        base = f"“{src_text}” and “{dst_text}” are the same series"
    else:
        base = f"“{src_text}” {rel.relation.replace('_', ' ')} “{dst_text}”"

    if rel.status == "observed" and rel.band == "high":
        suffix = " (directly observed)"
    elif rel.status == "candidate" or rel.band == "medium":
        suffix = " (inferred from layout; verify)"
    else:
        suffix = " (uncertain)"
    if rel.note:
        suffix = suffix[:-1] + f"; {rel.note})"
    return base + suffix


def _series_line(s: ChartSeries) -> str:
    trend = {
        "rising": "rises across the plot",
        "falling": "falls across the plot",
        "flat": "stays roughly level",
        "unclear": "trend could not be measured reliably",
        "unknown": "trend not measured",
    }[s.trend]
    colour = ""
    if s.colour_rgb:
        colour = f", colour RGB{s.colour_rgb}"
    return f"- “{s.name}” ({s.evidence}{colour}) — {trend}"


def _overview(doc: Document) -> str | None:
    if doc.overview:
        return doc.overview
    parts = []
    n_labels = sum(1 for r in doc.regions if r.kind == "text" and r.text)
    n_objects = sum(1 for r in doc.regions if r.kind == "object")
    if n_labels:
        parts.append(f"{n_labels} text element{'s' if n_labels != 1 else ''}")
    if n_objects:
        parts.append(f"{n_objects} distinct visual shape{'s' if n_objects != 1 else ''}")
    if doc.tables:
        t = doc.tables[0]
        parts.append(f"a {t.n_rows}x{t.n_cols} table")
    if doc.chart:
        parts.append(f"a {doc.chart.chart_type} chart")
    if doc.figures:
        parts.append(
            f"{len(doc.figures)} drawn figure{'s' if len(doc.figures) != 1 else ''}"
        )
    if not parts:
        return None
    joined = ", ".join(parts[:-1])
    tail = parts[-1] if len(parts) == 1 else f"and {parts[-1]}"
    return f"The image contains {joined + (' ' if joined else '')}{tail}."


def _figure_line(index: int, fig: FigureInfo) -> str:
    shape = fig.shape or "drawn figure"
    bits = [f"**Figure {index}**: {shape}"]
    for marker in fig.markers:
        if marker.kind == "circle":
            label = "small circle"
        elif marker.kind == "cross":
            label = "small cross"
        else:
            label = "small marker"
        bits.append(f"{label} at {marker.position} ({marker.angle_deg:.0f}°)")
    if not fig.markers:
        bits.append("no attached markers detected")
    return "; ".join(bits) + "."


def _structure_sections(doc: Document) -> list[str]:
    out: list[str] = []

    if doc.tables:
        out.append("### Table")
        if doc.chart:
            out.append("")
        for table in doc.tables:
            out.append(table.to_markdown())
            out.append("")
            out.append(
                f"({table.n_rows} rows x {table.n_cols} columns, "
                f"{_band_word('high' if (table.confidence or 0) > 0.75 else 'medium')})"
            )
            for note in table.uncertainties:
                out.append(f"- Note: {note}")
            out.append("")

    if doc.chart:
        c = doc.chart
        out.append("### Chart")
        out.append(f"- Chart type: {c.chart_type}")
        if c.title:
            out.append(f"- Title: “{c.title}”")
        x = c.x_axis
        y = c.y_axis
        if x.label or x.ticks:
            bits = [x.label or "unlabelled x-axis"]
            if x.unit:
                bits.append(f"unit: {x.unit}")
            if x.ticks:
                bits.append("visible ticks: " + ", ".join(x.ticks))
            out.append("- X-axis: " + "; ".join(bits))
        if y.label or y.ticks:
            bits = [y.label or "unlabelled y-axis"]
            if y.unit:
                bits.append(f"unit: {y.unit}")
            if y.ticks:
                bits.append("visible ticks: " + ", ".join(y.ticks))
            out.append("- Y-axis: " + "; ".join(bits))
        if c.series:
            out.append("- Series:")
            out.extend("  " + _series_line(s) for s in c.series)
        out.append("")

    if doc.figures:
        out.append("### Figures")
        out.append("")
        out.append(
            "Marker positions are measured from each figure's own centre, so they "
            "can be compared across options. Angles use image coordinates "
            "(0° = right, 90° = down)."
        )
        out.append("")
        for index, fig in enumerate(doc.figures, start=1):
            out.append("- " + _figure_line(index, fig))
        out.append("")

    objects = [r for r in doc.regions if r.kind == "object"]
    if objects:
        out.append("### Visual regions")
        for obj in objects[:20]:
            box = obj.bbox
            out.append(
                f"- {obj.label or 'region'} at "
                f"x {box.x0:.2f}–{box.x1:.2f}, y {box.y0:.2f}–{box.y1:.2f}"
            )
        if len(objects) > 20:
            out.append(f"- …and {len(objects) - 20} more small regions")
        out.append("")

    return out


def render_detailed(doc: Document, *, include_wrapper: bool = True,
                    include_instruction: bool = True) -> str:
    regions = {r.id: r for r in doc.regions}
    lines: list[str] = ["# Image context", ""]

    lines += ["## Image type", _type_line(doc), ""]

    overview = _overview(doc)
    if overview:
        suffix = " _(model-assisted interpretation, verify)_" if doc.overview_source == "vlm" else ""
        lines += ["## Overview", overview + suffix, ""]

    if doc.vlm_notes:
        lines.append("## Model-assisted notes")
        lines.append("")
        lines.append(
            f"These notes were produced by the local vision model "
            f"`{(doc.engine.vlm_model or 'unknown')}`. They are interpretations, "
            f"not extracted text, and are kept separate from the observations above."
        )
        lines.append("")
        for note in doc.vlm_notes:
            if note.kind == "ambiguity":
                continue
            lines.append(f"- {note.text}")
        ambiguous = [n.text for n in doc.vlm_notes if n.kind == "ambiguity"]
        if ambiguous:
            lines.append("")
            lines.append("The model asked for these to be verified:")
            for text in ambiguous:
                lines.append(f"- {text}")
        lines.append("")

    if doc.scene and (doc.scene.summary or doc.scene.objects or doc.scene.relations):
        lines.append("## Visual description")
        lines.append("")
        lines.append(
            f"_Model-assisted by the local `{doc.scene.model or 'vision model'}`. "
            "These are interpretations, not measurements; the extracted text and "
            "geometry below are the primary evidence._"
        )
        lines.append("")
        if doc.scene.summary:
            lines.append(f"- Scene: {doc.scene.summary}")
        for obj in doc.scene.objects[:12]:
            where = f" ({obj.position})" if obj.position else ""
            details = ", ".join(
                f"{key}: {value}"
                for key, value in obj.attributes.items()
                if key != "position" and not isinstance(value, (dict, list))
            )
            suffix = f" — {details}" if details else ""
            lines.append(f"- {obj.name}{where}{suffix}")
        if doc.scene.relations:
            lines.append("- Relations: " + "; ".join(doc.scene.relations))
        lines.append("")

    text_regions = [r for r in doc.regions if r.kind == "text" and (r.text or "").strip()]
    if text_regions:
        lines.append("## Extracted text")
        lines.append("")
        prev_block = None
        for r in text_regions:
            block = r.attributes.get("block_id")
            body = (r.text or "").strip()
            if r.band == "needs_review":
                body += "  [low-confidence read]"
            if prev_block is not None and block != prev_block:
                lines.append("")
            lines.append(body)
            prev_block = block
        lines.append("")

    structure = _structure_sections(doc)
    if structure:
        lines += ["## Structure", ""] + structure

    if doc.relationships:
        lines.append("## Relationships")
        for rel in doc.relationships:
            lines.append("- " + _rel_phrase(rel, regions))
        lines.append("")

    if doc.uncertainties:
        lines.append("## Uncertainties")
        for u in doc.uncertainties:
            prefix = {"high": "", "medium": "", "low": ""}[u.severity]
            lines.append(f"- {prefix}{u.text}")
        lines.append("")

    if doc.user_question:
        lines += ["## User's question", doc.user_question.strip(), ""]

    if include_instruction:
        lines += [
            "## Instruction for the AI",
            (
                "Use only the information above. Do not assume an uncertain label "
                "is correct. If a missing visual detail is necessary, ask the user "
                "to clarify it."
            ),
            "",
        ]

    if include_wrapper:
        lines += ["---", "", PROMPT_WRAPPER, ""]

    return "\n".join(lines).rstrip() + "\n"


def render_concise(doc: Document) -> str:
    regions = {r.id: r for r in doc.regions}
    lines = ["# Image context (concise)", ""]
    lines.append(f"Type: {_type_line(doc)}")
    overview = _overview(doc)
    if overview:
        lines.append(f"Summary: {overview}")

    if doc.chart:
        c = doc.chart
        bits = [f"{c.chart_type} chart"]
        if c.title:
            bits.append(f"title “{c.title}”")
        if c.x_axis.label:
            bits.append(f"x-axis {c.x_axis.label}")
        if c.y_axis.label:
            bits.append(f"y-axis {c.y_axis.label}")
        if c.series:
            bits.append("series: " + ", ".join(s.name for s in c.series))
        lines.append("Chart: " + "; ".join(bits))

    if doc.tables:
        t = doc.tables[0]
        header = t.grid()[0] if t.grid() else []
        lines.append(f"Table: {t.n_rows} rows x {t.n_cols} columns; header: {', '.join(header)}")

    if doc.figures:
        lines.append(
            "Figures: "
            + " | ".join(_figure_line(i, f) for i, f in enumerate(doc.figures, start=1))
        )

    strong = [r for r in doc.relationships if r.band in ("high", "medium")]
    if strong:
        lines.append("Key relationships:")
        lines += [f"- {_rel_phrase(r, regions)}" for r in strong[:10]]

    text_regions = [r for r in doc.regions if r.kind == "text" and r.text]
    if text_regions:
        flat = " / ".join((r.text or "").strip() for r in text_regions[:25])
        lines.append(f"Text: {flat}")

    if doc.uncertainties:
        lines.append(f"Uncertain: {doc.uncertainties[0].text}")
        if len(doc.uncertainties) > 1:
            lines.append(f"({len(doc.uncertainties) - 1} more uncertainty notes not shown)")

    if doc.user_question:
        lines.append(f"User's question: {doc.user_question.strip()}")

    lines += ["", PROMPT_WRAPPER]
    return "\n".join(lines).rstrip() + "\n"


def render_text_only(doc: Document) -> str:
    lines = ["# Extracted text", ""]
    prev_block = None
    for r in doc.regions:
        if r.kind != "text" or not (r.text or "").strip():
            continue
        block = r.attributes.get("block_id")
        if prev_block is not None and block != prev_block:
            lines.append("")
        lines.append((r.text or "").strip())
        prev_block = block
    return "\n".join(lines).rstrip() + "\n"


def render(doc: Document, mode: str = MODE_DETAILED, **kwargs) -> str:
    if mode == MODE_CONCISE:
        return render_concise(doc)
    if mode == MODE_TEXT:
        return render_text_only(doc)
    if mode == MODE_DETAILED:
        return render_detailed(doc, **kwargs)
    raise ValueError(f"unknown output mode '{mode}'; expected one of {', '.join(MODES)}")


def token_estimate(text: str) -> int:
    """Very rough: ~4 characters per token for English prose."""
    if not text.strip():
        return 0
    return max(1, len(text) // 4)


def render_all(doc: Document) -> dict[str, dict]:
    out = {}
    for mode in MODES:
        body = render(doc, mode)
        out[mode] = {"markdown": body, "tokens_estimate": token_estimate(body)}
    return out
