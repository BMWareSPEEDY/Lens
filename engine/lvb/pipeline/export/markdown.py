"""Stage 8 - AI-ready Markdown generation.

Deterministic templates only. A language model is not needed to produce this,
and using one here would make unsupported claims easy, which is the opposite of
the product's promise.
"""

from __future__ import annotations

import re

from lvb.ir import ChartSeries, Document, FigureInfo, Region, Relationship

PROMPT_WRAPPER = (
    "You are receiving a text reconstruction of an image, not the original image. "
    "Treat the extracted information as a best-effort representation. Distinguish "
    "stated facts from uncertain interpretations. Do not invent missing visual "
    "details. If the user's question depends on an uncertain detail, ask for "
    "clarification."
)

# Characters that almost never appear in prose but are common in formulas.
MATH_GLYPHS = set("=+−-∑Σ∫√^_≤≥≠±πθΔ×÷→≈∞∂")


def _is_formula_fragment(text: str) -> bool:
    """A line the text reader almost certainly split out of a formula.

    A line with an equals sign is a formula unless it is obviously prose. A line
    with two or more symbol glyphs and no long words is a formula fragment even
    without one. Answer options like "B n^2" have one glyph and stay text.
    """
    body = (text or "").strip()
    if not body:
        return False
    words = re.findall(r"[A-Za-z]{4,}", body)
    if "=" in body:
        # "S(n) =" and "k=1" are formula pieces; "result = pipeline.run(path)"
        # is a line of code that happens to contain the same sign.
        return len(words) <= 1 and len(body) <= 60
    # An answer option such as "B n^2" carries math but is not a formula.
    if re.match(r"^[A-Da-d]\s*[.):]?\s", body) and len(body) <= 12:
        return False
    glyphs = sum(1 for ch in body if ch in MATH_GLYPHS)
    return glyphs >= 1 and not words and len(body) <= 20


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


def _squash(text: str) -> str:
    """Compare text the way a reader would: spacing, punctuation and LaTeX aside."""
    text = re.sub(r"\\[A-Za-z]+", "", text)
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _inline(text: str, joiner: str = " ") -> str:
    """One line, so a model's line breaks cannot break a Markdown list."""
    return joiner.join(line.strip() for line in text.splitlines() if line.strip())


def _bullets(text: str) -> str:
    """Several short definitions as one list item, without doubled punctuation."""
    parts = [line.strip().rstrip(".;: ") for line in text.splitlines() if line.strip()]
    return "; ".join(parts)


def _restates(short: str, long: str) -> bool:
    """Whether `short` only repeats `long`, in which case it is not a section."""
    a = set(re.findall(r"[a-z]{4,}", short.lower()))
    b = set(re.findall(r"[a-z]{4,}", (long or "").lower()))
    if not a or not b:
        return False
    return len(a & b) / len(a) >= 0.8


def _reading_sections(doc: Document) -> list[str]:
    """The part a reader sees first: what the page says.

    Ordered the way a person would retell it - what it is, the question, the
    formula, the figure, the options, the task - so a text-only reader gets the
    whole task before any raw extraction.
    """
    reading = doc.reading
    if reading is None:
        if not doc.full_text().strip():
            return []
        return [
            "## What this image shows",
            "",
            (
                "_No semantic reading was produced on this run, so this context is "
                "text and geometry only._"
            ),
            "",
        ]

    out = ["## What this image shows", ""]
    kind = f" Page kind: “{reading.page_kind}”." if reading.page_kind else ""
    out.append(
        f"_Read by the local vision model `{reading.model or 'vision model'}`.{kind} "
        "This is an interpretation, not extracted text; the evidence below is what "
        "to check it against._"
    )
    out.append("")
    if reading.summary:
        out += [_inline(reading.summary), ""]

    formula = reading.formula
    has_formula = bool(formula and (formula.latex or formula.plain or formula.parts))

    # A formula-only page arrives as the formula itself. Printing it twice adds
    # nothing, so the verbatim section is dropped when it says the same thing.
    printed = reading.question_text
    if printed and not (
        formula and formula.latex and _squash(printed) == _squash(formula.latex)
    ):
        out += ["### Printed text", ""]
        out += [line for line in printed.splitlines() if line.strip()]
        out.append("")

    if has_formula:
        out += ["### Formula", ""]
        if formula.latex:
            out.append(f"- LaTeX: `{formula.latex}`")
        if formula.plain:
            out.append(f"- In words: {formula.plain}")
        if formula.parts:
            out.append(f"- Symbols: {_bullets(formula.parts)}")
        out.append("")

    if reading.figure:
        out += ["### Figure", "", reading.figure, ""]

    if reading.options:
        out += ["### Answer options", ""]
        out += [f"- {option}" for option in reading.options]
        out.append("")

    if reading.asks and not _restates(reading.asks, reading.summary):
        out += ["### What is being asked", "", _inline(reading.asks), ""]

    return out


def _formula_fragment_section(doc: Document, text_regions: list[Region]) -> list[str]:
    """Show the text reader's formula pieces when they are the only formula."""
    fragments = [r for r in text_regions if _is_formula_fragment(r.text or "")]
    if not fragments:
        return []
    reading = doc.reading
    if reading and reading.formula and (reading.formula.latex or reading.formula.plain):
        return []
    out = [
        "## Formula (fragments)",
        "",
        (
            "_The text reader cannot follow subscripts, superscripts or large "
            "symbols, so the formula arrived in pieces. Their order and operators "
            "may be wrong; read them as hints, not as the formula._"
        ),
        "",
    ]
    out += [f"- {r.text.strip()}" for r in fragments]
    out.append("")
    return out



def _resolved_by_reading(doc: Document, text: str) -> bool:
    """A low-confidence note about a formula piece, once the reader has it.

    The text reader shatters a formula into ``S(n) =``, ``k=1``, ``n``. Those
    notes are true and useful when nothing else read the page; once a vision
    model has produced the whole formula, keeping them only suggests the output
    is unsure about something it is not unsure about. A note is dropped only if
    its quoted fragment appears in what the model read.
    """
    reading = doc.reading
    if not reading or not reading.formula:
        return False
    formula = reading.formula
    if not (formula.latex or formula.plain):
        return False
    quoted = re.search(r"“(.+?)”", text)
    if not quoted:
        return False
    fragment = quoted.group(1).strip()
    if len(fragment) > 20:
        return False
    if _is_formula_fragment(fragment):
        return True
    # Bare symbols such as "1" or "ns" from inside the formula.
    haystack = _squash(" ".join(filter(None, [formula.latex, formula.plain])))
    needle = _squash(fragment)
    return bool(needle) and len(needle) <= 6 and needle in haystack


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
        # Reading order, not size order: a reader scanning the list expects it
        # to follow the page.
        ordered = sorted(objects, key=lambda r: (round(r.bbox.y0, 2), r.bbox.x0))
        for obj in ordered[:20]:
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

    # The reading leads: a text-only reader should understand the page before
    # it sees classification, OCR or coordinates. Image type and the evidence
    # below remain the checkable part.
    reading = _reading_sections(doc)
    if reading:
        lines += reading

    lines += ["## Image type", _type_line(doc), ""]

    text_regions = [r for r in doc.regions if r.kind == "text" and (r.text or "").strip()]

    fragments = _formula_fragment_section(doc, text_regions)
    if fragments:
        lines += fragments

    if doc.scene and (doc.scene.objects or doc.scene.relations):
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

    if text_regions:
        lines.append("## Extracted text")
        lines.append("")
        if any(_is_formula_fragment(r.text or "") for r in text_regions):
            formula = doc.reading.formula if doc.reading else None
            target = (
                "the formula above"
                if formula and (formula.latex or formula.plain)
                else "**Formula (fragments)** above"
            )
            lines.append(
                "_Formula lines here are the text reader's raw pieces; see "
                f"{target} for the intended reading._"
            )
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
        remaining = [u for u in doc.uncertainties if not _resolved_by_reading(doc, u.text)]
        if remaining:
            lines.append("## Uncertainties")
            for u in remaining:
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

    reading = doc.reading
    if reading:
        if reading.summary:
            lines.append(f"Summary: {reading.summary}")
        if reading.question_text:
            flat = " ".join(line.strip() for line in reading.question_text.splitlines() if line.strip())
            lines.append(f"Question: {flat}")
        formula = reading.formula
        if formula and (formula.latex or formula.plain):
            parts = []
            if formula.latex:
                parts.append(formula.latex)
            if formula.plain:
                parts.append(formula.plain)
            lines.append("Formula: " + " — ".join(parts))
        if reading.figure:
            lines.append(f"Figure: {reading.figure}")
        if reading.options:
            lines.append("Options: " + " | ".join(reading.options))
        if reading.asks:
            lines.append(f"Asks: {reading.asks}")
    else:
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
