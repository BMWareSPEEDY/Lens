"""Stage 4 - image type classification.

Deterministic, explainable heuristics over cheap image statistics, OCR output,
and the evidence produced by the real table and chart detectors. Each category
gets a 0..1 score plus the reasons behind it, so the UI can say *why* it thinks
the image is a chart.

The ordering matters more than the exact weights: a reconstructed table or a
genuine axis pair outranks every "page looks white" signal. A classification is
never allowed to promise a structure the extractor cannot actually build, and a
VLM is never consulted here - a confident wrong answer sends the image down the
wrong path, which is worse than "unknown".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from PIL import Image

from lvb.ir import Region
from lvb.pipeline import vision
from lvb.pipeline.charts.chart_extractor import chart_evidence
from lvb.pipeline.ocr.base import OcrLine
from lvb.pipeline.preprocessing import basic as pre
from lvb.pipeline.relationships.relations import looks_like_label
from lvb.pipeline.tables.table_extractor import extract_ruled_table

CATEGORIES = (
    "screenshot",
    "document",
    "worksheet",
    "diagram",
    "chart",
    "table",
    "photograph",
)

NUMBERED = re.compile(r"^\s*(\d{1,2}[.)]|[a-d][.)]|\(?[ivx]+\.)\s+\S", re.IGNORECASE)
BLANK_RULE = re.compile(r"_{3,}|\.{4,}")
QUESTION = re.compile(r"[?]\s*$")
UI_WORDS = re.compile(
    r"\b(ok|cancel|save|dismiss|copy|error|warning|traceback|exception|click|"
    r"settings|menu|file|edit|view|help|log|button|retry|close|submit)\b",
    re.IGNORECASE,
)
CODE_LINE = re.compile(
    r"(^\s*[$>] |^\s*(def|class|import|from|return|print)\b|Traceback|^\s*File \"|"
    r"\b\d{3}\b.*\b(error|failed)\b|error details|stack trace)",
    re.IGNORECASE,
)


@dataclass
class Classification:
    image_types: list[str]
    scores: dict[str, float]
    confidence: float
    reasons: dict[str, list[str]] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def _text_regions(lines: list[OcrLine], regions: list[Region] | None) -> list[Region]:
    if regions:
        return [r for r in regions if r.kind == "text" and r.text]
    return [
        Region(
            id=f"ln_{i + 1}", kind="text",
            bbox=line.bbox, text=line.text, confidence=line.score,
        )
        for i, line in enumerate(lines)
    ]


def classify(
    img: Image.Image,
    lines: list[OcrLine],
    regions: list[Region] | None = None,
) -> Classification:
    w, h = img.size
    bg_uniformity = pre.background_uniformity(img)
    colourfulness = pre.colourfulness(img)
    edge_density = pre.edge_density(img)

    segs = vision.merge_lines(vision.long_segments(img, min_len_frac=0.18), gap_tol=8.0)
    h_lines = [s for s in segs if s.is_horizontal]
    v_lines = [s for s in segs if s.is_vertical]

    text_area = sum(l.bbox.area for l in lines)
    text_cover = _clamp(text_area * 1.15)
    n_lines = len(lines)
    heights = sorted(l.height_px for l in lines) or [1.0]
    median_h = heights[len(heights) // 2]
    rel_text_h = median_h / h

    text_lengths = [len(l.text) for l in lines] or [0]
    mean_chars = sum(text_lengths) / len(text_lengths)
    numbered = sum(1 for l in lines if NUMBERED.match(l.text))
    blanks = sum(1 for l in lines if BLANK_RULE.search(l.text))
    questions = sum(1 for l in lines if QUESTION.search(l.text))
    ui_hits = sum(1 for l in lines if UI_WORDS.search(l.text))
    wordy_labels = sum(1 for l in lines if looks_like_label(l.text))

    shapes = vision.filled_shapes(img)
    big_shapes = [s for s in shapes if s["area_frac"] > 0.004]

    bg_rgb = vision.background_colour(img)
    bg_luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    code_hits = sum(1 for l in lines if CODE_LINE.search(l.text))

    # --- evidence from the stages that actually build structure -----------
    probe = _text_regions(lines, regions)
    table_found = extract_ruled_table(img, probe) if probe else None
    chart_ev = chart_evidence(img, probe) if probe else {"axes_found": False}

    reasons: dict[str, list[str]] = {c: [] for c in CATEGORIES}
    scores: dict[str, float] = {c: 0.0 for c in CATEGORIES}

    def add(cat: str, value: float, why: str) -> None:
        scores[cat] += value
        reasons[cat].append(why)

    # --- chart -----------------------------------------------------------
    if chart_ev.get("axes_found"):
        n_x = len(chart_ev["x_ticks"])
        n_y = len(chart_ev["y_ticks"])
        add("chart", 0.78, f"axis pair with {n_x} numeric x labels and {n_y} numeric y labels")
        add("chart", min(0.15, 0.03 * (n_x + n_y)), "labels sit along both axes")
        if bg_uniformity > 0.8:
            add("chart", 0.05, "flat plot background")
    else:
        add("chart", _clamp((colourfulness - 0.12) * 1.2), "large coloured areas")

    # --- table -----------------------------------------------------------
    if table_found is not None:
        add(
            "table",
            0.55 + 0.4 * (table_found.confidence or 0.5),
            f"a {table_found.n_rows}x{table_found.n_cols} grid was reconstructed "
            f"from the detected rules",
        )

    # --- screenshot ------------------------------------------------------
    add("screenshot", _clamp((bg_uniformity - 0.75) * 1.2),
        f"flat interface background ({bg_uniformity:.2f})")
    # A page is light. A dark, uniform field is a terminal or an app window.
    if bg_luma < 90:
        add("screenshot", 0.35, f"dark background (luma {bg_luma:.0f})")
    add("screenshot", min(0.35, ui_hits * 0.07), f"{ui_hits} interface words")
    if code_hits:
        add("screenshot", min(0.3, 0.1 * code_hits), f"{code_hits} code or log lines")
    bar = next(
        (s for s in h_lines if s.y0 < 0.08 * h and abs(s.x1 - s.x0) > 0.7 * w),
        None,
    )
    if bar is not None:
        add("screenshot", 0.28, "full-width bar at the very top (title bar)")
    if (
        n_lines >= 3
        and rel_text_h < 0.05
        and mean_chars < 40
        and wordy_labels >= 2
    ):
        add("screenshot", 0.12, "short, crisp label-like lines")
    if chart_ev.get("axes_found") or table_found is not None:
        add("screenshot", -0.45, "structured content, not a plain interface")

    # --- worksheet -------------------------------------------------------
    add("worksheet", min(0.5, numbered * 0.13), f"{numbered} numbered items")
    add("worksheet", min(0.2, blanks * 0.12), f"{blanks} fill-in blanks")
    add("worksheet", min(0.15, questions * 0.08), f"{questions} questions")
    if numbered == 0 and (chart_ev.get("axes_found") or table_found is not None):
        add("worksheet", -0.45, "no numbered items, so not a worksheet")

    # --- diagram ---------------------------------------------------------
    if big_shapes:
        add("diagram", min(0.55, 0.28 + 0.07 * len(big_shapes)),
            f"{len(big_shapes)} distinct non-text shapes")
        if any(s.get("outline") for s in big_shapes):
            add("diagram", 0.12, "enclosing outlined region")
        if wordy_labels < 2:
            add(
                "diagram",
                -0.45,
                "shapes but almost no word-like text, so this is a formula or "
                "graphic rather than a labelled diagram",
            )
    if n_lines and mean_chars < 26 and n_lines <= 40 and wordy_labels >= 2:
        add("diagram", 0.18, "short caption-like text")
    if chart_ev.get("axes_found"):
        add("diagram", -0.55, "axis pair present, so this is a chart")
    if table_found is not None:
        add("diagram", -0.40, "a grid was reconstructed, so this is a table")

    # --- document --------------------------------------------------------
    add("document", _clamp((mean_chars - 18) * 0.05),
        f"prose-length lines (mean {mean_chars:.0f} characters)")
    if n_lines >= 8:
        add("document", 0.25, f"{n_lines} text lines")
    if text_cover >= 0.05:
        add("document", _clamp((text_cover - 0.05) * 2.0),
            f"text covers {text_cover * 100:.0f}% of the frame")
    if len(big_shapes) >= 2:
        add("document", -0.25, "several distinct graphics compete with the text")
    if text_cover < 0.03:
        add("document", -0.35, "almost no body text")
    if chart_ev.get("axes_found"):
        add("document", -0.30, "axis pair present")
    if bg_luma < 90:
        add("document", -0.55, "dark background, so not a printed page")
    if code_hits >= 2:
        add("document", -0.30, "log or code lines rather than prose")

    # --- photograph ------------------------------------------------------
    add("photograph", _clamp((colourfulness - 0.18) * 2.2),
        f"high colour saturation ({colourfulness:.2f})")
    add("photograph", _clamp((0.55 - bg_uniformity) * 1.6),
        f"no uniform background ({bg_uniformity:.2f})")
    if text_cover > 0.06:
        add("photograph", -0.35, "substantial text present")

    clamped = {c: _clamp(v) for c, v in scores.items()}
    ranked = sorted(clamped.items(), key=lambda kv: -kv[1])
    primary, top_score = ranked[0]

    # A page of numbered questions that happens to contain a table is a
    # worksheet, not "a table" - the table is one element of it.
    if (
        table_found is not None
        and numbered >= 3
        and top_score >= 0.5
        and clamped["worksheet"] >= 0.4
    ):
        primary = "worksheet"

    # Only co-report a table when the table itself was built, and never next to
    # a chart: a plot's gridlines are not a table.
    selected = [primary]
    if primary == "unknown":
        selected = []
    if (
        table_found is not None
        and primary in {"document", "worksheet", "screenshot"}
        and (table_found.confidence or 0) >= 0.5
    ):
        selected.append("table")

    if not selected:
        selected = ["document"] if n_lines >= 3 else ["unknown"]

    second = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = _clamp(0.4 + 0.7 * (top_score - second) + 0.1 * top_score)

    return Classification(
        image_types=selected,
        scores=clamped,
        confidence=confidence,
        reasons={c: reasons[c] for c in selected},
        features={
            "bg_uniformity": round(bg_uniformity, 3),
            "colourfulness": round(colourfulness, 3),
            "edge_density": round(edge_density, 3),
            "text_cover": round(text_cover, 3),
            "text_lines": float(n_lines),
            "median_text_h_px": round(median_h, 1),
            "rel_text_h": round(rel_text_h, 4),
            "mean_chars": round(mean_chars, 1),
            "wordy_labels": float(wordy_labels),
            "h_rules": float(len(h_lines)),
            "v_rules": float(len(v_lines)),
            "shapes": float(len(big_shapes)),
            "axes_found": 1.0 if chart_ev.get("axes_found") else 0.0,
            "table_found": 1.0 if table_found is not None else 0.0,
        },
    )
