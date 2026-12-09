"""The page reader and the sections it feeds.

These pin the two things that make the output usable for a text-only reader:
the reader's answer is parsed into a `Reading`, and the Markdown leads with it
instead of with OCR fragments.
"""

from __future__ import annotations

import json

from lens.ir import (
    BBox,
    Document,
    EngineInfo,
    ImageMeta,
    Reading,
    ReadingFormula,
    Region,
    SceneInfo,
)
from lens.pipeline.export import markdown as exporter
from lens.pipeline.vlm.ollama import parse_reading

READER_ANSWER = json.dumps(
    {
        "summary": (
            "A maths question about the number of tiles in the first n rows of a "
            "pattern, asking which expression gives S(n)."
        ),
        "page_kind": "maths worksheet question",
        "question_text": (
            "12. A pattern is built from square tiles.\n"
            "The total number of tiles in the first n rows is\n"
            "S(n) = sum from k=1 to n of (2k - 1)\n"
            "Which expression gives S(n)?\n"
            "A 2n\nB n^2\nC n(n+1)\nD 2n^2"
        ),
        "formula_latex": r"S(n) = \sum_{k=1}^{n}(2k-1)",
        "formula_plain": "sum from k=1 to n of (2k - 1)",
        "formula_parts": "k is the row index; n is the number of rows.",
        "figure": "Four rows of coloured squares: 1, 3, 5 and 7 of them.",
        "options": ["A 2n", "B n^2", "C n(n+1)", "D 2n^2"],
        "asks": "Choose the expression that gives S(n).",
        "unclear": [],
    }
)


def _doc(**kwargs) -> Document:
    return Document(
        session_id="s",
        image=ImageMeta(width=1400, height=1100, filename="q.png", format="png"),
        engine=EngineInfo(version="0.0.0", ocr_backend="apple_vision"),
        image_types=["document"],
        regions=[
            Region(
                id="ln_1",
                kind="text",
                bbox=BBox(x0=0.05, y0=0.05, x1=0.6, y1=0.08),
                text="Which expression gives S(n)?",
                confidence=0.94,
            ),
            Region(
                id="ln_2",
                kind="text",
                bbox=BBox(x0=0.05, y0=0.10, x1=0.3, y1=0.13),
                text="S(n) =",
                confidence=0.40,
            ),
            Region(
                id="ln_3",
                kind="text",
                bbox=BBox(x0=0.05, y0=0.14, x1=0.2, y1=0.17),
                text="k=1",
                confidence=0.40,
            ),
        ],
        **kwargs,
    )


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------


def test_reading_is_parsed_from_a_model_answer():
    reading = parse_reading(READER_ANSWER, "gemma4:e2b")
    assert reading is not None
    assert reading.formula is not None
    assert reading.formula.plain.startswith("sum from k=1")
    assert reading.options == ["A 2n", "B n^2", "C n(n+1)", "D 2n^2"]
    assert reading.model == "gemma4:e2b"
    assert reading.is_empty() is False


def test_reading_accepts_fenced_json():
    body = "```json\n" + READER_ANSWER + "\n```"
    assert parse_reading(body, "m") is not None


def test_reading_rejects_malformed_or_empty_answers():
    assert parse_reading("not json at all", "m") is None
    assert parse_reading(json.dumps({"summary": "", "options": []}), "m") is None


def test_reading_clips_and_ignores_unexpected_option_shapes():
    body = json.dumps(
        {
            "summary": "A page.",
            "options": [{"label": "A one"}, {"nope": True}, "B two", 7],
        }
    )
    reading = parse_reading(body, "m")
    assert reading is not None
    assert reading.options == ["A one", "B two", "7"]


def test_placeholders_are_not_content():
    body = json.dumps(
        {
            "summary": "A formula.",
            "question_text": "None",
            "figure": "empty",
            "asks": "—",
            "formula_latex": r"\zeta(s)=\sum_{n=1}^{\infty}\frac{1}{n^s}",
            "options": ["N/A", "none"],
            "unclear": ["null"],
        }
    )
    reading = parse_reading(body, "m")
    assert reading is not None
    assert reading.figure is None
    assert reading.asks is None
    assert reading.options == []
    assert reading.unclear == []


def test_options_copied_from_the_prompt_example_are_rejected():
    """A model that echoes ``["A ...", "B ..."]`` has not read the page."""
    body = json.dumps({"summary": "A page.", "options": ["A ...", "B ..."]})
    reading = parse_reading(body, "m")
    assert reading is not None
    assert reading.options == []


def test_unicode_maths_becomes_latex():
    body = json.dumps(
        {
            "summary": "A sum.",
            "formula_latex": "S(n) = ∑_{k=1}^n (2k − 1)",
        }
    )
    reading = parse_reading(body, "m")
    assert reading is not None
    assert reading.formula.latex == r"S(n) = \sum_{k=1}^n (2k - 1)"


def test_a_repeated_option_label_is_collapsed():
    body = json.dumps(
        {
            "summary": "A question.",
            "question_text": "Which expression gives S(n)?\nA A 2n\nB n^2",
        }
    )
    reading = parse_reading(body, "m")
    assert reading is not None
    assert "A A 2n" not in reading.question_text
    assert "A 2n" in reading.question_text


def test_legend_names_are_not_answer_options():
    body = json.dumps({"summary": "A chart.", "options": ["Series A", "Series B"]})
    reading = parse_reading(body, "m")
    assert reading is not None
    assert reading.options == []


def test_formula_only_page_is_not_printed_twice():
    latex = r"\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s}"
    doc = _doc(
        reading=Reading(
            summary="A definition of the Riemann zeta function.",
            question_text=latex,
            formula=ReadingFormula(
                latex=latex,
                plain="zeta of s equals the sum from n=1 to infinity of 1 over n^s",
            ),
            model="gemma4:e2b",
        )
    )
    body = exporter.render(doc, exporter.MODE_DETAILED)
    assert body.count(latex) == 1
    assert "### Printed text" not in body
    assert "### Formula" in body


def test_a_bare_symbol_note_is_resolved_by_the_reading():
    """OCR notes that its fragment "ns" was unclear; the formula settles it."""
    doc = _doc(
        reading=Reading(
            summary="A formula.",
            formula=ReadingFormula(latex=r"\zeta(s)=\sum_{n=1}^{\infty}\frac{1}{n^s}"),
            model="gemma4:e2b",
        )
    )
    doc.add_uncertainty("The text “ns” was read with low confidence (0.50); verify the characters.")
    doc.add_uncertainty("The heading was cropped at the top edge.")
    body = exporter.render(doc, exporter.MODE_DETAILED)
    assert "“ns”" not in body
    assert "cropped at the top edge" in body


# --------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------


def test_formula_fragment_detection():
    assert exporter._is_formula_fragment("S(n) =")
    assert exporter._is_formula_fragment("k=1")
    assert exporter._is_formula_fragment("∑ n")
    assert not exporter._is_formula_fragment("Which expression gives S(n)?")
    assert not exporter._is_formula_fragment("B n^2")
    assert not exporter._is_formula_fragment("Row 3: 5 tiles")


def test_reading_leads_the_detailed_output():
    doc = _doc(
        reading=Reading(
            summary="A maths question about a tile pattern.",
            question_text="Which expression gives S(n)?",
            formula=ReadingFormula(
                latex=r"S(n)=\sum_{k=1}^{n}(2k-1)",
                plain="sum from k=1 to n of (2k - 1)",
            ),
            options=["A 2n", "B n^2"],
            asks="Choose the expression that gives S(n).",
            model="gemma4:e2b",
        )
    )
    body = exporter.render(doc, exporter.MODE_DETAILED)

    assert body.index("## What this image shows") < body.index("## Extracted text")
    assert "A maths question about a tile pattern." in body
    assert "### Formula" in body
    assert "sum from k=1 to n of (2k - 1)" in body
    assert "### Answer options" in body
    assert "### What is being asked" in body
    # The reader resolved the formula, so loose OCR pieces are not offered as
    # a second, competing formula.
    assert "## Formula (fragments)" not in body


def test_without_a_reading_the_output_says_so_and_shows_fragments():
    body = exporter.render(_doc(), exporter.MODE_DETAILED)
    assert "No semantic reading was produced" in body
    assert "## Formula (fragments)" in body
    assert "- S(n) =" in body
    assert "- k=1" in body


def test_an_asks_line_that_only_repeats_the_summary_is_dropped():
    doc = _doc(
        reading=Reading(
            summary="A terminal shows an error message about an unsupported image mode.",
            asks="The page shows an error message about an unsupported image mode.",
            model="gemma4:e2b",
        )
    )
    body = exporter.render(doc, exporter.MODE_DETAILED)
    assert "### What is being asked" not in body


def test_scene_with_only_text_blocks_gets_no_visual_description():
    doc = _doc(
        scene=SceneInfo(summary="background: white · style: document", model="mirage")
    )
    body = exporter.render(doc, exporter.MODE_DETAILED)
    assert "## Visual description" not in body


def test_reader_uncertainty_about_a_formula_replaces_the_ocr_note():
    doc = _doc(
        reading=Reading(
            summary="A maths question.",
            formula=ReadingFormula(latex=r"S(n)=n^2"),
            model="gemma4:e2b",
        )
    )
    doc.add_uncertainty("The text “S(n) =” was read with low confidence (0.5).")
    body = exporter.render(doc, exporter.MODE_DETAILED)
    assert "“S(n) =”" not in body
