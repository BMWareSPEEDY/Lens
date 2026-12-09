"""The page reader: a local vision-language model that explains the image.

This stage exists because OCR alone cannot tell a text-only reader what a page
is *saying*. A maths question arrives as a handful of symbol fragments, a
worksheet arrives as loose lines, and a diagram arrives as coloured boxes; a
reader with none of the picture cannot reconstruct the task.

So one local model reads the page and answers the questions a person would:
what is this, what does it ask, what is the formula, what is in the figure,
what are the options. Everything it returns is interpretation and is labelled
as such in the Markdown; the OCR text and measured geometry stay underneath as
the verifiable evidence.

Rules this module enforces:
  * local only (Ollama on 127.0.0.1), off when the model is not installed
  * never the source of extracted text or coordinates
  * a missing or slow model degrades to a warning, not a failed job
"""

from __future__ import annotations

import base64
import io
import json
import re

import httpx
from PIL import Image

from lens.config import EngineConfig
from lens.ir import Reading, ReadingFormula

PROMPT = """You are the eyes for a text-only AI. It will receive only your answer,
never the image. Your answer must let it understand the page and answer the
user's question about it.

Read the page the way a careful person would, then report what is there.

Rules:
- Transcribe printed instructions, questions and answer options exactly. Do not
  paraphrase them, reorder them, or correct them.
- If there is a formula, give it in LaTeX, then give the same formula again in a
  plain linear form (for example "sum from k=1 to n of (2k - 1)"), because the
  reader may not be able to render LaTeX. Then say what each symbol means.
- Describe any figure or diagram concretely: what shapes, how many, their
  colours, how they are arranged, and any labels or counts printed beside them.
- Describe only what is on the page. Do not name a formula, theory or tool, and
  do not explain what it is used for, unless the page itself prints that.
  "This is the Riemann zeta function" is a guess; "zeta of s equals a sum" is
  what is visible.
- Use an empty string for a field that does not apply, and [] for a list that
  does not apply. Never invent content.
- If a character or word is unreadable, write [unclear] in its place instead of
  guessing.

Return JSON only, with exactly these keys:
{
  "summary": "2-4 sentences: what kind of page this is, what it shows, and what it asks",
  "page_kind": "short label, e.g. maths worksheet question, error dialog, line chart",
  "question_text": "the question, instructions or key printed text exactly as printed, with line breaks",
  "formula_latex": "LaTeX, or empty",
  "formula_plain": "the same formula written out in words or linear notation, or empty",
  "formula_parts": "what each symbol in the formula means, or empty",
  "figure": "concrete description of any diagram, chart or picture, or empty",
  "options": ["every printed answer option, in order, exactly as printed, e.g. \\"A 2n\\""],
  "asks": "one sentence: what the whole page asks the reader to do, not just one item",
  "unclear": ["anything that could not be read confidently"]
}
"""

# Long pages are downscaled for the model, but not so far that text dissolves.
MAX_SIDE = 1600


def _b64_png(img: Image.Image, max_side: int = MAX_SIDE) -> str:
    copy = img.copy()
    copy.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    copy.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# A small model asked for "empty" sometimes writes the word instead of the empty
# string. Treating those as content is how "Figure: empty" reached the output.
PLACEHOLDERS = {
    "",
    "-",
    "—",
    "n/a",
    "na",
    "nil",
    "none",
    "null",
    "empty",
    "no",
    "not applicable",
    "no options",
    "nothing",
    "not present",
    "not visible",
}

# The prompt's JSON example uses lettered entries; a model that copies the
# example instead of reading the page produces "A ..." and "B ...".
_EXAMPLE_OPTION = re.compile(r"^\(?[A-Da-d][).:\s]*\s*(\.{2,}|…)\s*$")


def _clean(value: object, limit: int = 4000) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.strip(".:*_ ").lower() in PLACEHOLDERS:
        return None
    return text[:limit]


def _usable_options(raw: object) -> list[str]:
    """Answer options, or nothing.

    Small models sometimes fill this field with legend names, "N/A", or the
    shape of the example from the prompt. A list is only kept when it looks
    like a real set of options: at least two entries and one of them lettered
    or numbered, which is how answer options are printed. Otherwise the section
    would invent a choice that is not on the page.
    """
    if not isinstance(raw, list):
        return []
    items: list[str] = []
    for entry in raw:
        if isinstance(entry, dict):
            entry = entry.get("text") or entry.get("label") or ""
        text = _clean(entry, 300)
        if text and not _EXAMPLE_OPTION.match(text):
            items.append(text)
    if len(items) < 2:
        return []
    lettered = re.compile(r"^(\(?[A-Da-d1-9][).:\s])")
    if not any(lettered.match(item) for item in items):
        return []
    return items[:12]



# Unicode maths a model writes into `formula_latex`. A text-only reader handles
# the characters, but LaTeX renderers and downstream tools prefer the commands,
# and the plain-language line is what a non-rendering reader uses anyway.
_LATEX_SYMBOLS = {
    "∑": r"\sum",
    "∏": r"\prod",
    "∫": r"\int",
    "∞": r"\infty",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\neq",
    "≈": r"\approx",
    "±": r"\pm",
    "→": r"\to",
    "×": r"\times",
    "·": r"\cdot",
    "−": "-",
    "∈": r"\in",
    "π": r"\pi",
    "θ": r"\theta",
    "α": r"\alpha",
    "β": r"\beta",
    "Δ": r"\Delta",
    "∂": r"\partial",
}


def _latex_fix(text: str) -> str:
    """Use LaTeX commands for symbols the model left as Unicode."""
    out: list[str] = []
    for index, ch in enumerate(text):
        command = _LATEX_SYMBOLS.get(ch)
        if command is None:
            out.append(ch)
            continue
        out.append(command)
        # "\sumn" would be read as an unknown command; separate a command from
        # a following letter, but never from `_`, `^`, `{` or `(`.
        following = text[index + 1] if index + 1 < len(text) else ""
        if command[-1].isalpha() and following.isalpha():
            out.append(" ")
    return "".join(out)


def _tidy_printed(text: str) -> str:
    """Remove a duplicated option label: "A A 2n" is "A 2n"."""
    lines = []
    for line in text.splitlines():
        lines.append(re.sub(r"^(\s*\(?[A-Da-d])\s+\1\b[).:\s]*", r"\1 ", line))
    return "\n".join(lines)


def parse_reading(body: str, model: str) -> Reading | None:
    """Turn a model answer into a `Reading`, or None if nothing usable came back."""
    data = _extract_json(body)
    if data is None:
        return None

    formula = None
    latex = _clean(data.get("formula_latex"), 1200)
    latex = _latex_fix(latex) if latex else None
    plain = _clean(data.get("formula_plain"), 1200)
    parts = _clean(data.get("formula_parts"), 1200)
    if latex or plain or parts:
        formula = ReadingFormula(latex=latex, plain=plain, parts=parts)

    raw_options = data.get("options") or []
    options = _usable_options(raw_options)

    raw_unclear = data.get("unclear") or []
    unclear: list[str] = []
    if isinstance(raw_unclear, list):
        for item in raw_unclear:
            text = _clean(item, 300)
            if text:
                unclear.append(text)

    printed = _clean(data.get("question_text"), 6000)
    reading = Reading(
        summary=_clean(data.get("summary"), 1600),
        page_kind=_clean(data.get("page_kind"), 120),
        question_text=_tidy_printed(printed) if printed else None,
        formula=formula,
        figure=_clean(data.get("figure"), 2000),
        options=options[:12],
        asks=_clean(data.get("asks"), 400),
        unclear=unclear[:8],
        model=model,
        # A model opinion, not a measurement. Enough to say "review this".
        confidence=0.6,
    )
    return None if reading.is_empty() else reading


class OllamaVlm:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg

    # -- availability ----------------------------------------------------
    def available(self) -> bool:
        try:
            r = httpx.get(
                f"{self.cfg.vlm_base_url}/api/tags", timeout=2.0, trust_env=False
            )
            if r.status_code != 200:
                return False
            names = [m.get("name", "") for m in r.json().get("models", [])]
            return any(
                n == self.cfg.vlm_model or n.startswith(self.cfg.vlm_model + ":")
                for n in names
            )
        except Exception:  # noqa: BLE001 - Ollama is optional; absence is not an error
            return False

    def model_present(self) -> bool:
        return self.available()

    # -- reading ---------------------------------------------------------
    def read_page(self, img: Image.Image) -> tuple[Reading | None, str | None]:
        """Read the page. Returns (reading, error); exactly one is meaningful."""
        payload = {
            "model": self.cfg.vlm_model,
            "prompt": PROMPT,
            "images": [_b64_png(img)],
            "stream": False,
            "format": "json",
            # Reasoning models spend the whole token budget thinking unless
            # asked not to. Ollama rejects the flag for models that do not
            # support it, which is handled below.
            "think": False,
            "options": {"temperature": 0.1, "num_predict": 900},
        }
        try:
            r = self._post(payload)
            if r.status_code == 400:
                # Older models reject `think`, and some reject `format`.
                payload.pop("think", None)
                r = self._post(payload)
            if r.status_code == 400:
                payload.pop("format", None)
                r = self._post(payload)
            r.raise_for_status()
            data = r.json()
            # If a model still reasons, the answer may land in `thinking`.
            body = data.get("response", "") or data.get("thinking", "")
        except Exception as exc:  # noqa: BLE001 - optional stage, never fatal
            return None, f"page reader call failed: {exc}"

        reading = parse_reading(body, self.cfg.vlm_model)
        if reading is None:
            return None, "page reader returned no usable reading; its output was discarded"
        return reading, None

    def _post(self, payload: dict) -> httpx.Response:
        return httpx.post(
            f"{self.cfg.vlm_base_url}/api/generate",
            json=payload,
            timeout=self.cfg.vlm_timeout_s,
        )


def _extract_json(raw: str) -> dict | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None
