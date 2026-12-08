# Local Vision Bridge

Turn a screenshot, diagram, chart, worksheet or document into structured,
AI-ready Markdown — without uploading the image.

Local Vision Bridge is a macOS desktop utility. You give it an image; it gives
you text, tables, chart structure and labelled relationships as Markdown you
paste into any text-only AI chat. OCR, layout analysis and structure
reconstruction all run on your machine.

![The worksheet sample analysed locally](docs/assets/worksheet.png)

## Status

Working MVP, developed against the four bundled samples.

| Sample | Detected as | Structure recovered | Time (M5 Pro) |
| --- | --- | --- | --- |
| `diagram_plant_cell.png` | Diagram (85%) | 6 label→shape links (5 observed, 1 candidate), 1 containment | ~0.47 s |
| `chart_temperature.png` | Chart (100%) | line chart, axis labels and ticks, 2 named series | ~0.33 s |
| `worksheet_science.png` | Worksheet + Table (70%) | 5×3 table reconstructed exactly, 26 text lines in order | ~0.60 s |
| `screenshot_error.png` | Screenshot (73%) | terminal text, 14/14 lines exact | ~0.45 s |

A private screenshot of a rotation/reflection question is also pinned: five
star options, each with a circle and a cross located from the figure's own
centre. 76 automated tests pass, including a frozen summary of every sample and
that figure table. See [docs/evaluation.md](docs/evaluation.md) for the method
and [docs/product-spec.md](docs/product-spec.md) for scope.

## Requirements

- macOS (developed on macOS 27 / Apple M5 Pro; other platforms untested)
- Python 3.12–3.13
- Node 20+ and Rust 1.77+ (for the desktop shell)
- Optional: [cactus-compute](https://pypi.org/project/cactus-compute/) for the
  local Mirage model (scene description, figure naming)
- Recommended: [Ollama](https://ollama.com) with a vision model. The local page
  reader uses it to explain what the image *says*, which is most of the value.
  Without it the output is text and geometry only.
- Recommended once, if you use the reader: `ollama pull gemma4:e2b` (7.5 GB).
  Any vision model works; set `LVB_VLM_MODEL` to choose one.

## Quick start

The engine is usable on its own from the command line.

```bash
cd engine
python3.13 -m venv .venv          # or: uv venv --python 3.13 .venv
.venv/bin/pip install -e ".[dev]" # or: uv pip install -e ".[dev]"
.venv/bin/pip install -e ".[vision]"  # optional: Cactus Mirage (scene + figures)
.venv/bin/python -m lvb.cli doctor
```

Analyse an image:

```bash
.venv/bin/python -m lvb.cli process ../samples/input/diagram_plant_cell.png
.venv/bin/python -m lvb.cli process ../samples/input/worksheet_science.png --mode concise
.venv/bin/python -m lvb.cli process ../samples/input/chart_temperature.png --json out.json
```

Run the checks:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m lvb.cli bench ../samples/input
```

Start the desktop app:

```bash
cd ../apps/desktop
npm install
npm run app        # launches Tauri, which starts the Python engine itself
```

The shell finds `engine/.venv/bin/python` automatically. Override with
`LVB_ENGINE_PYTHON=/path/to/python`. Engine logs go to
`$TMPDIR/lvb-engine.log`.

### Using it

- Drop an image, paste with ⌘V, or pick one of the samples.
- Analysis starts immediately and shows the seven processing stages.
- Review the amber **Review before sharing** notes first.
- Switch between **Detailed**, **Concise** and **Text only**; edit the textarea
  freely — what is in the box is what gets copied.
- **Copy context**, **Export .md**, or **Clear** to delete the image and result.

## How it works

```
image → validate/normalise → preprocess → OCR + layout → classify
      → specialised extraction (table | chart | diagram)
      → Mirage scene/objects → drawn figures + markers
      → relationships → local page reader → validate IR → Markdown
```

Text is read by the best local reader present: Apple Vision on macOS, else the
tiled Mirage reader, else RapidOCR (`LVB_OCR_BACKEND` forces one). Mirage also
names the scene and describes objects, and names each drawn figure; marker
positions are measured geometrically because the model cannot place them
reliably.

Then, when a vision model is installed in Ollama, a second local model reads the
page and explains it: the question as printed, the formula in LaTeX and in words,
what the diagram contains, the answer options, and what is being asked. That
reading leads the Markdown; the OCR text and measured geometry stay underneath it
as the checkable evidence, and the reading is always labelled as interpretation.
It adds about 2–8 s, depending on the page. Without it, the output starts with a plain note that no
semantic reading was produced.

Three rules shape the output:

1. **Never invent a value.** Chart tick labels are read; plotted values are not
   estimated from pixels, and the output says so.
2. **Separate observation from interpretation.** Relationships carry a status
   (`observed` / `candidate` / `uncertain`) and an evidence basis (`arrow`,
   `geometry`, `alignment`, `vlm`, …). The page reader's output is stored as a
   separate `Reading` and labelled as interpretation.
3. **Prefer silence to a guess.** A label is only linked to a shape through a
   leader line or containment. Proximity alone produces an uncertainty note,
   never a relationship.

The full design is in [docs/architecture.md](docs/architecture.md).

## Privacy

- The HTTP API binds to `127.0.0.1` on a random port with a per-run token.
- Images live in a private temp directory and are deleted on **Clear**, on
  session end, or when the engine stops.
- Nothing is written to ordinary logs; the engine log records startup only.
- The default pipeline makes no network requests. Ollama is only contacted when
  the local page reader is on (the default when a model is installed), and only
  at `127.0.0.1:11434` unless you point `LVB_OLLAMA_URL` elsewhere.
- Copy and export are the only ways content leaves the app.

Details and the threat model: [docs/privacy.md](docs/privacy.md).

## Repository layout

```
engine/                 Python engine: pipeline, IR, exporter, HTTP service
  lvb/pipeline/         one module per stage, plus vision and VLM helpers
  lvb/service/api.py    loopback FastAPI service used by the desktop shell
  tests/                unit + API tests
apps/desktop/           Tauri v2 shell: Rust supervisor + TypeScript UI
samples/input/          four synthetic samples, no personal data
scripts/setup/          sample and icon generators
docs/                   spec, architecture, privacy, evaluation
models/                 notes on local models (no binaries committed)
```

## Known limitations

- One image per session; there is no library, history or batch mode.
- Diagram relationships cover leader lines and containment. Dashed/implied
  grouping and connector-less association are reported as uncertain.
- Charts yield type, title, axis labels, ticks, legend, series colours and a
  coarse trend direction — not the underlying data points.
- Borderless tables are handled conservatively; complex merged cells are not.
- Figure markers are validated on printed star options; hand-drawn or
  perspective-skewed figures are untested. Crosses are reported as less certain
  than circles because their outline merges into the figure.
- Mirage's text reader is Latin-only and weaker than Apple Vision on dense small
  print; it is a fallback where Apple Vision is unavailable.
- Rotate is supported; crop/region selection is not implemented yet.
- The packaged `.app` does not bundle the Python runtime automatically; `npm
  run app` is the supported path today.
- Redaction is done by editing the output text; there is no click-to-redact
  layer over the image yet.

## Roadmap

1. Bundle the engine for a double-clickable app, with a first-run model check.
2. Multi-image sessions and a small local library the user opts into.
3. Region-level redaction and per-field editing.
4. Layout and table models (`rapid-layout`, `rapid-table`) behind config flags.
