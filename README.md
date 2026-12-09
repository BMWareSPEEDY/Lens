# Lens

One image in, Markdown out, on your Mac. Lens reads a screenshot, diagram,
chart, worksheet or scan and rebuilds its text, tables, chart axes and labelled
structure as Markdown you can paste into any chat.

I built it for the case where a chat model cannot take an image. OCR alone gives
you a wall of words; the useful part is the structure around them: which numbers
form a row, which label points at which shape, and what the software is not sure
about.

## What it does

- Text in reading order, with low-confidence lines marked.
- Ruled tables rebuilt cell by cell. Borderless ones are inferred when at least
  three rows of three columns line up.
- Charts: type, title, axis labels, ticks, legend and series colours. Values are
  never guessed from pixels.
- Diagrams: a label is linked to a shape only with a leader line or containment.
  Proximity alone produces a note, not a relationship.
- Worksheet figures: circle and cross markers are measured from the figure's
  own centre.
- Optional local page reader (an Ollama vision model) explains what the page
  says. It sits in its own section, separate from extracted text.
- Three outputs: Detailed, Concise, Text only. The textarea is the edit surface
  and what is in it is what gets copied.

OCR, layout, structure and validation all run locally. The only network call is
to the Ollama URL you configure, and only when the page reader is on.

## Status

Working MVP, built against four synthetic samples plus one private maths
screenshot. 80 engine tests pass.

| Sample | Detected as | Recovered | Time (M5 Pro) |
| --- | --- | --- | --- |
| `diagram_plant_cell.png` | Diagram (85%) | 6 label→shape links (5 observed, 1 candidate), 1 containment | ~0.47 s |
| `chart_temperature.png` | Chart (100%) | line chart, axis labels and ticks, 2 named series | ~0.33 s |
| `worksheet_science.png` | Worksheet + Table (70%) | 5×3 table, 26 text lines in order | ~0.60 s |
| `screenshot_error.png` | Screenshot (73%) | terminal text, 14/14 lines exact | ~0.45 s |

The private screenshot pins figure and marker detection: five star options, each
with a circle and a cross located from the figure itself.

## Requirements

- macOS (developed on macOS 27, Apple M5 Pro; other platforms untested)
- Python 3.12–3.13
- Node 20+ and Rust 1.77+ for the desktop shell
- Optional: [cactus-compute](https://pypi.org/project/cactus-compute/) for the
  Mirage model (scene summary, figure naming)
- Recommended: [Ollama](https://ollama.com) with a vision model for the page
  reader. Without it the output is text and geometry only.

## Quick start

```bash
cd engine
python3.13 -m venv .venv          # or: uv venv --python 3.13 .venv
.venv/bin/pip install -e ".[dev]" # or: uv pip install -e ".[dev]"
.venv/bin/pip install -e ".[vision]"  # optional: Cactus Mirage
.venv/bin/python -m lens.cli doctor
```

Analyse an image:

```bash
.venv/bin/python -m lens.cli process ../samples/input/diagram_plant_cell.png
.venv/bin/python -m lens.cli process ../samples/input/worksheet_science.png --mode concise
.venv/bin/python -m lens.cli process ../samples/input/chart_temperature.png --json out.json
```

Desktop app:

```bash
cd ../apps/desktop
npm install
npm run app        # Tauri starts the Python engine itself
```

The shell finds `engine/.venv/bin/python` on its own. Override it with
`LENS_ENGINE_PYTHON=/path/to/python`. Engine log: `$TMPDIR/lens-engine.log`.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `LENS_ENGINE_PYTHON` | `engine/.venv/bin/python` | Interpreter the desktop shell starts |
| `LENS_OCR_BACKEND` | `auto` | `apple_vision`, `mirage`, `rapidocr` or `tesseract` |
| `LENS_ENABLE_VLM` | `1` | Local page reader on or off |
| `LENS_VLM_MODEL` | `gemma4:e2b` | Ollama model used for the reading |
| `LENS_OLLAMA_URL` | `http://127.0.0.1:11434` | Page reader endpoint |
| `LENS_MIRAGE_VISION` | `1` | Mirage scene and object stage |
| `LENS_MIRAGE_TILE_PX` | `512` | Tile width for wide pages |
| `LENS_MIRAGE_LANGUAGE` | unset | Language hint for Mirage text |
| `LENS_API_TOKEN` | unset | Token the shell sets for the HTTP API |
| `LENS_UPDATE_EXPECTED` | unset | Rewrite the sample snapshots |

CLI flags: `--no-vlm`, `--vlm`, `--mode`, `--type`, `--question`, `--json`,
`--timings`. The API takes `use_vlm: false` per job.

## Tests

```bash
cd engine
.venv/bin/python -m pytest
.venv/bin/python -m lens.cli bench ../samples/input
```

The desktop UI check drives the built frontend in Chrome:

```bash
cd apps/desktop
npm run dev &
node scripts/ui-check.mjs
```

## Limitations

- One image per session. No library, history or batch mode.
- Synthetic samples only. Photos of paper, handwriting and scans are untested.
- Charts give axes, ticks and series colours, not plotted values.
- Borderless tables stop at aligned columns; merged cells are not handled.
- Figure markers are validated on printed star options. Crosses are reported as
  less certain than circles.
- Mirage's text reader is Latin-only and weaker than Apple Vision on small print.
- Rotate works; crop and region selection do not exist yet.
- The packaged `.app` does not bundle Python. `npm run app` is the supported
  path for now.
- Redaction means editing the output text, not drawing over the image.

## Layout

```
engine/                 Python engine: pipeline, IR, exporter, HTTP service
  lens/pipeline/        one module per stage, plus vision and VLM helpers
  lens/service/api.py   loopback FastAPI service used by the desktop shell
  tests/                unit and API tests
apps/desktop/           Tauri v2 shell: Rust supervisor + TypeScript UI
samples/input/          four synthetic samples, no personal data
scripts/setup/          sample and icon generators
models/                 local model notes (no binaries committed)
```

## Roadmap

1. Bundle the engine so the app runs from a double click.
2. Multi-image sessions and a small opt-in local library.
3. Region redaction and per-field editing.
4. Try `rapid-layout` and `rapid-table` behind config flags.
