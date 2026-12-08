# Architecture

Two processes, one boundary.

```
┌──────────────────────────────┐        ┌──────────────────────────────┐
│ Tauri shell (Rust + webview) │        │ Python engine                │
│                              │  HTTP  │                              │
│  Rust: spawn/stop engine,    │ ─────▶ │  FastAPI on 127.0.0.1:<rand> │
│  mint token, own the window  │        │  → pipeline → IR → Markdown   │
│  TS: UI, paste, preview,     │ ◀───── │  images in a temp session    │
│  edit, copy, export          │        │  deleted on clear/exit       │
└──────────────────────────────┘        └──────────────────────────────┘
```

The engine is fully usable without the shell (`lvb process file.png`). The
shell never parses images itself and the webview never gets filesystem or
shell permissions.

## Pipeline stages

Stage ids are also the progress labels shown in the UI, in this order:

| Stage | Module | What it does |
| --- | --- | --- |
| `loading` | `pipeline/image_io/loader.py` | Validate extension, decode, reject corrupt/tiny/huge, correct EXIF orientation, flatten alpha onto white, build a bounded working copy. |
| `preprocessing` | `pipeline/preprocessing/basic.py` | Contrast/scale preparation; measurements that later stages reuse. |
| `extracting_text` | `pipeline/ocr/`, `ocr/layout.py` | Read text with the best local reader (`apple_vision` on macOS, `mirage`, `rapidocr` or `tesseract`); polygons → boxes; group words into lines and blocks with reading order. |
| `analysing_layout` | `pipeline/classification/classifier.py` | Evidence-gated image type scoring. |
| `reconstructing` | `tables/`, `charts/`, `diagrams/`, `figures`, `mirage/`, `relationships/` | Type-specific structure, then Mirage scene/object description, drawn figures with markers, then relationships. |
| `reading` | `pipeline/vlm/` | The local page reader: one vision model explains what the page says. Skipped with a warning when no model is installed. |
| `generating` | `validation/validator.py`, `export/markdown.py` | Repair the IR, drop unsupportable claims, render three Markdown modes. |
| `ready` | `pipeline/runner.py` | Result handed to the caller. |

`Pipeline.analyze()` accepts `progress` and `should_cancel` callbacks, so a
cancelled job stops between stages. A single `Document` is built as the pipeline
runs; nothing is re-derived at export time.

## The IR (`engine/lvb/ir.py`, version `1.2`)

The contract between stages, the API and the UI.

- **`BBox`** — normalised 0..1, ordered, clamped. An inverted box raises instead
  of silently disappearing.
- **`Region`** — `text`, `shape`, `object`, `image`; optional text/confidence;
  free-form `attributes` (e.g. arrow endpoints `p0`/`p1`, `area_frac`).
- **`Table` / `TableCell`** — row/column indices, header flag, confidence.
- **`ChartInfo` / `AxisInfo` / `ChartSeries`** — type, title, axes with ticks and
  units, series with legend colour and coarse trend.
- **`VisualObject` / `SceneInfo`** — Mirage's model-assisted reading: a one-line
  scene summary plus named objects with an approximate box, colour and one-line
  description. Explicitly labelled model-assisted in the export, never mixed
  into measured text.
- **`FigureInfo` / `FigureMarker`** — a drawn figure (star, triangle, …), its
  point count when known, and small markers attached to it. Each marker carries
  an `angle_deg` measured from the figure's own centre and a coarse 8-way
  `position` (`left`, `top-right`, …), plus a confidence.
- **`Relationship`** — `source`, `relation` (`points_to`, `inside`,
  `belongs_to`, …), `target`, `status` (`observed` / `candidate` /
  `uncertain`), `basis` (`arrow`, `geometry`, `alignment`, `colour`, `vlm`,
  `user`), confidence and an optional note.
- **`Uncertainty`** — plain-language text, severity, related region ids.
- **`Reading`** — the page reader's semantic answer: `summary`, `page_kind`,
  the verbatim `question_text`, a `ReadingFormula` (`latex`, `plain`, `parts`),
  a concrete `figure` description, `options`, `asks`, `unclear`, and the model
  name. Always interpretation; never merged into text or coordinates.
- **`Document`** — image meta, types and reasons, features, regions, tables,
  chart, figures, scene, reading, relationships, uncertainties, stage timings,
  engine info (including `vlm_used` and `vlm_model`).

Coordinates stay normalised end to end; only CV code converts to pixels.

## Classification is evidence-gated

`classify()` does not average vague signals. It asks each specialised extractor
what it can actually prove, then scores:

- a real axis pair with numeric tick labels is chart evidence;
- a grid that reconstructs into ≥ 4 text cells with fill ≥ 0.15 is table
  evidence;
- numbered items plus blank answer space is worksheet evidence;
- a full-width bar at the top, UI words, code/log lines and a dark uniform
  background are screenshot evidence;
- dense prose lines are document evidence.

The strongest type wins. `table` is co-reported only when a table was actually
built and the page is a document/worksheet/screenshot — never beside a chart,
because plot gridlines are not a table. A page of numbered questions that
contains a table is a worksheet, not "a table".

## Relationship rules

Relationships are the part most likely to mislead an AI, so the bar is high.

**Join fragments before measuring them.** Hough reports a shallow callout as a
staircase of horizontal pieces. `vision.merge_lines()` groups pieces that abut or
share a line, fits each group by SVD and emits one segment on the fitted line, so
the endpoint used below is the end of the whole arrow rather than the first
fragment that happens to touch a large outline.

1. **Leader lines.** A connector's endpoint within `max(0.02, 1.4 × line
   height)` of a label anchors it. The other endpoint must lead *away* from the
   label, and gets linked to a shape only if the endpoint is within a small pad
   of that shape's **outline** (not its filled area, so a label can land on a
   small shape inside a large enclosing boundary). Connectors shorter than 18 px
   with no target are ignored; longer ones become an uncertainty.
2. **Specific beats enclosing.** When two candidates are close, prefer the one
   with `area_frac < 0.15`; a whole-page frame is a poor referent.
3. **Containment.** `inside` is emitted only for the direct parent of a shape,
   only when coverage > 92% and the parent is < 15% of the frame.
4. **No proximity facts.** A label near a shape with no connector is not linked;
   diagrams close with a single note naming unlinked labels.
5. **Contradictions become uncertainty.** Two targets within 0.08 confidence of
   each other demote both to `uncertain`.
6. **Leader lines only run for diagrams and charts.** On screenshots the same
   rules would produce a page of "target unclear" noise.
7. **A label must read as a name.** Only text with a word of three letters (or
   two CJK characters) can raise "its target is unclear". OCR of a formula gives
   tokens such as `ζ(s)`, `ns`, `n=1`, and treating each as a mislabelled arrow
   used to turn one equation into four uncertainties — and into a confident
   "labelled diagram". Classification applies the same test: shapes with no
   word-like text are a formula or graphic, not a diagram.

## Tables and charts

**Tables.** Long horizontal/vertical segments are clustered, the densest
regular run wins (stray page rules must not become phantom rows), and text
regions are bucketed by cell centre. A grid is rejected below 4 filled cells or
below 0.15 fill, which is what separates a table from a plot's gridlines or a
diagram's nested boxes.

**Charts.** The bottom spine is the horizontal rule nearest the frame bottom;
the y axis is the vertical rule meeting it on the left. Tick labels are numeric
text just outside the plot; axis titles are the non-numeric labels in the same
band. Legend swatches are small saturated patches near labels, matched to plot
colours by hue. Series direction is a coarse comparison of where the coloured
pixels sit left versus right. Plotted values are deliberately not inferred.

## Vision understanding (Mirage)

Two different questions are answered by two different means, on purpose:

- **Naming the scene** is a model job. `MirageVision.describe()` asks the local
  `Cactus-Compute/mirage` package for a scene summary and a generic object list
  and stores the result as `SceneInfo` / `VisualObject`. These are labelled
  "model-assisted interpretation" in every export; they are never merged into
  extracted text or measured coordinates. The model is optional: if the package
  is missing or fails, the stage records a warning and the rest of the pipeline
  continues.

- **Measuring marker positions** is a geometry job. The model returns the same
  `top` for every marker panel and cannot be trusted to place a circle or a
  cross; contours can. So a figure is described by `shape` (model-assisted name)
  plus `point_count` and marker angles (measured).

### Finding a figure panel

A worksheet figure stands alone inside a small box. The finder looks for a
**closed interior loop** that looks like a polygon-shaped hole: fill ratio
`0.60–0.88`, roundness `0.62–0.82`, 4–7 convex-hull vertices, aspect `0.6–1.7`.
That describes the hexagon inside a star and rejects table cells, radio buttons
and photo blobs. The panel box is the loop box grown 2.0× so the star's points
and any marker standing on them stay inside.

### Locating the markers

- A **circle** marker encloses a round hole. Holes with roundness above `0.78`
  and a near-square aspect, away from the figure's centre, are circles. This is
  the reliable one.
- A **cross** marker is not a closed loop: it is drawn across the figure's
  outline, so its stroke merges into the figure and it never appears as a hole.
  It is found instead from its pale shaded fill: the figure's lines cut the fill
  into two or three short arms that cluster around one radial direction. The
  arm cluster gives the position; the spread of the arms lowers the confidence.
  Crosses therefore report lower confidence than circles, and the export says so
  rather than hiding it.

Positions are reported both as an angle (image coordinates: 0° = right, 90° =
down) and a coarse 8-way sector, so two options can be compared without reading
numbers.

## The page reading

Two local models do different jobs, and the split matters:

- **Mirage (51M parameters)** names shapes and scene objects cheaply. It does not
  read a page, and its "text block" guesses are dropped because OCR reads text
  better.
- **The page reader** (Ollama, e.g. `gemma4:e2b`) reads the whole page and answers
  the questions a person would: what is this page, what does it ask, what is the
  formula, what is in the figure, what are the options. This is the stage that
  turns a shattered formula into a usable question.

The reader is a separate IR node (`Reading`) and a separate Markdown section that
leads the document. The evidence underneath is unchanged: extracted text,
regions, tables, figures and timings. Three rules keep the interpretation honest:

1. **It never supplies text or coordinates.** OCR and CV own those. A formula
   the reader returns is shown as LaTeX plus a plain-language reading, not as
   extracted text.
2. **Placeholders are not content.** A model that writes `"figure": "empty"` or
   echoes the prompt's `["A ...", "B ..."]` has not read the page; those values
   are discarded, and options are only kept when at least two entries are
   lettered or numbered.
3. **No model, no pretence.** When the model is missing the job still succeeds,
   the output says no semantic reading was produced, and OCR formula fragments
   are shown clearly marked as fragments rather than presented as a formula.

The reader is on by default and costs 2–8 s on an M5 Pro depending on page size. `LVB_ENABLE_VLM=0`,
`lvb process --no-vlm` or `use_vlm: false` in the API turns it off; the desktop
app follows the engine, and shows `reading with <model>` or `text only` in the
status line. Health reports `vlm_available` / `vlm_model`, cached for 30 s.

## HTTP service (`engine/lvb/service/api.py`)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | status, version, stage list, page-reader availability |
| GET | `/api/config` | modes, stage labels, limits |
| POST | `/api/images` | multipart upload → image id + preview URL |
| POST | `/api/images/paste` | data-URL upload (clipboard) |
| GET | `/api/images/{id}/preview` | bounded PNG preview |
| POST | `/api/images/{id}/rotate` | rotate stored original 90° |
| POST | `/api/jobs` | start analysis (`image_id`, question, type override, mode) |
| GET | `/api/jobs/{id}` | stage, progress, status, error |
| GET | `/api/jobs/{id}/result` | IR + all three Markdown outputs |
| POST | `/api/jobs/{id}/cancel` | cooperative cancellation |
| DELETE | `/api/session` | delete images and jobs |
| GET | `/api/samples`, `/api/samples/{name}` | bundled samples |

Behaviour that matters:

- One job runs at a time (`run_lock`); a second request queues.
- Pipelines are cached per VLM setting, so model load is paid once.
- The session lives in `tempfile.mkdtemp("lvb-session-")`, removed on shutdown.
- If `LVB_API_TOKEN` is set (the shell always sets it), every `/api/` request
  needs `X-LVB-Token` or `?token=`; CORS allows only `tauri://localhost` and
  loopback dev origins.
- Errors are typed (`LvbError` subclasses with stable `LVB_E_*` codes); the job
  reports `[code] message` and the UI shows it without a stack trace.

## Desktop shell

**Rust (`src-tauri/src/lib.rs`).** On setup: find Python (`LVB_ENGINE_PYTHON` →
`engine/.venv` → packaged resource), pick a free loopback port, mint a token,
spawn `python -m lvb.cli serve --port <p>`, redirect output to
`$TMPDIR/lvb-engine.log`, store the child. The frontend asks for `{base_url,
token}` via the `engine_info` command. On exit, the child is killed and reaped.

**Frontend (`src/main.ts`, no framework).** A small state machine: wait for
health → upload → poll job → render. Edits live in the textarea; switching modes
warns before discarding them. Paste and drag/drop read `File` objects directly
(`dragDropEnabled: false` keeps the webview's HTML5 drop events). Copy uses the
async clipboard with an `execCommand` fallback. Export creates a local Blob
download. No image bytes are ever base64'd in the frontend except via the
engine's paste endpoint, which the UI does not use (it uploads files directly).

## Testing

- `engine/tests/test_engine.py` — loader errors, schema invariants, exporter
  modes, relationship evidence, line merging, validator repairs.
- `engine/tests/test_service.py` — real pipeline through the HTTP API: upload,
  job polling, result shape, paste, preview, rotate, samples, token auth,
  session clearing.
- `engine/tests/test_samples.py` — freezes what each bundled sample is
  classified as, reads, tabulates and asserts, so quality drift is a failing
  test rather than a surprise. `samples/expected/*.json` is that contract.
- `engine/tests/test_mirage_ocr.py` — tile planning and fragment stitching
  without loading the model: coverage, overlap, bounded tile count, and that
  overlapping fragments join without duplicating words.
- `engine/tests/test_figures.py` — sector mapping, empty-page rejection, and the
  five-panel acceptance image (circle and cross position per figure, and that
  crosses are reported as less certain than circles).
- `apps/desktop/scripts/ui-check.mjs` — Playwright (installed Chrome) walks the
  empty state, all four samples, mode switching, the question flow and rotate;
  fails on console errors. Screenshots land in `$TMPDIR/lvb-ui/`.
