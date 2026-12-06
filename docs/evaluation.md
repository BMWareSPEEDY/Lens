# Evaluation

What has been measured, on what, and what has not been measured. The short
version: the engine is checked against four fixed synthetic samples whose correct
answer is known because the images are generated from it. That pins the pipeline
and catches regressions. It is not evidence about photographs, handwriting or
scans of real paper.

## Fixed set

`scripts/setup/make_samples.py` draws four images with PIL and matplotlib. No
personal data, no downloads, and the ground truth is the code that draws them.

| File | Size | What it exercises |
| --- | --- | --- |
| `diagram_plant_cell.png` | 1280×900 | nested shapes, 6 callout arrows, a page title |
| `chart_temperature.png` | 1170×780 | line chart, axes, ticks, legend, two series colours |
| `worksheet_science.png` | 1000×1300 | numbered questions, a ruled 5×3 table, a horizontal rule |
| `screenshot_error.png` | 1100×700 | UI chrome, mono terminal text, a red error line, buttons |

Deliberate traps: the chart's gridlines must not become a table; the diagram's
callout arrows cross the cell wall; the screenshot's error line is low-contrast
red on light grey; the worksheet has a full-width rule above the table.

## How a run is checked

1. `lvb bench samples/input` prints type, region/table/relationship counts and
   wall time per image.
2. `tests/test_samples.py` compares each result with `samples/expected/*.json`:
   detected types, every extracted text line in order, table grids, every
   relationship (source label, relation, target, status) and uncertainty count.
   Timings, ids and probabilities are left out on purpose — they drift without
   meaning anything.
3. `apps/desktop/scripts/ui-check.mjs` drives the real UI in Chrome: empty
   state, all four samples, mode switching, the question flow, rotate, and no
   console errors.

A change is accepted only if the snapshot diff is read. Regenerating expected
files is possible (`LVB_UPDATE_EXPECTED=1 pytest tests/test_samples.py`) and is
not a way to make a failure go away.

## Results

Measured on macOS 27.2.1, Apple M5 Pro, Python 3.13.13, RapidOCR 3.10 (PP-OCRv6
small), ONNX Runtime 1.32, OCR working copy capped at 2400 px. Warm process,
median of three runs; cold start adds roughly 0.7 s for model load.

| Sample | Detected | Text | Structure | Uncertainties | Time |
| --- | --- | --- | --- | --- | --- |
| diagram | `diagram` 85% | 7/7 | 6 label→shape links, 1 containment | 1 | ~0.33 s |
| chart | `chart` 100% | 15 lines | line chart, both axes, 10 tick labels, 2 series | 1 | ~0.31 s |
| worksheet | `worksheet` + `table` 71% | 26 lines | 5×3 table, all cells correct | 0 | ~0.43 s |
| screenshot | `screenshot` 74% | 13/14 correct | UI text, button labels | 1 | ~0.45 s |

Details worth knowing:

- **Diagram.** Five arrows end on a shape and are reported `observed`; the
  Chloroplast arrow stops a few pixels short of the organelle, so it is reported
  as `candidate` with the note "leader line ends next to the structure". The
  grey nucleus contains the inner oval, reported as `inside`. "Plant cell
  structure" is a title with no connector, so it gets one uncertainty note about
  nothing being established for it.
- **Chart.** Type, title, both axis titles, the y ticks 10/20/30, the x ticks
  0–30 and the legend → colour mapping for Series A/B are read. No plotted value
  is estimated; the output says so explicitly. A rising/falling trend is
  reported only as a coarse colour-mass comparison.
- **Worksheet.** The 5×3 grid is reconstructed exactly, header row included. The
  page rule above the table and the numbered questions do not become phantom
  rows or a second table. Cost: the underscores in `Name:` / `Date:` are not
  text, and `a) Which…` loses its space because the marker and the question are
  separate text objects.
- **Screenshot.** 13 of 14 drawn strings are exact. The red-on-light-grey
  `ValueError: unsupported image mode 'RGBA'` line is read as
  `na, no n o rob` at 0.64 confidence and flagged as "read with low confidence;
  verify the characters". This is the intended failure mode: wrong text that is
  visible as wrong, rather than a confident invention.

![The diagram sample in the app: detected type, one uncertainty and the edited output](assets/diagram.png)

## What this does not tell you

- **Synthetic ≠ real.** Matplotlib and PIL produce crisp, axis-aligned,
  high-contrast text. Photos of paper, phone screenshots with scaling blur,
  faxes and JPEG artefacts will do worse. No CER/WER figure on a real corpus has
  been computed.
- **No handwriting.** The OCR models are not handwriting models.
- **Latin script only** in the samples. The bundled PP-OCRv6 recogniser is a
  Chinese/English model; other scripts are untested.
- **No table stress beyond the ruled 5×3 case:** merged cells, multi-page
  tables, rotated tables and dense financial tables are not covered.
- **No chart variety:** one line chart. Bar, scatter, pie, dual axes, log axes
  and charts without a visible legend are handled conservatively (type + title +
  readable labels) but not benchmarked.
- **No diagram variety:** one biology diagram. Flowcharts, circuits, network
  diagrams and maps are untested; a box-and-arrow flowchart should do well
  because it relies on the same connectors and containment.
- **One image per run.** Memory use with several 40 MP images open at once has
  not been measured.

## Reproducing

```bash
cd engine
.venv/bin/python -m lvb.cli bench ../samples/input
.venv/bin/python -m pytest                 # includes the frozen snapshots
cd ../apps/desktop && npm run dev &        # UI check needs the Vite server
node scripts/ui-check.mjs                  # screenshots in $TMPDIR/lvb-ui/
```

Regenerating the samples themselves (`python scripts/setup/make_samples.py`)
rewrites the images; expected summaries must then be reviewed and re-frozen.
