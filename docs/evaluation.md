# Evaluation

What has been measured, on what, and what has not been measured. The short
version: the engine is checked against four fixed synthetic samples whose correct
answer is known because the images are generated from it, plus one private
screenshot of a rotation/reflection question that pins figure and marker
detection. That pins the pipeline and catches regressions. It is not evidence
about photographs, handwriting or scans of real paper.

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

Measured on macOS (Apple silicon), Python 3.13, text reader `apple_vision` (the
`auto` default on macOS), Mirage 4.3.1 for scene and figures, OCR working copy
capped at 2400 px. Warm process, median of three runs; cold start adds roughly
0.7 s for the RapidOCR model load and 8–9 s for Mirage's first load.

| Sample | Detected | Text | Structure | Uncertainties | Time |
| --- | --- | --- | --- | --- | --- |
| diagram | `diagram` 85% | 7/7 | 6 label→shape links, 1 containment | 1 | ~0.47 s |
| chart | `chart` 100% | 11 lines | line chart, both axes, 2 named series | 1 | ~0.33 s |
| worksheet | `worksheet` + `table` 70% | 26 lines | 5×3 table, all cells correct | 8 | ~0.60 s |
| screenshot | `screenshot` 73% | 14/14 | UI text, one button relation | 1 | ~0.45 s |

Details worth knowing:

- **Diagram.** Five arrows end on a shape and are reported `observed`; the
  Chloroplast arrow stops a few pixels short of the organelle, so it is reported
  as `candidate` with the note "leader line ends next to the structure". The
  grey nucleus contains the inner oval, reported as `inside`. "Plant cell
  structure" is a title with no connector, so it gets one uncertainty note about
  nothing being established for it.
- **Chart.** Type, title, both axis labels and the Series A/B colour mapping are
  read. The `apple_vision` reader drops some isolated small numerals, so the
  y-axis reports one tick (`30`) and the y label is truncated to
  `Temperature (°`; the x-axis reports five ticks. The classifier was relaxed to
  accept one y label when the x-axis has three or more tick labels and the y
  spine is long, because otherwise a real chart was demoted to "screenshot". No
  plotted value is estimated; the output says so explicitly.
- **Worksheet.** The 5×3 grid is reconstructed exactly, header row included. The
  eight uncertainties are confidence flags on short cells and question numbers,
  not wrong values; the reader is conservative about one- and two-character
  reads.
- **Screenshot.** All 14 drawn strings are exact, including the red-on-light-grey
  `ValueError: unsupported image mode 'RGBA'` line that the previous RapidOCR
  default misread. The uncertainty is the intended "read with low confidence"
  flag, not a wrong value.

## Text readers, measured

Text extraction decides who reads the page; the rest of the pipeline consumes
whatever that reader returns. Measured against the four frozen text lists
(sequence similarity, higher is better):

| Reader | diagram | chart | worksheet | screenshot | maths |
| --- | --- | --- | --- | --- | --- |
| `apple_vision` | 1.00 | 0.94 | 0.98 | 0.98 | 13 lines, paragraph exact |
| `rapidocr` | ~1.00 | ~1.00 | ~0.98 | ~0.90 | 13 lines, some spacing lost |
| `mirage` (tiled) | 0.94 | 0.65 | 0.79 | 0.76 | 13 lines, paragraph exact |

`apple_vision` reads prose and low-contrast text best; `rapidocr` is more
complete on isolated small numerals (chart ticks); tiled Mirage is competitive on
prose and diagrams but weakest on dense small print, and is 4–5× slower on a wide
page because the 512 px canvas forces many tiles. That is why `auto` uses Apple
Vision on macOS, Mirage on platforms that lack it, and keeps all three
selectable.

## The maths acceptance case

The motivating failure was a screenshot of a rotation/reflection question with
five star options. The engine previously returned the paragraph but none of the
five figures or their markers.
`pipeline/diagrams/figures.py` now finds all five panels, names them (Mirage:
"six-pointed star", p 0.76–0.92) and measures both markers from each figure's own
centre:

| Option | Circle | Cross |
| --- | --- | --- |
| original | left (−172°) | top (−90°) |
| 1 | bottom-right (58°) | top-right (−34°) |
| 2 | top-right (−46°) | top-left (−135°) |
| 3 | top-left (−118°) | top-right (−32°) |
| 4 | right (20°) | bottom (108°) |

Circles are found from the round hole they enclose (confidence ~0.89); crosses
are found from the pale fill of their arms where they merge into the star
(confidence ~0.67–0.74). The export states the cross measurement is less certain
rather than presenting both as equal. `tests/test_figures.py` pins this table.

![The diagram sample in the app: detected type, one uncertainty and the edited output](assets/diagram.png)

## The formula page: before and after the page reader

A real screenshot of a single displayed formula (the Riemann zeta series) was the
hard case: there is no prose to carry the meaning, so everything depends on the
formula being reconstructed. The image is private and not in the repository;
numbers below are from the development machine.

Without the reader, the whole output for that page is:

```
## Image type
Document or scanned page

## Extracted text
1     [low-confidence read]
Ș(S) =  [low-confidence read]
ns    [low-confidence read]
n=1   [low-confidence read]

### Visual regions
- light blue oval structure at x 0.52–0.72, y 0.21–0.70    ← the Σ
```

Two low-confidence notes ask the user to verify `1` and `ns`. Nothing says what
the page is. A text-only reader cannot act on this.

With the reader (7.5 s total, 5.4 s of it the model), the same page starts:

```
## What this image shows
_Read by the local vision model `gemma4:e2b` — a math formula._

The page displays a mathematical equation defining the function $\zeta(s)$ as an
infinite sum.

### Formula
- LaTeX: `\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s}`
- In words: zeta of s equals sum from n equals 1 to infinity of 1 over n to the
  power of s
- Symbols: zeta(s): the function being defined. \sum_{n=1}^{∞}: sum from n = 1 to
  infinity. \frac{1}{n^s}: one divided by n raised to the power of s.

### What is being asked
The page presents the definition of the Riemann zeta function as an infinite series.
```

The OCR text is still below as evidence, the two uncertainty notes about `1` and
`ns` are dropped because the reading settles them, and the shattered pieces are
not shown as a competing "formula". The `## Formula (fragments)` section only
appears when no reading exists.

What is deliberately not claimed: the model sometimes adds an interpretation the
page does not print (one run called `ζ(s)` "the expected value"). The prompt now
forbids naming a formula the page does not name, the output labels the whole
section as interpretation, and the LaTeX is what should be trusted. On one run it
also described the numerator `1` as "the starting value for the index n"; the
symbol list is the least reliable field, and the LaTeX above it is the check.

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
  readable labels) but not benchmarked. The chart classifier now tolerates one
  readable y label, so a very sparse axis may rely mostly on the x ticks.
- **No diagram variety:** one biology diagram. Flowcharts, circuits, network
  diagrams and maps are untested; a box-and-arrow flowchart should do well
  because it relies on the same connectors and containment.
- **Figures are one case.** The marker analyser is validated on five printed
  star options in a screenshot. Hand-drawn figures, stars overlapping each
  other, markers of other shapes, and phone photos with perspective skew are not
  measured.
- **Mirage text is Latin-only and weak on dense small print.** Its tiled reader
  is good on prose and diagrams but behind Apple Vision and RapidOCR on table
  cells and tick labels, and it re-reads a wide page tile by tile (4–5× slower).
- **One image per run.** Memory use with several 40 MP images open at once has
  not been measured.
- **The page reader is measured on a handful of pages.** Two maths pages, one
  science worksheet, one chart, one error dialog. It reads printed formulas
  correctly on all of them, but there is no accuracy figure over a corpus, no
  test of handwriting or photographed paper, and it adds 5–8 s per page. A
  different model will differ; `LVB_VLM_MODEL` changes it without code.
- **The reader's prose can over-interpret.** Summary and symbol descriptions can
  add a name or a purpose the page does not print. They are marked as
  interpretation, and the LaTeX and OCR text are the checkable layer.
- **Reader availability is environmental.** With no vision model installed the
  output is honestly text-and-geometry only, which is much weaker on formulas.

## Reproducing

```bash
cd engine
.venv/bin/python -m lvb.cli bench ../samples/input
.venv/bin/python -m pytest                 # includes the frozen snapshots
LVB_OCR_BACKEND=mirage .venv/bin/python -m lvb.cli bench ../samples/input  # compare readers
cd ../apps/desktop && npm run dev &        # UI check needs the Vite server
node scripts/ui-check.mjs                  # screenshots in $TMPDIR/lvb-ui/
```

Regenerating the samples themselves (`python scripts/setup/make_samples.py`)
rewrites the images; expected summaries must then be reviewed and re-frozen.
