# Models

No model binaries are committed to this repository. This page records what the
engine uses, where it comes from, and what it is licensed under, so a release
can be audited without downloading anything.

## Text recognition

`lvb doctor` reports the reader that actually ran. The default is
`ocr_backend="auto"`, which picks the best reader present on the machine:

| Reader | Platform | How it runs | Measured strength |
| --- | --- | --- | --- |
| `apple_vision` | macOS | compiled on first use from Swift against the OS Vision framework; cached in `$TMPDIR/lvb_vision_cache`; no model download | most accurate on every bundled sample (0.94–1.00 text similarity) |
| `mirage` | any | tiled crop reader from `cactus-compute`; weights cached in `~/.cache/cactus` | good on prose and diagrams (0.94), weaker on dense small print/tables (0.65–0.79) |
| `rapidocr` | any | bundled ONNX models, CPU | solid fallback, no compiler needed |
| `tesseract` | any | system binary | fallback only; poorer layout |

Force one with `LVB_OCR_BACKEND=mirage` (or `apple_vision` / `rapidocr` /
`tesseract`). This only decides who reads text; the Mirage understanding stage
below runs on every platform whenever the package is installed.

The RapidOCR fallback ships inside the virtualenv (~32 MB, ONNX Runtime CPU, no
GPU and no network at analysis time):

```
engine/.venv/lib/python3.13/site-packages/rapidocr/models/
  PP-OCRv6_det_small.onnx               9.9 MB   text detection
  PP-OCRv6_rec_small.onnx              21.2 MB   text recognition
  ch_ppocr_mobile_v2.0_cls_mobile.onnx  0.6 MB   flip classifier
```

Licences: `rapidocr` 3.10 Apache-2.0, PP-OCRv6 mobile models Apache-2.0
(PaddleOCR release), `onnxruntime` 1.32 MIT, `opencv-python-headless` 5.1
Apache-2.0. Apple Vision uses the OS framework and the Swift toolchain already
on the machine; nothing is downloaded.

## Mirage (vision understanding + optional text)

`Cactus-Compute/mirage` is the local vision model behind the scene description,
generic object list and figure naming. It is an optional dependency:

```bash
engine/.venv/bin/python -m pip install cactus-compute
```

| Property | Value |
| --- | --- |
| Parameters | 51.3 M |
| Weight size | ~21.6 MB at 2-bit (~0.24 GB at 16-bit) |
| Encoder input | 512×512 px, 16×16 patch grid |
| Output boxes | relative 0–1000 |
| Text reader | resizes crops to height 48, slides 48×320 windows with 96 px overlap |
| Scripts | Latin only |
| Licence | Apache-2.0 (`cactus-compute` 4.3.1) |
| Network | weights downloaded once from the Cactus CDN at first use; never at analysis time |

Because the encoder canvas is 512 px, wide pages are **tiled with overlap** before
Mirage sees them (default 512 px tiles, 128 px overlap, capped at 48 tiles), and
tile-local boxes are mapped back to global normalised coordinates. Tiling is what
makes Mirage OCR usable: on the maths acceptance image the full-frame read lost
most of the paragraph, while the tiled read returned the complete sentence and
all four option labels.

`lvb doctor` reports whether the package is installed, and whether scene and
figure stages are on. Set `LVB_MIRAGE_VISION=0` to disable the understanding
stage. Telemetry is disabled in-process (`CACTUS_TELEMETRY=0`, `DO_NOT_TRACK=1`)
before the model is constructed.


## The page reader (local vision-language model)

On by default when the model is installed; skipped with a warning when it is not.
The model is not bundled and is not downloaded by this app: you install it
yourself with Ollama, and the engine talks to `LVB_OLLAMA_URL` (default
`http://127.0.0.1:11434`).

The default is `gemma4:e2b`, chosen because it was already installed on the
development machine and answers a small JSON contract reliably:

```bash
ollama pull gemma4:e2b      # ~5.2 B parameters, nvfp4 quantisation
LVB_VLM_MODEL=other:tag .venv/bin/python -m lvb.cli doctor
```

`ollama show gemma4:e2b` on the development machine reports the **Apache-2.0**
licence text. Treat that as a property of this particular build, not a general
claim about every Gemma checkpoint: check the licence of whatever tag you pull
before redistributing it or shipping it inside an app.

Rules the engine enforces around the model:

- what it returns is stored as a `Reading` and printed under **What this image
  shows**, never as extracted text, coordinates or relationships;
- placeholders (`"empty"`, `"N/A"`, the prompt's own `"A ..."` example) are
  discarded, and answer options are only kept when they look like real options;
- the prompt asks for JSON and the response is discarded if it is malformed;
- a missing model, a timeout or a bad response is a warning plus one uncertainty
  note, never a failed analysis;
- `think: false` is sent because reasoning models otherwise spend the whole
  token budget on hidden reasoning and return an empty answer;
- `LVB_ENABLE_VLM=0`, `--no-vlm`, or `use_vlm: false` turns it off.

## What is deliberately not included

- `rapid-layout` and `rapid-table` (optional, behind `engine/pyproject.toml`
  extras). The deterministic table and chart extractors do the work today;
  adding a learned model is a quality experiment, not a dependency.
- Any cloud OCR or vision API. The only outbound request the app can make is to
  the local Ollama URL you configure.
- Fine-tuned or custom models. There is no training step in this repository.
