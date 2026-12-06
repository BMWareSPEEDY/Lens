# Models

No model binaries are committed to this repository. This page records what the
engine uses, where it comes from, and what it is licensed under, so a release
can be audited without downloading anything.

## OCR (always used)

RapidOCR is a Python package; the det/rec/cls models are installed with it as
part of `pip install -e engine/` and live inside the virtualenv:

```
engine/.venv/lib/python3.13/site-packages/rapidocr/models/
  PP-OCRv6_det_small.onnx            9.9 MB   text detection
  PP-OCRv6_rec_small.onnx           21.2 MB   text recognition
  ch_ppocr_mobile_v2.0_cls_mobile.onnx  0.6 MB  0°/180° flip classifier
```

About 32 MB total, ONNX Runtime CPU execution, no GPU and no network at
analysis time. These are the "small" variants: they favour speed and memory over
the last percent of accuracy, which is the right trade for screenshot-sized
input on a laptop.

| Component | Version | Licence |
| --- | --- | --- |
| `rapidocr` | 3.10.0 | Apache-2.0 |
| PP-OCRv6 / PP-OCR mobile models | shipped by rapidocr | Apache-2.0 (PaddleOCR model release) |
| `onnxruntime` | 1.32.0 | MIT |
| `opencv-python-headless` | 5.1.0 | Apache-2.0 |

`lvb doctor` reports the backend and whether it initialises. To use the system
Tesseract instead, set `LVB_OCR_BACKEND=tesseract`; it is a fallback, not the
default, because its layout output is poorer for tables and diagrams.

## Optional vision-language model (off by default)

Only contacted when model-assisted notes are explicitly enabled
(`LVB_ENABLE_VLM=1`, `lvb process --vlm`, or `use_vlm` on a job). The model is
not bundled and is not downloaded by this app: you install it yourself with
Ollama, and the engine talks to `LVB_OLLAMA_URL` (default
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

- output is stored as `VlmNote` and printed under **Model-assisted notes**, never
  as extracted text, coordinates or relationships;
- the prompt asks for JSON and the response is discarded if it is malformed;
- a missing model, a timeout or a bad response is a warning plus one uncertainty
  note, never a failed analysis;
- `think: false` is sent because reasoning models otherwise spend the whole
  token budget on hidden reasoning and return an empty answer.

## What is deliberately not included

- `rapid-layout` and `rapid-table` (optional, behind `engine/pyproject.toml`
  extras). The deterministic table and chart extractors do the work today;
  adding a learned model is a quality experiment, not a dependency.
- Any cloud OCR or vision API. The only outbound request the app can make is to
  the local Ollama URL you configure.
- Fine-tuned or custom models. There is no training step in this repository.
