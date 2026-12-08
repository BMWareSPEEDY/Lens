# Product specification (MVP)

Derived from the original blueprint
(`~/Downloads/Local_vision_bridge_plan.md`), narrowed to what this repository
actually ships and why.

## Problem

Text-only AI chats cannot accept an image. The workarounds are bad:

- Uploading the image to a service breaks privacy and is often blocked.
- Running OCR gives a flat wall of words: table rows lose their columns, a
  chart becomes a list of numbers, a labelled diagram loses which label belongs
  to which part.
- Describing the image by hand is slow and lossy.

The gap is not character recognition. It is **structure**: which text is a
heading, which numbers form a row, which label points at which shape, and what
the software is not sure about.

## Product

A single-purpose desktop utility that converts one image into structured,
editable Markdown, locally, and makes uncertainty explicit.

Positioning: *the bridge between an image and the AI you already use.* It is
not an AI chat, not an OCR suite, and not a workspace.

## Principles

1. **Local by default.** No upload, no account, no telemetry. The network is
   only touched if the user enables the optional local model.
2. **Preserve meaning, not just text.** Reading order, tables, chart axes,
   labels and containment are part of the output.
3. **Be honest about uncertainty.** Every inferred relationship has a status
   and evidence basis; unreadable text is flagged rather than guessed.
4. **User reviews before sharing.** The result is editable and the primary
   action is Copy, not Share.
5. **The common path stays small.** Drop → wait → review → copy.

## MVP scope

### In

- Input: drag and drop, clipboard paste, file picker, four bundled samples.
- Local pipeline: validation, preprocessing, OCR, layout, classification,
  table/chart/diagram extraction, relationship reconstruction, validation,
  Markdown export.
- Three output modes: Detailed, Concise, Text only.
- Editing: the generated Markdown is the edit surface (fix OCR, rename labels,
  change values, remove sections).
- Review aids: detected type with confidence, uncertainty list, stage progress.
- Stickiness: rotate, replace, clear session, copy, export `.md`.
- Local page reader (Ollama vision model) that explains what the page says,
  on by default when the model is installed, always labelled and kept separate
  from extracted facts. Degrades to a stated "text only" note without it.

### Out (explicitly)

- Provider integrations (OpenAI, Anthropic, Gemini keys) and any cloud call.
- Accounts, sync, teams, plugin marketplace.
- Video, mobile, browser extension.
- Model training, custom fine-tunes, equation-to-LaTeX.
- Multi-image sessions, history, batch processing.

## User flow

1. Open the app. It shows a drop zone and four sample images.
2. Drop/paste an image. The right pane lists the stages while the engine
   works.
3. When ready: detected type chips, any uncertainties, and the Markdown.
4. The user edits the textarea if something is wrong.
5. Copy, or export Markdown, then paste into their AI chat.
6. Clear deletes the image and result from disk.

![Empty state: drop zone, paste hint and the four samples](assets/empty.png)

## Output contract

Detailed mode always contains, in order:

```
# Image context
## What this image shows  the page reader's answer: what the page says
   ### Printed text       the question/instructions verbatim
   ### Formula            LaTeX, plain-language reading, symbol meanings
   ### Figure             concrete description of the diagram
   ### Answer options     only when real lettered options were read
   ### What is being asked
## Image type            detected type + confidence wording
## Extracted text        reading order; low-confidence lines tagged
## Structure             tables / chart / relationships when present
## Relationships         only observed or candidate links
## Uncertainties         plain-language, each actionable
[## User's question]    if the user supplied one
## Instruction for the AI
---
prompt wrapper explaining this is a reconstruction, not the image
```

Without a page reader the first section says so explicitly and any formula the
text reader shattered into pieces is shown as `## Formula (fragments)`, marked as
hints rather than a formula.

Concise mode keeps type, summary, table header and relationships; text-only
mode returns OCR text and nothing else. The app never claims concise mode is
more accurate.

## Decisions and trade-offs

| Decision | Why |
| --- | --- |
| Tauri v2 + Rust shell, not Electron | Small binary, native webview, cheap process supervision. |
| Python engine as a separate process | OCR/CV ecosystem is Python; the shell stays thin and the engine is testable from a CLI. |
| RapidOCR (PP-OCRv6 ONNX) | Bundled 33 MB models, no system dependency, fast on Apple Silicon, no PaddlePaddle (~1 GB). |
| Deterministic extraction first | Users can inspect why a claim was made; the VLM cannot overwrite facts. |
| Normalised 0..1 IR coordinates | Resolution independent, easy to validate and to send to a UI. |
| Textarea editing, not a block editor | Honest, fast, and guarantees "what you see is what is copied" for the MVP. |
| One image at a time | Memory: ONNX models plus a 40 MP image; no benefit to parallel jobs on a laptop. |

## Acceptance checklist

Mirrors §23 of the blueprint.

**Core workflow**

- [x] Add an image by drag and drop
- [x] Paste an image from the clipboard
- [x] Preview the source image
- [x] Process locally
- [x] Extract text with layout information
- [x] Generate structured context
- [x] Identify and flag uncertain information
- [x] Edit the result
- [x] Copy AI-ready context
- [x] Export Markdown
- [x] Clear the current session

**Privacy**

- [x] No image uploaded in the default workflow
- [x] No remote inference by default
- [x] Network behaviour documented (`docs/privacy.md`)
- [x] Temporary files handled safely
- [x] Extracted content not written to logs
- [x] User knows copy/export is how content leaves

**Quality**

- [x] OCR evaluated on a fixed sample set (`docs/evaluation.md`)
- [x] At least one structured category beyond raw OCR (tables, charts, diagrams)
- [x] Unsupported relationships are not presented as facts
- [x] Unreadable values are flagged
- [x] Output usable by a separate text AI
- [x] Performance measured on documented hardware

**Release**

- [ ] Installation works on a clean machine (packaging is roadmap item 1)
- [x] Model licences documented (`models/README.md`)
- [x] Known limitations listed (`README.md`)
- [x] Sample images included
- [x] README includes a demo
- [x] Useful error messages (typed codes, stage, actionable text)
