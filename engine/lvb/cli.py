"""Command line interface.

Phase 1 of the build plan lives here: image in, structured Markdown out, with
timings and no UI required.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lvb.config import EngineConfig
from lvb.errors import LvbError
from lvb.pipeline.export import markdown as exporter
from lvb.pipeline.runner import Pipeline


def _progress(stage: str, status: str, message: str) -> None:
    if status == "started":
        print(f"  · {message} …", file=sys.stderr)


def cmd_process(args: argparse.Namespace) -> int:
    cfg = EngineConfig.from_env()
    if args.no_vlm:
        cfg.enable_vlm = False
    elif args.vlm:
        cfg.enable_vlm = True
    pipeline = Pipeline(cfg)

    try:
        result = pipeline.analyze(
            path=args.image,
            user_question=args.question,
            type_override=args.type,
            progress=_progress,
        )
    except LvbError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        if exc.detail:
            print(f"  detail: {exc.detail}", file=sys.stderr)
        return 2

    doc = result.document
    body = exporter.render(doc, args.mode)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
    else:
        sys.stdout.write(body)

    if args.json:
        json_path = Path(args.json)
        json_path.write_text(
            doc.model_dump_json(indent=2), encoding="utf-8"
        )
        print(f"wrote {json_path}", file=sys.stderr)

    if args.timings:
        print("\nTimings (ms):", file=sys.stderr)
        for t in doc.timings:
            detail = f" — {t.detail}" if t.detail else ""
            print(f"  {t.stage:<16} {t.ms:8.1f}{detail}", file=sys.stderr)
        print(f"  {'total':<16} {doc.total_ms():8.1f}", file=sys.stderr)
        print(f"  tokens(est.)     {exporter.token_estimate(body):8d}", file=sys.stderr)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    images = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
    )
    if not images:
        print(f"no images in {folder}", file=sys.stderr)
        return 1
    pipeline = Pipeline(EngineConfig.from_env())
    pipeline.warm()
    rows = []
    for img in images:
        try:
            result = pipeline.analyze(path=img)
        except LvbError as exc:
            print(f"{img.name}: {exc.code} {exc.message}", file=sys.stderr)
            continue
        doc = result.document
        texts = len([r for r in doc.regions if r.kind == "text"])
        rows.append(
            {
                "image": img.name,
                "types": ",".join(doc.image_types),
                "text_regions": texts,
                "tables": len(doc.tables),
                "relationships": len(doc.relationships),
                "uncertainties": len(doc.uncertainties),
                "ms": doc.total_ms(),
            }
        )
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in rows[0]))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in rows[0]))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = EngineConfig.from_env()
    print("Local Vision Bridge — environment check\n")
    ok = True

    print(f"engine config: ocr={cfg.ocr_backend} vlm={cfg.enable_vlm}")
    try:
        pipeline = Pipeline(cfg)
        pipeline.warm()
        print(f"OCR backend: ready ({pipeline.backend.name})")
    except LvbError as exc:
        ok = False
        print(f"OCR backend: FAILED — {exc.code} {exc.message}")

    from lvb.pipeline.mirage.runtime import get_mirage, package_available

    if not package_available():
        print("mirage vision: not installed (uv pip install cactus-compute)")
    elif not cfg.enable_mirage_vision and cfg.ocr_backend != "mirage":
        print("mirage vision: installed, disabled (LVB_MIRAGE_VISION=0)")
    else:
        try:
            get_mirage()
            print(
                "mirage vision: ready "
                f"(scene={'on' if cfg.enable_mirage_vision else 'off'}, "
                f"figures={'on' if cfg.enable_figures else 'off'})"
            )
        except LvbError as exc:
            print(f"mirage vision: FAILED — {exc.code} {exc.message}")

    from lvb.pipeline.vlm.ollama import OllamaVlm

    vlm = OllamaVlm(cfg)
    if vlm.model_present():
        print(f"vision model: `{cfg.vlm_model}` available via Ollama "
              f"({'enabled' if cfg.enable_vlm else 'disabled in this run'})")
    else:
        print(f"vision model: `{cfg.vlm_model}` not found at {cfg.vlm_base_url}")

    import shutil

    tess = shutil.which("tesseract")
    print(f"tesseract fallback: {tess or 'not installed'}")
    print("\nAll core stages are local. No image leaves this machine.")
    return 0 if ok else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from lvb.service import create_app

    app = create_app()
    print(f"Local Vision Bridge API on http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lvb", description="Local Vision Bridge")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("process", help="analyse one image and print Markdown")
    p.add_argument("image")
    p.add_argument("-o", "--output", help="write Markdown to this path")
    p.add_argument("--mode", choices=exporter.MODES, default=exporter.MODE_DETAILED)
    p.add_argument("--question", help="the question you plan to ask an AI")
    p.add_argument("--type", help="override the detected image type")
    p.add_argument("--vlm", action="store_true", help="force the local page reader on")
    p.add_argument("--no-vlm", action="store_true",
                   help="skip the local page reader (text and geometry only)")
    p.add_argument("--json", help="also write the full IR as JSON")
    p.add_argument("--timings", action="store_true")
    p.set_defaults(func=cmd_process)

    b = sub.add_parser("bench", help="run every image in a folder")
    b.add_argument("folder")
    b.add_argument("--json")
    b.set_defaults(func=cmd_bench)

    d = sub.add_parser("doctor", help="check OCR/model availability")
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("serve", help="run the local HTTP API")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--log-level", default="warning")
    s.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
