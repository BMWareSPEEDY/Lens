"""Pipeline orchestration.

`Pipeline.analyze()` is the only entry point. Stages are explicit so the UI can
report progress and the caller can cancel between them. Nothing here touches the
network unless the vision model is enabled.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from lens import __version__
from lens.config import EngineConfig
from lens.errors import CancelledError, LensError
from lens.ir import IR_VERSION, Document, EngineInfo, Region
from lens.pipeline.charts.chart_extractor import extract_chart
from lens.pipeline.classification.classifier import classify
from lens.pipeline.diagrams.diagram_extractor import extract_diagram
from lens.pipeline.diagrams.figures import extract_figures
from lens.pipeline.export import markdown as exporter
from lens.pipeline.image_io.loader import ImagePayload, load_image
from lens.pipeline.mirage.vision import MirageVision
from lens.pipeline.ocr.base import OcrBackend, OcrLine
from lens.pipeline.ocr.layout import group_lines
from lens.pipeline.relationships.relations import reconstruct
from lens.pipeline.tables.table_extractor import extract_table
from lens.pipeline.validation.validator import validate
from lens.pipeline.vlm.ollama import OllamaVlm

STAGES = (
    "loading",
    "preprocessing",
    "extracting_text",
    "analysing_layout",
    "reconstructing",
    "reading",
    "generating",
    "ready",
)

STAGE_LABELS = {
    "loading": "Loading image",
    "preprocessing": "Preprocessing",
    "extracting_text": "Extracting text",
    "analysing_layout": "Analysing layout",
    "reconstructing": "Reconstructing visual structure",
    "reading": "Reading the page",
    "generating": "Generating AI-ready context",
    "ready": "Ready for review",
}

ProgressFn = Callable[[str, str, str], None]  # stage, status, message
CancelFn = Callable[[], bool]


@dataclass
class AnalysisResult:
    document: Document
    payload: ImagePayload
    outputs: dict[str, dict]


def _resolve_ocr_backend(cfg: EngineConfig) -> str:
    """Pick the best available text reader for this machine.

    Text extraction is what users read first, so "auto" prefers the most
    accurate local reader that is actually present: Apple Vision on macOS,
    then Mirage's tiled reader, then RapidOCR. Mirage still does scene and
    figure understanding on every platform; this only decides who reads text.
    """
    if cfg.ocr_backend != "auto":
        return cfg.ocr_backend

    import sys

    from lens.pipeline.mirage.runtime import package_available

    if sys.platform == "darwin":
        return "apple_vision"
    if package_available():
        return "mirage"
    return "rapidocr"


def _make_backend(cfg: EngineConfig) -> OcrBackend:
    choice = _resolve_ocr_backend(cfg)
    if choice == "mirage":
        from lens.pipeline.mirage.ocr import MirageOcrBackend

        return MirageOcrBackend(
            min_confidence=cfg.ocr_min_confidence,
            tile_px=cfg.mirage_tile_px,
            overlap_px=cfg.mirage_tile_overlap_px,
            max_tiles=cfg.mirage_max_tiles,
            language=cfg.mirage_language,
        )
    if choice == "apple_vision":
        from lens.pipeline.ocr.apple_vision_backend import AppleVisionBackend

        return AppleVisionBackend(min_confidence=cfg.ocr_min_confidence)
    if choice == "tesseract":
        from lens.pipeline.ocr.tesseract_backend import TesseractBackend

        return TesseractBackend(min_confidence=cfg.ocr_min_confidence)
    from lens.pipeline.ocr.rapidocr_backend import RapidOcrBackend

    return RapidOcrBackend(
        min_confidence=cfg.ocr_min_confidence,
        use_angle_cls=cfg.ocr_use_angle_cls,
    )


class Pipeline:
    def __init__(self, cfg: EngineConfig | None = None):
        self.cfg = cfg or EngineConfig.from_env()
        self._backend: OcrBackend | None = None

    @property
    def backend(self) -> OcrBackend:
        if self._backend is None:
            self._backend = _make_backend(self.cfg)
        return self._backend

    def warm(self) -> None:
        self.backend.warm()

    def analyze(
        self,
        *,
        data: bytes | None = None,
        path: str | Path | None = None,
        filename: str | None = None,
        user_question: str | None = None,
        type_override: str | None = None,
        progress: ProgressFn | None = None,
        should_cancel: CancelFn | None = None,
    ) -> AnalysisResult:
        def emit(stage: str, status: str, message: str = "") -> None:
            if progress:
                progress(stage, status, message or STAGE_LABELS.get(stage, stage))

        def check_cancel() -> None:
            if should_cancel and should_cancel():
                raise CancelledError()

        t0 = time.perf_counter()
        emit("loading", "started")
        payload = load_image(
            data=data, path=path, filename=filename, limits=self.cfg.limits
        )
        emit("loading", "done", f"{payload.meta.width}x{payload.meta.height}")
        check_cancel()

        doc = Document(
            session_id=uuid.uuid4().hex[:12],
            image=payload.meta,
            engine=EngineInfo(
                version=__version__,
                ir_version=IR_VERSION,
                ocr_backend=self.cfg.ocr_backend,
            ),
            user_question=(user_question or "").strip() or None,
        )
        doc.timing("loading", (time.perf_counter() - t0) * 1000)

        # ---- OCR ------------------------------------------------------
        emit("extracting_text", "started")
        t = time.perf_counter()
        try:
            lines: list[OcrLine] = self.backend.recognize(payload.work)
        except LensError as exc:
            emit("extracting_text", "failed", exc.message)
            raise
        doc.timing("extracting_text", (time.perf_counter() - t) * 1000,
                   f"{len(lines)} lines")
        if payload.extras.get("deskew_degrees"):
            doc.warnings.append(
                f"Image was rotated {payload.extras['deskew_degrees']}° to level the text."
            )

        # ---- layout + regions ----------------------------------------
        emit("preprocessing", "done", "working copy ready")
        emit("analysing_layout", "started")
        t = time.perf_counter()
        layout = group_lines(lines, width_px=payload.work.width,
                             height_px=payload.work.height)
        for idx, line in enumerate(layout.lines):
            doc.regions.append(
                Region(
                    id=f"ln_{idx + 1}",
                    kind="text",
                    bbox=line.bbox,
                    text=line.text,
                    confidence=round(line.score, 3),
                    source="ocr",
                    attributes={
                        "reading_order": idx,
                        "px_height": round(line.height_px, 1),
                    },
                )
            )
        doc.timing("analysing_layout", (time.perf_counter() - t) * 1000,
                   f"{len(layout.blocks)} blocks")
        check_cancel()

        # ---- classification ------------------------------------------
        t = time.perf_counter()
        cls = classify(payload.work, layout.lines, doc.regions)
        doc.image_types = [type_override] if type_override else cls.image_types
        doc.type_confidence = round(cls.confidence, 3)
        doc.type_reasons = cls.reasons
        doc.features = cls.features
        doc.timing("classify", (time.perf_counter() - t) * 1000,
                   ", ".join(doc.image_types))
        emit("analysing_layout", "done", ", ".join(doc.image_types))
        check_cancel()

        # ---- specialised extraction ----------------------------------
        emit("reconstructing", "started")
        t = time.perf_counter()

        if self.cfg.enable_tables:
            table = extract_table(payload.work, doc.regions, doc.image_types)
            if table:
                doc.tables.append(table)
                for note in table.uncertainties:
                    doc.add_uncertainty(note, severity="medium")

        if self.cfg.enable_charts:
            chart = extract_chart(payload.work, doc.regions, types=doc.image_types)
            if chart:
                doc.chart = chart.chart
                doc.regions.extend(chart.extra_regions)
                for note in chart.uncertainties:
                    doc.add_uncertainty(note, severity="low")

        text_inside: list[tuple[str, str]] = []
        if self.cfg.enable_diagrams:
            diagram = extract_diagram(payload.work, doc.regions, types=doc.image_types)
            doc.regions.extend(diagram.objects)
            # Only keep connectors that were actually useful as evidence; the
            # rest would clutter the region list without informing anything.
            doc.regions.extend(diagram.connectors)
            text_inside = diagram.text_inside
            for note in diagram.uncertainties:
                doc.add_uncertainty(note, severity="low")
            if diagram.false_text:
                doc.regions = [r for r in doc.regions if r.id not in set(diagram.false_text)]

        doc.timing("structure", (time.perf_counter() - t) * 1000,
                   f"{len(doc.tables)} table(s)")
        check_cancel()

        # ---- Mirage scene understanding ------------------------------
        mirage_engine = None
        if self.cfg.enable_mirage_vision or self.cfg.enable_figures:
            try:
                from lens.pipeline.mirage.runtime import get_mirage

                mirage_engine = get_mirage()
            except Exception as exc:  # noqa: BLE001 - optional stage
                doc.warnings.append(f"Mirage vision stage unavailable: {exc}")

        if self.cfg.enable_mirage_vision and mirage_engine is not None:
            emit("reconstructing", "started", "Describing the scene")
            t = time.perf_counter()
            try:
                doc.scene = MirageVision(engine=mirage_engine).describe(payload.work)
            except Exception as exc:  # noqa: BLE001 - optional stage, never fatal
                doc.warnings.append(f"Scene description failed: {exc}")
            doc.timing("scene", (time.perf_counter() - t) * 1000,
                       f"{len(doc.scene.objects) if doc.scene else 0} objects")
            if doc.scene and (doc.scene.summary or doc.scene.objects):
                doc.engine.vision_model = doc.scene.model
                doc.engine.deterministic_only = False
            check_cancel()

        # ---- drawn figures with attached markers ---------------------
        if self.cfg.enable_figures and self.cfg.enable_diagrams:
            t = time.perf_counter()
            try:
                figures, figure_notes = extract_figures(
                    payload.work, engine=mirage_engine
                )
            except Exception as exc:  # noqa: BLE001 - optional stage
                figures, figure_notes = [], []
                doc.warnings.append(f"Figure analysis failed: {exc}")
            doc.figures = figures
            for note in figure_notes:
                doc.add_uncertainty(note, severity="low")
            doc.timing("figures", (time.perf_counter() - t) * 1000,
                       f"{len(figures)} figure(s)")

        # ---- relationships -------------------------------------------
        if self.cfg.enable_relationships:
            t = time.perf_counter()
            rels, uncer = reconstruct(doc.regions, types=doc.image_types,
                                      text_inside=text_inside)
            doc.relationships = rels
            doc.uncertainties.extend(uncer)
            doc.timing("relationships", (time.perf_counter() - t) * 1000,
                       f"{len(rels)} relationship(s)")

        # ---- optional local VLM --------------------------------------
        if self.cfg.enable_vlm:
            vlm = OllamaVlm(self.cfg)
            if not vlm.model_present():
                # Worth saying once, and worth naming the command that fixes it:
                # "enabled but did not answer" reads like a bug when the model
                # was never installed.
                doc.warnings.append(
                    f"page reader not available: `{self.cfg.vlm_model}` was not "
                    f"found at {self.cfg.vlm_base_url}"
                )
                doc.add_uncertainty(
                    "No local page reader is installed, so this result is text and "
                    f"geometry only. Install one with `ollama pull {self.cfg.vlm_model}`.",
                    severity="low",
                )
            else:
                emit("reading", "started", "Reading the page")
                t = time.perf_counter()
                try:
                    reading, error = vlm.read_page(payload.work)
                except Exception as exc:  # noqa: BLE001 - optional stage, never fatal
                    reading, error = None, f"page reader failed: {exc}"
                doc.timing("reading", (time.perf_counter() - t) * 1000)
                if error or reading is None:
                    doc.warnings.append(error or "page reader returned nothing")
                    doc.add_uncertainty(
                        "The local page reader did not answer, so this result is "
                        "text and geometry only.",
                        severity="low",
                    )
                else:
                    doc.reading = reading
                    doc.engine.vlm_used = True
                    doc.engine.vlm_model = reading.model
                    doc.engine.deterministic_only = False
                    doc.overview = reading.summary
                    doc.overview_source = "vlm"
                    if reading.unclear:
                        doc.add_uncertainty(
                            "The page reader could not read these confidently: "
                            + "; ".join(reading.unclear) + ".",
                            severity="medium",
                        )
            check_cancel()

        # ---- validate + render ---------------------------------------
        emit("generating", "started")
        t = time.perf_counter()
        for issue in validate(doc):
            doc.warnings.append(f"validation: {issue}")
        outputs = exporter.render_all(doc)
        doc.timing("generate", (time.perf_counter() - t) * 1000)
        emit("generating", "done")
        emit("ready", "done", f"{doc.total_ms():.0f} ms total")
        return AnalysisResult(document=doc, payload=payload, outputs=outputs)


def analyze_file(path: str | Path, **kwargs) -> AnalysisResult:
    return Pipeline(kwargs.pop("cfg", None)).analyze(path=path, **kwargs)
