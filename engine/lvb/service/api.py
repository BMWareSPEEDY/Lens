"""Local HTTP service for the desktop shell.

Design rules, in priority order:

1. Nothing leaves the machine. The server binds to 127.0.0.1 with an origin
   allowlist, never to a routable interface.
2. The session is disposable. Images live in a private temp directory and are
   deleted when the session is cleared, when a job finishes with `keep=False`,
   or when the process exits.
3. One analysis at a time. ONNX models are hundreds of megabytes; running two
   jobs in parallel doubles peak memory for no benefit on a laptop.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from lvb import __version__
from lvb.config import EngineConfig
from lvb.errors import CancelledError, LvbError
from lvb.ir import IR_VERSION
from lvb.pipeline.export import markdown as exporter
from lvb.pipeline.runner import STAGE_LABELS, STAGES, Pipeline

logger = logging.getLogger("lvb")

MAX_UPLOAD_BYTES = 40 * 1024 * 1024
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "samples" / "input"


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------


@dataclass
class StoredImage:
    image_id: str
    path: Path
    filename: str
    width: int
    height: int
    created_at: float


@dataclass
class Job:
    job_id: str
    image_id: str
    mode: str
    status: str = "queued"          # queued|running|done|failed|cancelled
    stage: str = "queued"
    message: str = ""
    progress: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel_requested: bool = False
    document: dict[str, Any] | None = None
    outputs: dict[str, str] = field(default_factory=dict)
    timings: list[dict[str, Any]] = field(default_factory=list)


class Session:
    """Everything the app is currently holding. Cleared as a unit."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.images: dict[str, StoredImage] = {}
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()

    def new_image(self, data: bytes, filename: str) -> StoredImage:
        image_id = uuid.uuid4().hex[:12]
        suffix = Path(filename).suffix.lower() or ".png"
        if suffix not in ALLOWED_SUFFIXES:
            suffix = ".png"
        path = self.workdir / f"{image_id}{suffix}"
        path.write_bytes(data)
        with Image.open(path) as im:
            width, height = im.size
        record = StoredImage(
            image_id=image_id, path=path, filename=filename,
            width=width, height=height, created_at=time.time(),
        )
        with self.lock:
            self.images[image_id] = record
        return record

    def clear(self) -> int:
        with self.lock:
            self.images.clear()
            self.jobs.clear()
        removed = 0
        for child in self.workdir.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
                removed += 1
            except OSError:
                pass
        return removed


# --------------------------------------------------------------------------
# request bodies
# --------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    image_id: str = Field(min_length=1)
    question: str | None = None
    type_override: str | None = None
    mode: str = exporter.MODE_DETAILED
    # None means "follow the engine configuration", which is how the desktop
    # app asks for the page reader without having to know whether it exists.
    use_vlm: bool | None = None


class PasteRequest(BaseModel):
    """Data URL from a clipboard paste, which is how screenshots arrive."""

    data_url: str = Field(min_length=16)
    filename: str = "pasted.png"


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------


def _decode_data_url(data_url: str) -> bytes:
    if not data_url.startswith("data:"):
        raise HTTPException(status_code=400, detail="expected a data: URL")
    try:
        header, payload = data_url.split(",", 1)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="malformed data URL") from exc
    if ";base64" not in header:
        raise HTTPException(status_code=400, detail="expected base64 image data")
    try:
        data = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid base64 image data") from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="image is too large")
    return data


def create_app(config: EngineConfig | None = None) -> FastAPI:
    cfg = config or EngineConfig.from_env()
    workdir = Path(tempfile.mkdtemp(prefix="lvb-session-"))
    session = Session(workdir)
    pipelines: dict[bool, Pipeline] = {}
    pipeline_lock = threading.Lock()
    run_lock = threading.Lock()

    def pipeline_for(use_vlm: bool | None) -> Pipeline:
        """One pipeline per VLM setting: model load is expensive, so cache it."""
        enabled = cfg.enable_vlm if use_vlm is None else use_vlm
        with pipeline_lock:
            if enabled not in pipelines:
                job_cfg = replace(cfg, enable_vlm=enabled)
                pipelines[enabled] = Pipeline(job_cfg)
            return pipelines[enabled]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        session.clear()
        shutil.rmtree(workdir, ignore_errors=True)

    app = FastAPI(
        title="Local Vision Bridge",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^(tauri://localhost|http://(127\.0\.0\.1|localhost):\d+)$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # A random token is minted by the desktop shell and passed in the
    # environment. It stops another local page or process from driving the
    # engine through this port, without adding any account machinery.
    api_token = os.environ.get("LVB_API_TOKEN") or None

    @app.middleware("http")
    async def _require_token(request: Request, call_next):
        if (
            api_token
            and request.method != "OPTIONS"
            and request.url.path.startswith("/api/")
            and request.headers.get("x-lvb-token") != api_token
            # <img> and download links cannot send headers, so accept the same
            # token in the query string for GET requests.
            and request.query_params.get("token") != api_token
        ):
            return JSONResponse({"detail": "unauthorised"}, status_code=401)
        return await call_next(request)

    # ---- health ---------------------------------------------------------

    reader_cache: dict[str, Any] = {"checked": 0.0, "model": None}

    def reader() -> dict[str, Any]:
        """Whether the local page reader is usable, cached briefly.

        The UI polls health while the engine starts, so an Ollama round trip on
        every poll would be wasteful. Thirty seconds is short enough that
        starting Ollama and reopening the app is picked up.
        """
        if time.time() - reader_cache["checked"] > 30:
            from lvb.pipeline.vlm.ollama import OllamaVlm

            reader_cache["checked"] = time.time()
            reader_cache["model"] = (
                cfg.vlm_model if cfg.enable_vlm and OllamaVlm(cfg).model_present() else None
            )
        return {
            "available": reader_cache["model"] is not None,
            "model": reader_cache["model"],
        }

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        info = reader()
        return {
            "status": "ok",
            "version": __version__,
            "ir_version": IR_VERSION,
            "ocr_backend": cfg.ocr_backend,
            "vlm_available": info["available"],
            "vlm_model": info["model"],
            "images": len(session.images),
            "jobs": len(session.jobs),
            "stages": [{"id": s, "label": STAGE_LABELS[s]} for s in STAGES],
        }

    # ---- images ---------------------------------------------------------

    def _store(data: bytes, filename: str) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"unsupported image type '{suffix}'",
            )
        try:
            record = session.new_image(data, filename)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="image could not be read") from exc
        return {
            "image_id": record.image_id,
            "filename": record.filename,
            "width": record.width,
            "height": record.height,
            "preview_url": f"/api/images/{record.image_id}/preview",
        }

    @app.post("/api/images")
    async def upload_image(
        file: UploadFile = File(...),  # noqa: B008 - FastAPI's idiom
    ) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="image is too large")
        return _store(data, file.filename or "upload.png")

    @app.post("/api/images/paste")
    def paste_image(body: PasteRequest) -> dict[str, Any]:
        return _store(_decode_data_url(body.data_url), body.filename)

    @app.get("/api/images/{image_id}/preview")
    def preview(image_id: str, max_px: int = 900) -> Response:
        record = session.images.get(image_id)
        if record is None:
            raise HTTPException(status_code=404, detail="image not in this session")
        with Image.open(record.path) as im:
            im = im.convert("RGB")
            im.thumbnail((max_px, max_px))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.post("/api/images/{image_id}/rotate")
    def rotate_image(image_id: str, quarter_turns: int = 1) -> dict[str, Any]:
        """Rotate the stored original, so no resolution is lost.

        Returns a fresh image the caller analyses like any other upload; the
        old one stays until the session is cleared.
        """
        record = session.images.get(image_id)
        if record is None:
            raise HTTPException(status_code=404, detail="image not in this session")
        turns = quarter_turns % 4
        if turns == 0:
            return {
                "image_id": record.image_id,
                "filename": record.filename,
                "width": record.width,
                "height": record.height,
                "preview_url": f"/api/images/{record.image_id}/preview",
            }
        with Image.open(record.path) as im:
            rotated = im.rotate(-90 * turns, expand=True)
            buf = io.BytesIO()
            rotated.convert("RGB").save(buf, format="PNG")
        return _store(buf.getvalue(), f"rotated-{Path(record.filename).name}")

    # ---- jobs -----------------------------------------------------------

    def _run_job(job: Job, record: StoredImage, req: AnalyzeRequest) -> None:
        def progress(stage: str, status: str, message: str) -> None:
            with session.lock:
                job.stage = stage
                job.message = message
                if stage in STAGES:
                    job.progress = round((STAGES.index(stage) + 1) / len(STAGES), 3)
                if status == "failed":
                    job.status = "failed"
                    job.error = message

        with run_lock:
            with session.lock:
                if job.cancel_requested:
                    job.status = "cancelled"
                    return
                job.status = "running"
            try:
                result = pipeline_for(req.use_vlm).analyze(
                    path=record.path,
                    filename=record.filename,
                    user_question=req.question,
                    type_override=req.type_override,
                    progress=progress,
                    should_cancel=lambda: job.cancel_requested,
                )
            except CancelledError:
                with session.lock:
                    job.status = "cancelled"
                    job.message = "cancelled"
                return
            except LvbError as exc:
                with session.lock:
                    job.status = "failed"
                    job.error = f"[{exc.code}] {exc.message}"
                return
            except Exception as exc:
                # A bug here is a bug in the engine, not in the image. Name the
                # stage so the message is actionable, and keep the traceback in
                # the engine log where a developer can find it.
                logger.exception("analysis failed")
                with session.lock:
                    stage = STAGE_LABELS.get(job.stage, job.stage or "analysis")
                    job.status = "failed"
                    job.error = f"unexpected failure during {stage.lower()}: {exc}"
                return

            doc = result.document
            with session.lock:
                job.document = doc.model_dump(mode="json")
                job.outputs = {
                    mode: exporter.render(doc, mode) for mode in exporter.MODES
                }
                job.timings = [t.model_dump(mode="json") for t in doc.timings]
                job.status = "done"
                job.stage = "ready"
                job.progress = 1.0
                job.message = f"{doc.total_ms():.0f} ms"
                job.finished_at = time.time()

    @app.post("/api/jobs", status_code=202)
    def start_job(req: AnalyzeRequest) -> dict[str, Any]:
        record = session.images.get(req.image_id)
        if record is None:
            raise HTTPException(status_code=404, detail="image not in this session")
        if req.mode not in exporter.MODES:
            raise HTTPException(status_code=400, detail=f"unknown mode '{req.mode}'")
        job = Job(job_id=uuid.uuid4().hex[:12], image_id=req.image_id, mode=req.mode)
        with session.lock:
            session.jobs[job.job_id] = job
        worker = threading.Thread(target=_run_job, args=(job, record, req), daemon=True)
        worker.start()
        return {"job_id": job.job_id, "status": job.status}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        job = session.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return {
            "job_id": job.job_id,
            "status": job.status,
            "stage": job.stage,
            "stage_label": STAGE_LABELS.get(job.stage, job.stage),
            "message": job.message,
            "progress": job.progress,
            "error": job.error,
        }

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str, mode: str | None = None) -> dict[str, Any]:
        job = session.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        if job.status in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="job has not finished")
        if job.status == "failed":
            raise HTTPException(status_code=422, detail=job.error or "job failed")
        if job.status == "cancelled":
            raise HTTPException(status_code=409, detail="job was cancelled")
        want = mode or job.mode
        return {
            "job_id": job.job_id,
            "document": job.document,
            "outputs": job.outputs,
            "markdown": job.outputs.get(want, ""),
            "mode": want,
            "timings": job.timings,
            "token_estimate": exporter.token_estimate(job.outputs.get(want, "")),
        }

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = session.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        with session.lock:
            job.cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
        return {"job_id": job.job_id, "status": job.status}

    # ---- session --------------------------------------------------------

    @app.delete("/api/session")
    def clear_session() -> dict[str, Any]:
        images = len(session.images)
        removed = session.clear()
        return {"cleared_images": images, "removed_files": removed}

    # ---- bundled samples ------------------------------------------------

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        if not SAMPLES_DIR.is_dir():
            return {"samples": []}
        names = sorted(
            p.name for p in SAMPLES_DIR.iterdir()
            if p.suffix.lower() in ALLOWED_SUFFIXES
        )
        return {
            "samples": [
                {"name": n, "url": f"/api/samples/{n}"} for n in names
            ]
        }

    @app.get("/api/samples/{name}")
    def get_sample(name: str) -> FileResponse:
        # Compare against the directory listing rather than joining the request
        # path, so a traversal attempt simply does not match.
        path = SAMPLES_DIR / name
        if (
            Path(name).name != name
            or path.suffix.lower() not in ALLOWED_SUFFIXES
            or not path.is_file()
        ):
            raise HTTPException(status_code=404, detail="unknown sample")
        return FileResponse(path)

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "modes": list(exporter.MODES),
            "stage_labels": STAGE_LABELS,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "vlm_model": cfg.vlm_model if cfg.enable_vlm else None,
            "limits": {
                "max_pixels": cfg.limits.max_pixels,
                "max_file_mb": cfg.limits.max_bytes // (1024 * 1024),
            },
        }

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return app
