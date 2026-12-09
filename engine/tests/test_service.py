"""End-to-end smoke test for the local service.

Runs the real pipeline, so it takes a few seconds. It is the test that would
have caught every wiring mistake between the API, the runner and the exporter.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lens.config import EngineConfig
from lens.service import create_app

SAMPLES = Path(__file__).resolve().parents[2] / "samples" / "input"


@pytest.fixture(scope="module")
def client():
    # No page reader: this test checks API wiring, not model quality, and it
    # should not depend on a model being installed or on a 5-second call.
    with TestClient(create_app(EngineConfig(enable_vlm=False))) as c:
        yield c


def _wait(client: TestClient, job_id: str, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in {"done", "failed", "cancelled"}:
            return body
        time.sleep(0.15)
    raise AssertionError("job did not finish in time")


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["ocr_backend"]
    assert next(s["id"] for s in body["stages"]) == "loading"
    assert "reading" in [s["id"] for s in body["stages"]]
    # The fixture runs without a page reader, so health must say so rather than
    # letting the UI claim a reader it will not use.
    assert body["vlm_available"] is False
    assert body["vlm_model"] is None


def test_config(client):
    body = client.get("/api/config").json()
    assert set(body["modes"]) == {"detailed", "concise", "text_only"}
    assert body["max_upload_mb"] == 40


def test_full_round_trip(client):
    image = SAMPLES / "worksheet_science.png"
    up = client.post(
        "/api/images",
        files={"file": (image.name, image.read_bytes(), "image/png")},
    )
    assert up.status_code == 200, up.text
    info = up.json()
    assert info["width"] > 0 and info["height"] > 0

    job = client.post(
        "/api/jobs",
        json={"image_id": info["image_id"], "question": "What are the values?"},
    )
    assert job.status_code == 202, job.text
    job_id = job.json()["job_id"]

    status = _wait(client, job_id)
    assert status["status"] == "done", status
    assert status["progress"] == 1.0

    result = client.get(f"/api/jobs/{job_id}/result").json()
    assert result["document"]["image_types"], "classification is empty"
    assert result["outputs"]["detailed"].startswith("# Image context")
    assert "Week" in result["outputs"]["detailed"]
    assert result["token_estimate"] > 0
    assert all(t["ms"] >= 0 for t in result["timings"])


def test_paste_upload(client):
    image = SAMPLES / "diagram_plant_cell.png"
    data_url = "data:image/png;base64," + base64.b64encode(
        image.read_bytes()
    ).decode()
    up = client.post("/api/images/paste", json={"data_url": data_url})
    assert up.status_code == 200, up.text
    assert up.json()["width"] > 0


def test_preview_is_an_image(client):
    image = SAMPLES / "chart_temperature.png"
    up = client.post(
        "/api/images",
        files={"file": (image.name, image.read_bytes(), "image/png")},
    ).json()
    preview = client.get(up["preview_url"])
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "image/png"
    assert preview.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_rotate_swaps_dimensions_and_keeps_pixels_local(client):
    image = SAMPLES / "chart_temperature.png"
    info = client.post(
        "/api/images",
        files={"file": (image.name, image.read_bytes(), "image/png")},
    ).json()
    rotated = client.post(f"/api/images/{info['image_id']}/rotate")
    assert rotated.status_code == 200, rotated.text
    body = rotated.json()
    assert (body["width"], body["height"]) == (info["height"], info["width"])
    assert body["image_id"] != info["image_id"]
    preview = client.get(f"{body['preview_url']}?token=none")
    assert preview.status_code == 200


def test_rejects_bad_upload(client):
    bad = client.post(
        "/api/images",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad.status_code in {400, 415}


def test_rejects_unknown_image(client):
    response = client.post("/api/jobs", json={"image_id": "does-not-exist"})
    assert response.status_code == 404


def test_samples_are_listed_and_served(client):
    listed = client.get("/api/samples").json()["samples"]
    assert any(s["name"] == "diagram_plant_cell.png" for s in listed)
    served = client.get("/api/samples/diagram_plant_cell.png")
    assert served.status_code == 200
    assert served.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get("/api/samples/..%2F..%2FREADME.md").status_code == 404


def test_token_is_required_when_configured(monkeypatch):
    monkeypatch.setenv("LENS_API_TOKEN", "secret-token")
    with TestClient(create_app()) as guarded:
        assert guarded.get("/api/health").status_code == 401
        ok = guarded.get("/api/health", headers={"X-Lens-Token": "secret-token"})
        assert ok.status_code == 200
        # <img> tags cannot send headers, so a query token is accepted too.
        query = guarded.get("/api/health?token=secret-token")
        assert query.status_code == 200


def test_clear_session(client):
    image = SAMPLES / "diagram_plant_cell.png"
    client.post(
        "/api/images",
        files={"file": (image.name, image.read_bytes(), "image/png")},
    )
    cleared = client.delete("/api/session")
    assert cleared.status_code == 200
    assert client.get("/api/health").json()["images"] == 0
