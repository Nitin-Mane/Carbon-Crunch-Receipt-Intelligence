import json
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.jobs import JobRegistry


def image_bytes(label: str = "CARBON SHOP TOTAL 12.50") -> bytes:
    image = np.full((260, 900, 3), 255, dtype=np.uint8)
    cv2.putText(image, label, (30, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


def client(tmp_path) -> TestClient:
    settings = Settings(
        data_file=tmp_path / "receipts.json",
        artifact_dir=tmp_path / "artifacts",
        max_upload_mb=1,
        max_bulk_files=5,
    )
    return TestClient(create_app(settings))


def _wait_for_completion(api: TestClient, job_id: str, timeout: float = 20.0) -> dict:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        snapshot = api.get(f"/api/v1/jobs/{job_id}").json()
        if snapshot["status"] == "completed":
            return snapshot
        time.sleep(0.05)
    raise AssertionError("Job did not complete in time")


def test_registry_emits_monotonically_increasing_sequence_events() -> None:
    registry = JobRegistry()
    job = registry.create(total_files=1)
    registry.emit(job.id, "file_validated", "validating", progress=0.1)
    registry.emit(job.id, "ocr_completed", "ocr done", progress=0.5)
    registry.complete(job.id)

    events = registry.events_after(job.id, -1)
    sequences = [event.sequence for event in events]
    assert sequences == sorted(sequences)
    assert sequences == list(range(len(events)))
    assert events[0].stage == "job_created"
    assert events[-1].stage == "job_completed"


def test_single_file_job_runs_real_stages_to_completion(tmp_path) -> None:
    api = client(tmp_path)
    response = api.post("/api/v1/jobs", files={"files": ("receipt.png", image_bytes(), "image/png")})
    assert response.status_code == 200
    job_id = response.json()["id"]

    snapshot = _wait_for_completion(api, job_id)
    assert snapshot["completed_files"] == 1
    assert snapshot["failed_files"] == 0
    assert len(snapshot["receipt_ids"]) == 1

    stages = [event["stage"] for event in snapshot["events"]]
    assert stages[0] == "job_created"
    assert stages[-1] == "job_completed"
    assert "image_preprocessed" in stages
    assert "ocr_completed" in stages
    assert "fields_extracted" in stages
    assert "json_persisted" in stages


def test_bulk_job_preserves_partial_success(tmp_path) -> None:
    api = client(tmp_path)
    response = api.post(
        "/api/v1/jobs",
        files=[
            ("files", ("good.png", image_bytes("ALPHA TOTAL 10.00"), "image/png")),
            ("files", ("bad.txt", b"not an image", "text/plain")),
        ],
    )
    assert response.status_code == 200
    job_id = response.json()["id"]

    snapshot = _wait_for_completion(api, job_id)
    assert snapshot["completed_files"] == 1
    assert snapshot["failed_files"] == 1
    assert len(snapshot["errors"]) == 1


def test_job_events_endpoint_streams_events_and_ends_at_completion(tmp_path) -> None:
    api = client(tmp_path)
    job_id = api.post(
        "/api/v1/jobs", files={"files": ("receipt.png", image_bytes(), "image/png")}
    ).json()["id"]

    with api.stream("GET", f"/api/v1/jobs/{job_id}/events") as response:
        assert response.status_code == 200
        stages = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: "))
                stages.append(payload["stage"])
                if payload["stage"] == "job_completed":
                    break

    assert stages[0] == "job_created"
    assert stages[-1] == "job_completed"


def test_unknown_job_id_returns_404(tmp_path) -> None:
    api = client(tmp_path)
    assert api.get("/api/v1/jobs/does-not-exist").status_code == 404
