import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def image_bytes(label: str = "CARBON SHOP TOTAL 12.50") -> bytes:
    image = np.full((260, 900, 3), 255, dtype=np.uint8)
    cv2.putText(image, label, (30, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


def client(tmp_path) -> TestClient:
    settings = Settings(data_file=tmp_path / "receipts.json", max_upload_mb=1, max_bulk_files=3)
    return TestClient(create_app(settings))


def test_health_reports_runtime_readiness(tmp_path) -> None:
    response = client(tmp_path).get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["ocr_engine"] == "tesseract"
    assert response.json()["persistence"] == "local_json"


def test_single_upload_validates_media_type_and_extracts_json(tmp_path) -> None:
    api = client(tmp_path)
    rejected = api.post(
        "/api/v1/receipts/extract", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    accepted = api.post(
        "/api/v1/receipts/extract", files={"file": ("receipt.png", image_bytes(), "image/png")}
    )

    assert rejected.status_code == 415
    assert accepted.status_code == 200
    payload = accepted.json()
    assert payload["source_file"] == "receipt.png"
    assert "confidence" in payload["store_name"]
    assert "quality" in payload


def test_bulk_upload_returns_partial_failure_without_losing_successes(tmp_path) -> None:
    response = client(tmp_path).post(
        "/api/v1/receipts/extract-bulk",
        files=[
            ("files", ("one.png", image_bytes("ALPHA TOTAL 10.00"), "image/png")),
            ("files", ("bad.txt", b"not an image", "text/plain")),
        ],
    )

    assert response.status_code == 200
    assert response.json()["succeeded"] == 1
    assert response.json()["failed"] == 1
    assert response.json()["errors"][0]["source_file"] == "bad.txt"


def test_receipts_analytics_and_all_export_formats_share_saved_records(tmp_path) -> None:
    api = client(tmp_path)
    api.post("/api/v1/receipts/extract", files={"file": ("receipt.png", image_bytes(), "image/png")})

    records = api.get("/api/v1/receipts")
    summary = api.get("/api/v1/analytics/summary")

    assert len(records.json()) == 1
    assert summary.json()["transactions"] == 1
    assert summary.json()["sustainability"]["methodology"] == "modeled_estimate"
    assert api.get("/api/v1/exports/json").headers["content-type"].startswith("application/json")
    assert api.get("/api/v1/exports/csv").headers["content-type"].startswith("text/csv")
    assert "spreadsheetml" in api.get("/api/v1/exports/xlsx").headers["content-type"]

