import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.dependencies import Services
from app.domain.models import JobSnapshot, ReceiptRecord
from app.repositories.receipts import MongoReceiptRepository


router = APIRouter(prefix="/api/v1")
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff", "image/bmp"}
SSE_POLL_SECONDS = 0.15
TERMINAL_STAGES = {"job_completed"}


def services(request: Request) -> Services:
    return request.app.state.services


async def read_upload(file: UploadFile, service: Services) -> tuple[bytes, str]:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, "Upload a JPEG, PNG, WebP, TIFF, or BMP receipt image.")
    content = await file.read(service.settings.max_upload_mb * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(400, "The uploaded image is empty.")
    if len(content) > service.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Each image must be {service.settings.max_upload_mb} MB or smaller.")
    return content, Path(file.filename or "receipt-image").name


def _parse_receipt_ids(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    ids = [value.strip() for value in raw.split(",") if value.strip()]
    return ids or None


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    service = services(request)
    return {
        "status": "healthy",
        "service": "Carbon Crunch Receipt Intelligence",
        "ocr_engine": "tesseract",
        "deep_ocr_engine": "finetuned_vietocr" if service.deep_ocr_available else "unavailable",
        "crf_field_labeling": "available" if service.crf_available else "degraded",
        "persistence": "mongodb" if isinstance(service.repository, MongoReceiptRepository) else "local_json",
    }


@router.post("/receipts/extract", response_model=ReceiptRecord)
async def extract_receipt(request: Request, file: UploadFile) -> ReceiptRecord:
    service = services(request)
    content, filename = await read_upload(file, service)
    try:
        return await run_in_threadpool(service.processor.process, content, filename)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/receipts/extract-bulk")
async def extract_bulk(request: Request, files: list[UploadFile]) -> dict:
    service = services(request)
    if not files:
        raise HTTPException(400, "Select at least one receipt image.")
    if len(files) > service.settings.max_bulk_files:
        raise HTTPException(400, f"Bulk uploads are limited to {service.settings.max_bulk_files} files.")

    results, errors = [], []
    for file in files:
        try:
            content, filename = await read_upload(file, service)
            record = await run_in_threadpool(service.processor.process, content, filename)
            results.append(record.model_dump(mode="json"))
        except (HTTPException, ValueError, RuntimeError) as exc:
            errors.append(
                {
                    "source_file": Path(file.filename or "unknown").name,
                    "error": exc.detail if isinstance(exc, HTTPException) else str(exc),
                }
            )
    return {"succeeded": len(results), "failed": len(errors), "results": results, "errors": errors}


@router.post("/jobs", response_model=JobSnapshot)
async def create_job(request: Request, files: list[UploadFile]) -> JobSnapshot:
    """Submit one or many receipt images as a background processing job with
    live progress, for the animated single/bulk upload workflow. Unlike
    `/receipts/extract(-bulk)`, this returns immediately with a running job
    snapshot; poll `GET /jobs/{id}` or stream `GET /jobs/{id}/events`."""
    service = services(request)
    if not files:
        raise HTTPException(400, "Select at least one receipt image.")
    if len(files) > service.settings.max_bulk_files:
        raise HTTPException(400, f"Bulk uploads are limited to {service.settings.max_bulk_files} files.")

    uploads: list[tuple[bytes, str]] = []
    pre_validation_errors: list[tuple[str, str]] = []
    for file in files:
        filename = Path(file.filename or "unknown").name
        try:
            content, filename = await read_upload(file, service)
            uploads.append((content, filename))
        except HTTPException as exc:
            pre_validation_errors.append((filename, str(exc.detail)))

    return await run_in_threadpool(service.job_service.submit, uploads, pre_validation_errors)


@router.get("/jobs/{job_id}", response_model=JobSnapshot)
def get_job(request: Request, job_id: str) -> JobSnapshot:
    snapshot = services(request).jobs.snapshot(job_id)
    if snapshot is None:
        raise HTTPException(404, "Unknown job.")
    return snapshot


@router.get("/jobs/{job_id}/events")
async def stream_job_events(request: Request, job_id: str, after: int = -1) -> StreamingResponse:
    service = services(request)
    if service.jobs.snapshot(job_id) is None:
        raise HTTPException(404, "Unknown job.")

    async def event_stream():
        last_sequence = after
        while True:
            if await request.is_disconnected():
                return
            events = service.jobs.events_after(job_id, last_sequence)
            for event in events:
                last_sequence = event.sequence
                payload = event.model_dump(mode="json")
                yield f"id: {event.sequence}\ndata: {json.dumps(payload)}\n\n"
                if event.stage in TERMINAL_STAGES:
                    return
            await asyncio.sleep(SSE_POLL_SECONDS)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/receipts", response_model=list[ReceiptRecord])
def list_receipts(request: Request, receipt_ids: str | None = None) -> list[ReceiptRecord]:
    service = services(request)
    ids = _parse_receipt_ids(receipt_ids)
    return service.repository.list_by_ids(ids) if ids else service.repository.list()


@router.get("/receipts/{receipt_id}/image/{variant}")
def receipt_image(request: Request, receipt_id: str, variant: str) -> Response:
    if variant not in {"original", "processed"}:
        raise HTTPException(404, "Unknown image variant.")
    record = services(request).repository.get(receipt_id)
    if record is None:
        raise HTTPException(404, "Unknown receipt.")
    image_path = record.images.original if variant == "original" else record.images.processed
    if not image_path or not Path(image_path).exists():
        raise HTTPException(404, "Image not available for this receipt.")
    return Response(Path(image_path).read_bytes(), media_type="image/png")


@router.get("/analytics/summary")
def analytics_summary(request: Request, receipt_ids: str | None = None) -> dict:
    service = services(request)
    ids = _parse_receipt_ids(receipt_ids)
    records = service.repository.list_by_ids(ids) if ids else service.repository.list()
    return service.analytics.summary(records)


@router.get("/exports/{format_name}")
def export_receipts(request: Request, format_name: str, receipt_ids: str | None = None) -> Response:
    service = services(request)
    ids = _parse_receipt_ids(receipt_ids)
    records = service.repository.list_by_ids(ids) if ids else service.repository.list()
    try:
        content, media_type, filename = service.exports.render(format_name, records)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
