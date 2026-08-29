"""Bounded, thread-safe in-process job registry for the local MVP.

Not a distributed queue: jobs live in memory for the lifetime of the
backend process. That is an explicit, appropriate scope choice for a local
single-user application, not an oversight -- a Redis/Celery job queue would
be over-engineering for this deployment target.
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Callable

from app.domain.models import JobSnapshot, ProcessingEvent
from app.services.receipt_processor import ReceiptProcessor

EmitFn = Callable[..., None]


class JobRegistry:
    def __init__(self, max_retained_jobs: int = 20) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobSnapshot] = {}
        self._order: list[str] = []
        self.max_retained_jobs = max_retained_jobs

    def create(self, total_files: int) -> JobSnapshot:
        job_id = uuid.uuid4().hex[:16]
        snapshot = JobSnapshot(id=job_id, status="running", total_files=total_files)
        with self._lock:
            self._jobs[job_id] = snapshot
            self._order.append(job_id)
        self.emit(job_id, "job_created", f"Job created for {total_files} file(s)", progress=0.0)
        return snapshot

    def emit(
        self,
        job_id: str,
        stage: str,
        message: str,
        *,
        progress: float = 0.0,
        source_file: str | None = None,
        level: str = "info",
        details: dict | None = None,
    ) -> ProcessingEvent | None:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            if snapshot is None:
                return None
            event = ProcessingEvent(
                sequence=len(snapshot.events),
                stage=stage,
                message=message,
                job_id=job_id,
                source_file=source_file,
                progress=max(0.0, min(1.0, progress)),
                level=level,
                details=details or {},
            )
            snapshot.events.append(event)
            return event

    def mark_file_result(self, job_id: str, *, receipt_id: str | None, error: str | None) -> None:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            if snapshot is None:
                return
            if error is not None:
                snapshot.failed_files += 1
                snapshot.errors.append(error)
            else:
                snapshot.completed_files += 1
                if receipt_id is not None:
                    snapshot.receipt_ids.append(receipt_id)

    def complete(self, job_id: str) -> None:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            if snapshot is None:
                return
            snapshot.status = "completed"
            snapshot.completed_at = datetime.now(timezone.utc)
        self.emit(job_id, "job_completed", "Job completed", progress=1.0)
        self._cleanup_locked()

    def snapshot(self, job_id: str) -> JobSnapshot | None:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            return snapshot.model_copy(deep=True) if snapshot else None

    def events_after(self, job_id: str, sequence: int) -> list[ProcessingEvent]:
        with self._lock:
            snapshot = self._jobs.get(job_id)
            if snapshot is None:
                return []
            return [event for event in snapshot.events if event.sequence > sequence]

    def _cleanup_locked(self) -> None:
        with self._lock:
            completed = [job_id for job_id in self._order if self._jobs[job_id].status == "completed"]
            while len(completed) > self.max_retained_jobs:
                oldest = completed.pop(0)
                self._jobs.pop(oldest, None)
                if oldest in self._order:
                    self._order.remove(oldest)


class ProcessingJobService:
    """Submits uploaded files to `ReceiptProcessor` on a background thread,
    reporting every real processing stage through the job registry -- the
    frontend's live progress view has nothing to animate except events this
    service actually emits at real service boundaries."""

    def __init__(self, registry: JobRegistry, processor: ReceiptProcessor) -> None:
        self.registry = registry
        self.processor = processor

    def submit(
        self,
        uploads: list[tuple[bytes, str]],
        pre_validation_errors: list[tuple[str, str]] | None = None,
    ) -> JobSnapshot:
        """`pre_validation_errors` are (filename, message) pairs for files
        that failed upload validation (wrong type, too large, empty) before
        reaching the processor -- recorded immediately as failed files so a
        bad file in a batch degrades that one file, not the whole job."""
        pre_validation_errors = pre_validation_errors or []
        job = self.registry.create(total_files=len(uploads) + len(pre_validation_errors))
        for filename, message in pre_validation_errors:
            self.registry.mark_file_result(job.id, receipt_id=None, error=f"{filename}: {message}")
            self.registry.emit(
                job.id, "file_completed", f"Rejected {filename}: {message}",
                source_file=filename, level="error",
            )
        thread = threading.Thread(target=self._run, args=(job.id, uploads), daemon=True)
        thread.start()
        return self.registry.snapshot(job.id) or job

    def _run(self, job_id: str, uploads: list[tuple[bytes, str]]) -> None:
        total = max(1, len(uploads))
        for index, (content, filename) in enumerate(uploads, start=1):
            base_progress = (index - 1) / total

            def emit(stage: str, message: str, **details: object) -> None:
                self.registry.emit(
                    job_id, stage, message, progress=base_progress, source_file=filename, details=details
                )

            emit("file_validated", f"Validating {filename}")
            try:
                record = self.processor.process(content, filename, emit=emit)
                self.registry.mark_file_result(job_id, receipt_id=record.id, error=None)
                self.registry.emit(
                    job_id, "file_completed", f"Completed {filename}",
                    progress=index / total, source_file=filename,
                )
            except Exception as error:  # noqa: BLE001 - one bad file must not abort the batch
                self.registry.mark_file_result(job_id, receipt_id=None, error=f"{filename}: {error}")
                self.registry.emit(
                    job_id, "file_completed", f"Failed {filename}: {error}",
                    progress=index / total, source_file=filename, level="error",
                )
        self.registry.complete(job_id)
