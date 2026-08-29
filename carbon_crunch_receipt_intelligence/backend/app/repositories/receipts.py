from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Protocol

from app.core.config import Settings
from app.domain.models import ReceiptRecord


class ReceiptRepository(Protocol):
    def save(self, record: ReceiptRecord) -> None: ...

    def list(self) -> list[ReceiptRecord]: ...

    def get(self, receipt_id: str) -> ReceiptRecord | None: ...

    def list_by_ids(self, receipt_ids: list[str]) -> list[ReceiptRecord]: ...


class LocalJSONReceiptRepository:
    """Small, zero-configuration repository with atomic writes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def save(self, record: ReceiptRecord) -> None:
        with self._lock:
            records = self._read()
            records[record.id] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps([item.model_dump(mode="json") for item in records.values()], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary.replace(self.path)

    def list(self) -> list[ReceiptRecord]:
        with self._lock:
            return list(self._read().values())

    def get(self, receipt_id: str) -> ReceiptRecord | None:
        with self._lock:
            return self._read().get(receipt_id)

    def list_by_ids(self, receipt_ids: list[str]) -> list[ReceiptRecord]:
        wanted = set(receipt_ids)
        with self._lock:
            records = self._read()
        return [records[receipt_id] for receipt_id in receipt_ids if receipt_id in records and receipt_id in wanted]

    def _read(self) -> dict[str, ReceiptRecord]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Receipt store is unreadable: {self.path}") from exc
        return {item.id: item for item in map(ReceiptRecord.model_validate, payload)}


class MongoReceiptRepository:
    """Optional repository activated only when MONGODB_URI is configured."""

    def __init__(self, uri: str, database: str, collection: str) -> None:
        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("Install pymongo to use MongoDB persistence.") from exc
        self.collection = MongoClient(uri, serverSelectionTimeoutMS=3000)[database][collection]

    def save(self, record: ReceiptRecord) -> None:
        self.collection.replace_one({"id": record.id}, record.model_dump(mode="json"), upsert=True)

    def list(self) -> list[ReceiptRecord]:
        records = []
        for document in self.collection.find({}, {"_id": 0}):
            records.append(ReceiptRecord.model_validate(document))
        return records

    def get(self, receipt_id: str) -> ReceiptRecord | None:
        document = self.collection.find_one({"id": receipt_id}, {"_id": 0})
        return ReceiptRecord.model_validate(document) if document else None

    def list_by_ids(self, receipt_ids: list[str]) -> list[ReceiptRecord]:
        by_id = {
            document["id"]: ReceiptRecord.model_validate(document)
            for document in self.collection.find({"id": {"$in": receipt_ids}}, {"_id": 0})
        }
        return [by_id[receipt_id] for receipt_id in receipt_ids if receipt_id in by_id]


def build_repository(settings: Settings) -> ReceiptRepository:
    if settings.mongodb_uri:
        return MongoReceiptRepository(
            settings.mongodb_uri, settings.mongodb_database, settings.mongodb_collection
        )
    return LocalJSONReceiptRepository(settings.data_file)

