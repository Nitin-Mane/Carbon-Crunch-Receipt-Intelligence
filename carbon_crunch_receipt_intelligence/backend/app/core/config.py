import os
from dataclasses import dataclass, field
from pathlib import Path


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True, slots=True)
class Settings:
    data_file: Path = field(
        default_factory=lambda: Path(
            os.getenv("RECEIPT_DATA_FILE", Path(__file__).resolve().parents[3] / "outputs" / "receipts.json")
        )
    )
    artifact_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "RECEIPT_ARTIFACT_DIR",
                Path(__file__).resolve().parents[3] / "outputs" / "artifacts",
            )
        )
    )
    mongodb_uri: str | None = field(default_factory=lambda: os.getenv("MONGODB_URI") or None)
    mongodb_database: str = field(default_factory=lambda: os.getenv("MONGODB_DATABASE", "carbon_crunch"))
    mongodb_collection: str = field(default_factory=lambda: os.getenv("MONGODB_COLLECTION", "receipts"))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "15")))
    max_bulk_files: int = field(default_factory=lambda: int(os.getenv("MAX_BULK_FILES", "50")))
    paper_receipt_kg_co2e: float = field(default_factory=lambda: _float("PAPER_RECEIPT_KG_CO2E", 0.0025))
    device_power_watts: float = field(default_factory=lambda: _float("OCR_DEVICE_POWER_WATTS", 65.0))
    grid_kg_co2e_per_kwh: float = field(default_factory=lambda: _float("GRID_KG_CO2E_PER_KWH", 0.475))
    deep_ocr_enabled: bool = field(default_factory=lambda: os.getenv("DEEP_OCR_ENABLED", "true").lower() == "true")
    deep_ocr_confidence_threshold: float = field(default_factory=lambda: _float("DEEP_OCR_CONFIDENCE_THRESHOLD", 0.55))
