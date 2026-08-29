from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ExtractionStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    REVIEW = "REVIEW"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"


class Evidence(BaseModel):
    kind: str
    source: str
    text: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    bbox: tuple[int, int, int, int] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    ocr: float = Field(default=0.0, ge=0.0, le=1.0)
    crf: float = Field(default=0.0, ge=0.0, le=1.0)
    parser: float = Field(default=0.0, ge=0.0, le=1.0)
    layout: float = Field(default=0.0, ge=0.0, le=1.0)
    consistency: float = Field(default=0.0, ge=0.0, le=1.0)


class ValidationCheck(BaseModel):
    code: str
    passed: bool
    message: str
    severity: str = "warning"
    details: dict[str, Any] = Field(default_factory=dict)


class CurrencyConversion(BaseModel):
    original_amount: Decimal | None = Field(default=None, ge=0)
    original_currency: str | None = None
    usd_amount: Decimal | None = Field(default=None, ge=0)
    rate: Decimal | None = Field(default=None, gt=0)
    rate_date: date | None = None
    rate_source: str | None = None
    converted: bool = False
    used_cached_rates: bool = False
    error: str | None = None

    @model_validator(mode="after")
    def require_provenance_for_conversion(self) -> "CurrencyConversion":
        if self.converted:
            required = {
                "original_amount": self.original_amount,
                "original_currency": self.original_currency,
                "usd_amount": self.usd_amount,
                "rate": self.rate,
                "rate_date": self.rate_date,
                "rate_source": self.rate_source,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(
                    "Converted currency values require provenance fields: "
                    + ", ".join(missing)
                )
        return self


class ImageAssets(BaseModel):
    original: str | None = None
    processed: str | None = None
    binary: str | None = None


class ProcessingEvent(BaseModel):
    sequence: int = Field(ge=0)
    stage: str
    message: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    job_id: str | None = None
    source_file: str | None = None
    receipt_id: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    level: str = "info"
    details: dict[str, Any] = Field(default_factory=dict)


class JobSnapshot(BaseModel):
    id: str
    status: str
    total_files: int = Field(ge=0)
    completed_files: int = Field(default=0, ge=0)
    failed_files: int = Field(default=0, ge=0)
    receipt_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    events: list[ProcessingEvent] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


class OCRToken(BaseModel):
    text: str
    confidence: float
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0
    line: int = 0


class ImageQuality(BaseModel):
    blur_score: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    skew_degrees: float = 0.0


class ConfidenceField(BaseModel):
    value: str | float | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    low_confidence: bool
    status: ExtractionStatus | None = None
    confidence_breakdown: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def synchronize_compatibility_status(self) -> "ConfidenceField":
        if self.status is None:
            self.status = (
                ExtractionStatus.LOW_CONFIDENCE
                if self.low_confidence
                else ExtractionStatus.ACCEPTED
            )
        self.low_confidence = self.status is not ExtractionStatus.ACCEPTED
        return self


class ReceiptItem(BaseModel):
    name: str
    price: float
    confidence: float = Field(ge=0.0, le=1.0)
    status: ExtractionStatus = ExtractionStatus.ACCEPTED
    evidence: list[Evidence] = Field(default_factory=list)


class ReceiptRecord(BaseModel):
    id: str
    source_file: str
    store_name: ConfidenceField
    date: ConfidenceField
    items: list[ReceiptItem]
    total_amount: ConfidenceField
    currency: str | None
    ocr_confidence: float = Field(ge=0.0, le=1.0)
    raw_text: str
    quality: ImageQuality
    processing_ms: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    validation: list[ValidationCheck] = Field(default_factory=list)
    currency_conversion: CurrencyConversion | None = None
    images: ImageAssets = Field(default_factory=ImageAssets)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OCRResult(BaseModel):
    tokens: list[OCRToken]
    raw_text: str
    confidence: float = Field(ge=0.0, le=1.0)
