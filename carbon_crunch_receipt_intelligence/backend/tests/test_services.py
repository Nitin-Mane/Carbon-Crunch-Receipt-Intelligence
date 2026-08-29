import csv
import io
import json

import numpy as np
from openpyxl import load_workbook
from pydantic import ValidationError
import pytest

from app.domain.models import (
    ConfidenceBreakdown,
    ConfidenceField,
    CurrencyConversion,
    Evidence,
    ExtractionStatus,
    ImageQuality,
    OCRResult,
    OCRToken,
    ReceiptItem,
    ReceiptRecord,
)
from app.repositories.receipts import LocalJSONReceiptRepository
from app.services.analytics import AnalyticsService
from app.services.deep_ocr import apply_deep_ocr
from app.services.exports import ExportService
from app.services.extraction import ReceiptExtractionService
from app.services.image_processing import ProcessedImage
from app.services.receipt_processor import BASE_ENGINE_LABEL, DEEP_OCR_ENGINE_LABEL, ReceiptProcessor


def test_confidence_field_keeps_compatibility_and_status() -> None:
    field = ConfidenceField(
        value="12.50",
        confidence=0.82,
        low_confidence=False,
        status="ACCEPTED",
        confidence_breakdown={
            "ocr": 0.80,
            "crf": 0.85,
            "parser": 1.0,
            "layout": 0.80,
            "consistency": 0.70,
        },
        evidence=[
            {
                "kind": "ocr_token",
                "source": "vietocr",
                "text": "12.50",
                "confidence": 0.82,
                "bbox": [100, 200, 160, 225],
            }
        ],
    )

    assert field.status is ExtractionStatus.ACCEPTED
    assert field.low_confidence is False
    assert field.confidence_breakdown == ConfidenceBreakdown(
        ocr=0.80,
        crf=0.85,
        parser=1.0,
        layout=0.80,
        consistency=0.70,
    )
    assert field.evidence[0] == Evidence(
        kind="ocr_token",
        source="vietocr",
        text="12.50",
        confidence=0.82,
        bbox=(100, 200, 160, 225),
    )


def test_confidence_components_reject_values_outside_unit_interval() -> None:
    with pytest.raises(ValidationError):
        ConfidenceBreakdown(
            ocr=1.01,
            crf=0.8,
            parser=0.8,
            layout=0.8,
            consistency=0.8,
        )


def test_converted_currency_requires_dated_rate_and_usd_amount() -> None:
    with pytest.raises(ValidationError):
        CurrencyConversion(
            original_amount="40.28",
            original_currency="MYR",
            converted=True,
        )

    conversion = CurrencyConversion(
        original_amount="40.28",
        original_currency="MYR",
        usd_amount="10.00",
        rate="4.028",
        rate_date="2026-08-29",
        rate_source="https://api.frankfurter.dev/v2/rates",
        converted=True,
    )
    assert str(conversion.usd_amount) == "10.00"
    assert conversion.rate_date.isoformat() == "2026-08-29"


def receipt(identifier: str, store: str, total: float, processing_ms: int = 1000) -> ReceiptRecord:
    return ReceiptRecord(
        id=identifier,
        source_file=f"{identifier}.jpg",
        store_name=ConfidenceField(value=store, confidence=0.92, low_confidence=False),
        date=ConfidenceField(value="2026-08-28", confidence=0.88, low_confidence=False),
        items=[ReceiptItem(name="Item", price=total, confidence=0.85)],
        total_amount=ConfidenceField(value=total, confidence=0.95, low_confidence=False),
        currency="USD",
        ocr_confidence=0.90,
        raw_text=f"{store}\nTOTAL {total:.2f}",
        quality=ImageQuality(blur_score=100, brightness=210, contrast=40, skew_degrees=0),
        processing_ms=processing_ms,
    )


def test_local_json_repository_round_trips_and_replaces_duplicate_id(tmp_path) -> None:
    repository = LocalJSONReceiptRepository(tmp_path / "receipts.json")
    repository.save(receipt("one", "Alpha", 10))
    repository.save(receipt("one", "Alpha", 12))

    records = repository.list()
    assert len(records) == 1
    assert records[0].total_amount.value == 12
    assert json.loads((tmp_path / "receipts.json").read_text(encoding="utf-8"))[0]["id"] == "one"


def test_analytics_aggregates_finance_confidence_and_auditable_carbon_estimate() -> None:
    summary = AnalyticsService().summary(
        [receipt("one", "WAL-MART", 5.11, 840), receipt("two", "KIKU", 29.70, 1160)]
    )

    assert summary["transactions"] == 2
    assert summary["total_spend"] == 34.81
    assert summary["detected_total_count"] == 2
    assert summary["spend_by_currency"] == {"USD": 34.81}
    assert "currency" in summary["financial_note"].lower()
    assert summary["spend_by_store"] == {"KIKU": 29.7, "WAL-MART": 5.11}
    assert summary["average_ocr_confidence"] == 0.9
    assert summary["sustainability"]["paper_baseline_kg_co2e"] == 0.005
    expected_processing = (2 / 3600) * 0.065 * 0.475
    assert summary["sustainability"]["processing_kg_co2e"] == round(expected_processing, 6)
    assert summary["sustainability"]["methodology"] == "modeled_estimate"


def test_analytics_does_not_present_mixed_currency_sum_as_accounting_total() -> None:
    usd = receipt("usd", "Alpha", 10)
    myr = receipt("myr", "Beta", 20)
    myr.currency = "MYR"

    summary = AnalyticsService().summary([usd, myr])

    assert summary["spend_by_currency"] == {"MYR": 20.0, "USD": 10.0}
    assert summary["has_mixed_currencies"] is True
    assert summary["total_spend"] == 30.0


def test_exports_create_real_json_csv_and_excel_files() -> None:
    records = [receipt("one", "WAL-MART", 5.11)]
    service = ExportService()

    json_bytes, json_type, json_name = service.render("json", records)
    assert json.loads(json_bytes)[0]["store_name"]["value"] == "WAL-MART"
    assert (json_type, json_name) == ("application/json", "carbon-crunch-receipts.json")

    csv_bytes, csv_type, _ = service.render("csv", records)
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert rows[0]["total_amount"] == "5.11"
    assert csv_type == "text/csv"

    xlsx_bytes, xlsx_type, _ = service.render("xlsx", records)
    workbook = load_workbook(io.BytesIO(xlsx_bytes), read_only=True)
    assert workbook.active["A2"].value == "one"
    assert "spreadsheetml" in xlsx_type


class StubImageProcessor:
    def process(self, content: bytes) -> ProcessedImage:
        image = np.zeros((10, 10), dtype=np.uint8)
        return ProcessedImage(image, image, ImageQuality(blur_score=50, brightness=200, contrast=30))


class StubOCR:
    def recognize(self, image: np.ndarray) -> OCRResult:
        text = "CARBON SHOP\nTOTAL 12.50"
        tokens = [OCRToken(text=word, confidence=90) for word in text.split()]
        return OCRResult(tokens=tokens, raw_text=text, confidence=0.9)


def test_receipt_processor_composes_pipeline_and_persists_result(tmp_path) -> None:
    repository = LocalJSONReceiptRepository(tmp_path / "receipts.json")
    processor = ReceiptProcessor(
        image_processor=StubImageProcessor(),
        ocr=StubOCR(),
        extraction=ReceiptExtractionService(),
        repository=repository,
    )

    record = processor.process(b"image", "receipt.png")

    assert record.store_name.value == "CARBON SHOP"
    assert record.total_amount.value == 12.50
    assert repository.list()[0].id == record.id
    assert record.metadata["ocr_engine"] == BASE_ENGINE_LABEL
    assert record.metadata["deep_ocr_applied"] is False


class StubLowConfidenceOCR:
    """Mimics a Tesseract pass that struggled -- below the deep-OCR trigger threshold."""

    def recognize(self, image: np.ndarray) -> OCRResult:
        tokens = [
            OCRToken(text="C4RB0N", confidence=20, left=0, top=0, width=30, height=10, line=0),
            OCRToken(text="5H0P", confidence=20, left=35, top=0, width=20, height=10, line=0),
            OCRToken(text="T0TAL", confidence=25, left=0, top=15, width=25, height=10, line=1),
            OCRToken(text="12.50", confidence=25, left=30, top=15, width=25, height=10, line=1),
        ]
        return OCRResult(tokens=tokens, raw_text="C4RB0N 5H0P\nT0TAL 12.50", confidence=0.22)


class StubDeepOCREngine:
    """Fakes the fine-tuned VietOCR engine's interface without loading torch/weights."""

    def __init__(self, line_texts: dict[int, tuple[str, float]]) -> None:
        self.line_texts = line_texts
        self.calls = 0

    def recognize_lines(self, image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]:
        self.calls += 1
        return [self.line_texts.get(index, ("", 0.0)) for index in range(len(boxes))]


def test_apply_deep_ocr_replaces_low_confidence_reading_when_it_scores_higher() -> None:
    ocr_result = StubLowConfidenceOCR().recognize(np.zeros((10, 10), dtype=np.uint8))
    engine = StubDeepOCREngine({0: ("CARBON SHOP", 0.94), 1: ("TOTAL 12.50", 0.91)})

    improved = apply_deep_ocr(engine, np.zeros((10, 10), dtype=np.uint8), ocr_result)

    assert improved is not None
    assert improved.raw_text == "CARBON SHOP\nTOTAL 12.50"
    assert improved.confidence > ocr_result.confidence
    assert engine.calls == 1


def test_receipt_processor_triggers_deep_ocr_only_below_threshold(tmp_path) -> None:
    repository = LocalJSONReceiptRepository(tmp_path / "receipts.json")
    engine = StubDeepOCREngine({0: ("CARBON SHOP", 0.94), 1: ("TOTAL 12.50", 0.91)})
    processor = ReceiptProcessor(
        image_processor=StubImageProcessor(),
        ocr=StubLowConfidenceOCR(),
        extraction=ReceiptExtractionService(),
        repository=repository,
        deep_ocr=engine,
        deep_ocr_threshold=0.55,
    )

    record = processor.process(b"image", "blurry.png")

    assert engine.calls == 1
    assert record.metadata["ocr_engine"] == DEEP_OCR_ENGINE_LABEL
    assert record.metadata["deep_ocr_applied"] is True
    assert record.store_name.value == "CARBON SHOP"
    assert record.total_amount.value == 12.50


def test_receipt_processor_skips_deep_ocr_when_tesseract_is_already_confident(tmp_path) -> None:
    repository = LocalJSONReceiptRepository(tmp_path / "receipts.json")
    engine = StubDeepOCREngine({})
    processor = ReceiptProcessor(
        image_processor=StubImageProcessor(),
        ocr=StubOCR(),  # 0.9 confidence, well above the default threshold
        extraction=ReceiptExtractionService(),
        repository=repository,
        deep_ocr=engine,
        deep_ocr_threshold=0.55,
    )

    record = processor.process(b"image", "clear.png")

    assert engine.calls == 0
    assert record.metadata["ocr_engine"] == BASE_ENGINE_LABEL
    assert record.metadata["deep_ocr_applied"] is False
