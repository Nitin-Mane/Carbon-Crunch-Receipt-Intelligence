from app.domain.models import ImageQuality, OCRToken
from app.services.extraction import ReceiptExtractionService


WALMART_TEXT = """WAL-MART
SUPERCENTER
BANANAS 0.20
FRAP 5.48
SUBTOTAL 5.11
TOTAL 5.11
08/20/10 13:01
"""


def tokens_for(text: str, confidence: float = 92.0) -> list[OCRToken]:
    return [
        OCRToken(text=word, confidence=confidence, left=index * 10, top=line * 20, width=8, height=12, line=line)
        for line, row in enumerate(text.splitlines())
        for index, word in enumerate(row.split())
    ]


def test_extracts_vendor_date_total_items_and_currency_from_receipt_text() -> None:
    record = ReceiptExtractionService().extract(
        tokens=tokens_for(WALMART_TEXT),
        raw_text=WALMART_TEXT,
        quality=ImageQuality(blur_score=120, brightness=210, contrast=44, skew_degrees=0.2),
        source_file="walmart.jpg",
        processing_ms=840,
    )

    assert record.store_name.value == "WAL-MART"
    assert record.date.value == "2010-08-20"
    assert record.total_amount.value == 5.11
    assert record.currency == "USD"
    assert [(item.name, item.price) for item in record.items] == [("BANANAS", 0.20), ("FRAP", 5.48)]
    assert record.ocr_confidence == 0.92
    assert not record.total_amount.low_confidence


def test_total_keyword_wins_over_larger_cash_and_change_values() -> None:
    text = "STORE\nTOTAL RM 29.70\nCASH RM 30.00\nCHANGE RM 0.30\n17/1/2018"
    record = ReceiptExtractionService().extract(
        tokens_for(text), text, ImageQuality(), "receipt.jpg", 100
    )

    assert record.total_amount.value == 29.70
    assert record.currency == "MYR"
    assert record.date.value == "2018-01-17"


def test_missing_fields_are_null_and_flagged_instead_of_invented() -> None:
    record = ReceiptExtractionService().extract(
        tokens_for("THANK YOU", 45), "THANK YOU", ImageQuality(), "partial.jpg", 50
    )

    assert record.date.value is None
    assert record.total_amount.value is None
    assert record.date.low_confidence
    assert record.total_amount.low_confidence
    assert "date_requires_review" in record.warnings
    assert "total_amount_requires_review" in record.warnings


def test_low_ocr_confidence_marks_detected_field_for_review() -> None:
    text = "CORNER SHOP\nTOTAL 12.50"
    record = ReceiptExtractionService().extract(
        tokens_for(text, 42), text, ImageQuality(), "low-quality.jpg", 50
    )

    assert record.total_amount.value == 12.50
    assert record.total_amount.low_confidence
    assert record.total_amount.confidence < 0.70

