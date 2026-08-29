from decimal import Decimal

from app.domain.models import ConfidenceBreakdown, ExtractionStatus, ReceiptItem
from app.services.confidence import ConfidenceService
from app.services.parsing import MoneyParser, ParsedFields
from app.services.text_normalization import SafeTextNormalizer
from app.services.validation import ReceiptValidationService


def test_normalization_never_applies_global_ocr_character_substitutions() -> None:
    normalizer = SafeTextNormalizer()

    assert normalizer.normalize("STORE OASIS").text == "STORE OASIS"
    assert normalizer.normalize("BUS 58").text == "BUS 58"


def test_money_parser_repairs_ocr_confusion_only_inside_amount_context() -> None:
    parser = MoneyParser()

    assert parser.parse("TOTAL O.50", context="total").value == Decimal("0.50")
    assert parser.parse("STORE OASIS", context="store").value is None


def test_confidence_service_maps_boundaries_and_missing_values() -> None:
    service = ConfidenceService()

    accepted = service.score(
        "12.50",
        ConfidenceBreakdown(ocr=0.8, crf=0.8, parser=0.8, layout=0.8, consistency=0.8),
    )
    review = service.score(
        "12.50",
        ConfidenceBreakdown(ocr=0.6, crf=0.6, parser=0.6, layout=0.6, consistency=0.6),
    )
    low = service.score(
        "12.50",
        ConfidenceBreakdown(ocr=0.59, crf=0.59, parser=0.59, layout=0.59, consistency=0.59),
    )
    missing = service.score(
        None,
        ConfidenceBreakdown(ocr=1.0, crf=1.0, parser=1.0, layout=1.0, consistency=1.0),
    )

    assert accepted.status is ExtractionStatus.ACCEPTED
    assert review.status is ExtractionStatus.REVIEW
    assert low.status is ExtractionStatus.LOW_CONFIDENCE
    assert missing.status is ExtractionStatus.LOW_CONFIDENCE


def test_validation_reports_duplicates_and_total_mismatch_without_mutation() -> None:
    fields = ParsedFields(total_amount=Decimal("10.00"), currency="USD")
    items = [
        ReceiptItem(name="Coffee", price=6.0, confidence=0.9),
        ReceiptItem(name="Coffee", price=6.0, confidence=0.9),
    ]

    checks = ReceiptValidationService().validate(fields, items)

    assert {check.code for check in checks if not check.passed} == {
        "duplicate_items",
        "item_total_matches_receipt_total",
    }
    assert fields.total_amount == Decimal("10.00")
    assert [item.price for item in items] == [6.0, 6.0]
