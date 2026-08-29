from decimal import Decimal, InvalidOperation
from time import perf_counter
from typing import Callable

from app.domain.models import ReceiptRecord
from app.repositories.artifacts import ArtifactRepository
from app.repositories.receipts import ReceiptRepository
from app.services.currency import CurrencyConversionService
from app.services.deep_ocr import FineTunedVietOCR, apply_deep_ocr
from app.services.extraction import ReceiptExtractionService
from app.services.image_processing import ImageProcessor
from app.services.ocr import TesseractOCR
from app.services.parsing import ParsedFields
from app.services.validation import ReceiptValidationService

DEEP_OCR_ENGINE_LABEL = "tesseract+finetuned_vietocr"
BASE_ENGINE_LABEL = "tesseract"

EmitFn = Callable[..., None]


def _noop_emit(stage: str, message: str, **details: object) -> None:
    return None


class ReceiptProcessor:
    """Coordinate the OCR use case while keeping infrastructure replaceable.

    Tesseract runs first for every receipt -- it is fast and, for the majority of
    receipts, good enough. When its own confidence falls below `deep_ocr_threshold`,
    the fine-tuned VietOCR model re-reads each detected line (see services/deep_ocr.py)
    and that improved reading is what gets extracted from. This keeps the common case
    fast while still recovering the receipts that need a second, slower opinion.

    An optional `emit` callback lets a caller (the job service, for live progress)
    observe each real processing stage as it happens; when absent, processing runs
    exactly as before with no behavior change -- this keeps every existing synchronous
    call site (the plain `POST /receipts/extract` endpoint, prior tests) unaffected.
    """

    def __init__(
        self,
        image_processor: ImageProcessor,
        ocr: TesseractOCR,
        extraction: ReceiptExtractionService,
        repository: ReceiptRepository,
        deep_ocr: FineTunedVietOCR | None = None,
        deep_ocr_threshold: float = 0.55,
        artifacts: ArtifactRepository | None = None,
        validation: ReceiptValidationService | None = None,
        currency: CurrencyConversionService | None = None,
    ) -> None:
        self.image_processor = image_processor
        self.ocr = ocr
        self.extraction = extraction
        self.repository = repository
        self.deep_ocr = deep_ocr
        self.deep_ocr_threshold = deep_ocr_threshold
        self.artifacts = artifacts
        self.validation = validation or ReceiptValidationService()
        self.currency = currency

    def process(self, content: bytes, source_file: str, emit: EmitFn | None = None) -> ReceiptRecord:
        emit = emit or _noop_emit
        started = perf_counter()

        emit("image_preprocessed", f"Analyzing and preprocessing {source_file}")
        processed = self.image_processor.process(content)

        emit("ocr_completed", "Running OCR")
        ocr_result = self.ocr.recognize(processed.ocr_image)

        engine_used = BASE_ENGINE_LABEL
        deep_ocr_applied = False
        if self.deep_ocr is not None and ocr_result.confidence < self.deep_ocr_threshold:
            emit("ocr_completed", "OCR confidence is low; re-reading with the fine-tuned model")
            improved = apply_deep_ocr(self.deep_ocr, processed.ocr_image, ocr_result)
            if improved is not None and improved.confidence >= ocr_result.confidence:
                ocr_result = improved
                engine_used = DEEP_OCR_ENGINE_LABEL
                deep_ocr_applied = True

        emit("fields_extracted", "Extracting structured fields")
        record = self.extraction.extract(
            tokens=ocr_result.tokens,
            raw_text=ocr_result.raw_text,
            quality=processed.quality,
            source_file=source_file,
            processing_ms=max(1, round((perf_counter() - started) * 1000)),
        )
        record = record.model_copy(
            update={"metadata": {**record.metadata, "ocr_engine": engine_used, "deep_ocr_applied": deep_ocr_applied}}
        )

        emit("receipt_validated", "Validating extracted fields")
        record = record.model_copy(update={"validation": self._validate(record)})

        if self.currency is not None and record.total_amount.value is not None and record.currency:
            emit("currency_converted", "Converting total to USD")
            conversion = self._convert_currency(record)
            if conversion is not None:
                record = record.model_copy(update={"currency_conversion": conversion})

        if self.artifacts is not None:
            record = record.model_copy(update={"images": self._save_images(record, processed)})

        emit("json_persisted", "Saving structured JSON")
        self.repository.save(record)
        return record

    def _validate(self, record: ReceiptRecord) -> list:
        total_amount = None
        if record.total_amount.value is not None:
            try:
                total_amount = Decimal(str(record.total_amount.value))
            except InvalidOperation:
                total_amount = None
        fields = ParsedFields(
            store_name=record.store_name.value if isinstance(record.store_name.value, str) else None,
            date=record.date.value if isinstance(record.date.value, str) else None,
            total_amount=total_amount,
            currency=record.currency,
        )
        return self.validation.validate(fields, record.items)

    def _convert_currency(self, record: ReceiptRecord):
        try:
            amount = Decimal(str(record.total_amount.value))
        except InvalidOperation:
            return None
        try:
            return self.currency.convert(amount, record.currency)  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - conversion failure must not fail the whole receipt
            return None

    def _save_images(self, record: ReceiptRecord, processed):
        try:
            return self.artifacts.save_images(record.id, processed.original, processed.display_image)  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - image persistence failure must not fail extraction
            return record.images
