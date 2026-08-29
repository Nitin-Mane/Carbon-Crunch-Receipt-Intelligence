import logging
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings
from app.repositories.artifacts import ArtifactRepository
from app.repositories.receipts import ReceiptRepository, build_repository
from app.services.analytics import AnalyticsService
from app.services.currency import CurrencyConversionService, FrankfurterClient
from app.services.deep_ocr import FineTunedVietOCR
from app.services.exports import ExportService
from app.services.extraction import ReceiptExtractionService
from app.services.image_processing import ImageProcessor
from app.services.jobs import JobRegistry, ProcessingJobService
from app.services.ocr import TesseractOCR
from app.services.receipt_processor import ReceiptProcessor
from app.services.sequence_labeling import CrfSequenceLabeler
from app.services.validation import ReceiptValidationService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Services:
    settings: Settings
    repository: ReceiptRepository
    processor: ReceiptProcessor
    analytics: AnalyticsService
    exports: ExportService
    deep_ocr_available: bool
    jobs: JobRegistry
    job_service: ProcessingJobService
    artifacts: ArtifactRepository
    crf_available: bool


def _build_deep_ocr(settings: Settings) -> FineTunedVietOCR | None:
    if not settings.deep_ocr_enabled:
        return None
    try:
        return FineTunedVietOCR()
    except Exception:  # missing weights, missing torch, etc. -- degrade to Tesseract-only
        logger.exception("Fine-tuned VietOCR unavailable; continuing with Tesseract only.")
        return None


def _crf_artifact_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "receipt_fields_crf.joblib"


def build_services(settings: Settings) -> Services:
    repository = build_repository(settings)
    deep_ocr = _build_deep_ocr(settings)
    artifacts = ArtifactRepository(settings.artifact_dir)
    currency = CurrencyConversionService(
        FrankfurterClient(cache_path=settings.artifact_dir.parent / "fx_cache.json")
    )
    crf_labeler = CrfSequenceLabeler.load_optional(_crf_artifact_path())
    if crf_labeler is None:
        logger.warning("CRF sequence-labeling artifact unavailable; field labeling runs in degraded mode.")

    processor = ReceiptProcessor(
        image_processor=ImageProcessor(),
        ocr=TesseractOCR(),
        extraction=ReceiptExtractionService(),
        repository=repository,
        deep_ocr=deep_ocr,
        deep_ocr_threshold=settings.deep_ocr_confidence_threshold,
        artifacts=artifacts,
        validation=ReceiptValidationService(),
        currency=currency,
    )
    jobs = JobRegistry()
    job_service = ProcessingJobService(jobs, processor)
    return Services(
        settings,
        repository,
        processor,
        AnalyticsService(settings),
        ExportService(),
        deep_ocr is not None,
        jobs,
        job_service,
        artifacts,
        crf_labeler is not None,
    )
