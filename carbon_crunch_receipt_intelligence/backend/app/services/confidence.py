"""Compose a field's final confidence and status from multiple evidence
sources, per AGENTS.md's confidence policy.

A single OCR probability is not enough to decide whether a business should
trust an extracted value -- it says nothing about whether the field-labeling
model agrees, whether the parsed value is even structurally valid, whether
its position on the receipt makes sense, or whether it agrees with the rest
of the document (e.g. items summing to the total). This service combines
all five signals into one auditable score and status.
"""
from __future__ import annotations

from app.domain.models import ConfidenceBreakdown, ConfidenceField, ExtractionStatus

WEIGHTS = {"ocr": 0.30, "crf": 0.25, "parser": 0.20, "layout": 0.15, "consistency": 0.10}

ACCEPTED_THRESHOLD = 0.80
REVIEW_THRESHOLD = 0.60


class ConfidenceService:
    def score(self, value: str | float | None, breakdown: ConfidenceBreakdown) -> ConfidenceField:
        if value is None:
            return ConfidenceField(
                value=None,
                confidence=0.0,
                low_confidence=True,
                status=ExtractionStatus.LOW_CONFIDENCE,
                confidence_breakdown=breakdown,
            )

        composite = (
            breakdown.ocr * WEIGHTS["ocr"]
            + breakdown.crf * WEIGHTS["crf"]
            + breakdown.parser * WEIGHTS["parser"]
            + breakdown.layout * WEIGHTS["layout"]
            + breakdown.consistency * WEIGHTS["consistency"]
        )
        composite = round(max(0.0, min(1.0, composite)), 4)

        if composite >= ACCEPTED_THRESHOLD:
            status = ExtractionStatus.ACCEPTED
        elif composite >= REVIEW_THRESHOLD:
            status = ExtractionStatus.REVIEW
        else:
            status = ExtractionStatus.LOW_CONFIDENCE

        return ConfidenceField(
            value=value,
            confidence=composite,
            low_confidence=status is not ExtractionStatus.ACCEPTED,
            status=status,
            confidence_breakdown=breakdown,
        )
