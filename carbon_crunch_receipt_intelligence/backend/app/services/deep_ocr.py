from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from app.domain.models import OCRResult, OCRToken
from app.services.text_detection import TextRegion

_VENDOR_DIR = Path(__file__).resolve().parent.parent / "vietocr_vendor"
_DEFAULT_WEIGHTS = _VENDOR_DIR / "weights" / "finetuned_vgg_seq2seq.pth"
_DEFAULT_CONFIG = _VENDOR_DIR / "configs" / "vgg_seq2seq.yaml"


@dataclass(slots=True)
class OCRCandidate:
    text: str
    confidence: float
    engine: str
    selection_reason: str = "baseline"
    alternatives: list[dict[str, object]] = field(default_factory=list)


class FineTunedVietOCR:
    """Line-level OCR using a VietOCR (vgg_seq2seq) model fine-tuned on this project's receipts.

    This is a confidence-gated second pass, not a replacement for Tesseract: the fast
    Tesseract pass runs first for every receipt (see ReceiptProcessor), and this only
    re-reads receipts Tesseract was unsure about. Recognizing one line costs roughly
    0.1s on CPU, so running it on every line of every receipt would make the interactive
    upload path too slow; running it only on the low-confidence tail keeps that path fast
    while still recovering the receipts that need it.
    """

    def __init__(
        self,
        weights_path: Path | None = None,
        config_path: Path | None = None,
        device: str = "cpu",
    ) -> None:
        # Imported here, not at module load, so a deployment without this optional
        # feature enabled never needs torch/vietocr_vendor importable at all.
        from app.vietocr_vendor.tool.predictor import Predictor

        weights_path = weights_path or _DEFAULT_WEIGHTS
        config_path = config_path or _DEFAULT_CONFIG
        if not weights_path.exists():
            raise FileNotFoundError(f"Fine-tuned VietOCR weights not found at {weights_path}")

        with open(config_path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config["device"] = device
        config["predictor"]["beamsearch"] = False
        config["weights"] = str(weights_path)

        self._predictor = Predictor(config)

    def recognize_lines(self, image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[tuple[str, float]]:
        """Recognize one line per box. Always returns exactly len(boxes) results, in order,
        so callers can zip results back against their own per-box metadata safely."""
        results: list[tuple[str, float]] = []
        for x1, y1, x2, y2 in boxes:
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                results.append(("", 0.0))
                continue
            try:
                pil_image = Image.fromarray(crop).convert("RGB")
                text, prob = self._predictor.predict(pil_image, return_prob=True)
                results.append((text.strip(), float(prob)))
            except Exception:
                results.append(("", 0.0))
        return results

    def recognize_regions(
        self,
        image: np.ndarray,
        regions: list[TextRegion],
    ) -> list[OCRCandidate]:
        predictions = self.recognize_lines(image, [region.bbox for region in regions])
        return [
            OCRCandidate(text=text, confidence=confidence, engine="vietocr")
            for text, confidence in predictions
        ]


class SelectiveReOCRService:
    """Re-read only uncertain regions and retain both OCR observations."""

    def __init__(self, engine: FineTunedVietOCR, threshold: float = 0.60) -> None:
        self.engine = engine
        self.threshold = threshold

    def recover(
        self,
        image: np.ndarray,
        regions: list[TextRegion],
        candidates: list[OCRCandidate],
    ) -> list[OCRCandidate]:
        if len(regions) != len(candidates):
            raise ValueError("Text regions and OCR candidates must have equal length.")
        low_indices = [
            index
            for index, candidate in enumerate(candidates)
            if candidate.confidence < self.threshold
        ]
        if not low_indices:
            return [
                OCRCandidate(
                    text=candidate.text,
                    confidence=candidate.confidence,
                    engine=candidate.engine,
                    selection_reason="baseline_confident",
                    alternatives=candidate.alternatives,
                )
                for candidate in candidates
            ]

        retries = self.engine.recognize_regions(
            image, [regions[index] for index in low_indices]
        )
        retry_by_index = dict(zip(low_indices, retries))
        recovered = []
        for index, baseline in enumerate(candidates):
            if index not in retry_by_index:
                recovered.append(
                    OCRCandidate(
                        text=baseline.text,
                        confidence=baseline.confidence,
                        engine=baseline.engine,
                        selection_reason="baseline_confident",
                        alternatives=baseline.alternatives,
                    )
                )
                continue
            retry = retry_by_index[index]
            alternatives = [
                {"text": baseline.text, "confidence": baseline.confidence, "engine": baseline.engine},
                {"text": retry.text, "confidence": retry.confidence, "engine": retry.engine},
            ]
            if retry.text and retry.confidence > baseline.confidence:
                recovered.append(
                    OCRCandidate(
                        text=retry.text,
                        confidence=retry.confidence,
                        engine=retry.engine,
                        selection_reason="higher_confidence_reocr",
                        alternatives=alternatives,
                    )
                )
            else:
                recovered.append(
                    OCRCandidate(
                        text=baseline.text,
                        confidence=baseline.confidence,
                        engine=baseline.engine,
                        selection_reason="baseline_retained",
                        alternatives=alternatives,
                    )
                )
        return recovered


def _line_boxes(tokens: list[OCRToken]) -> list[tuple[int, int, int, int]]:
    """Union word-level Tesseract boxes into one box per line, in first-appearance order.
    Tesseract's boxes are reused purely for locating each line; its text and confidence
    for that line are discarded and replaced by the fine-tuned model's own reading."""
    grouped: dict[int, list[OCRToken]] = {}
    order: list[int] = []
    for token in tokens:
        if token.line not in grouped:
            grouped[token.line] = []
            order.append(token.line)
        grouped[token.line].append(token)

    boxes = []
    for line in order:
        words = grouped[line]
        x1 = max(0, min(w.left for w in words) - 3)
        y1 = max(0, min(w.top for w in words) - 3)
        x2 = max(w.left + w.width for w in words) + 3
        y2 = max(w.top + w.height for w in words) + 3
        boxes.append((x1, y1, x2, y2))
    return boxes


def apply_deep_ocr(engine: FineTunedVietOCR, image: np.ndarray, ocr_result: OCRResult) -> OCRResult | None:
    """Re-read every line Tesseract located, using the fine-tuned model instead of
    Tesseract's own reading. Returns None if there is nothing usable to re-read, in
    which case the caller should keep the original Tesseract result."""
    boxes = _line_boxes(ocr_result.tokens)
    if not boxes:
        return None

    predictions = engine.recognize_lines(image, boxes)

    new_tokens: list[OCRToken] = []
    text_lines: list[str] = []
    for line_index, ((x1, y1, x2, y2), (text, prob)) in enumerate(zip(boxes, predictions)):
        if not text:
            continue
        text_lines.append(text)
        new_tokens.append(
            OCRToken(
                text=text,
                confidence=round(prob * 100, 2),
                left=x1,
                top=y1,
                width=x2 - x1,
                height=y2 - y1,
                line=line_index,
            )
        )

    if not new_tokens:
        return None

    mean_confidence = round(sum(t.confidence for t in new_tokens) / len(new_tokens) / 100, 3)
    return OCRResult(tokens=new_tokens, raw_text="\n".join(text_lines), confidence=mean_confidence)
