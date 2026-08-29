from collections import defaultdict

import numpy as np
import pytesseract
from pytesseract import Output

from app.domain.models import OCRResult, OCRToken


class TesseractOCR:
    """Run one Tesseract pass and retain word-level confidence."""

    def __init__(self, language: str = "eng", page_segmentation_mode: int = 6) -> None:
        self.language = language
        self.config = f"--oem 3 --psm {page_segmentation_mode}"

    def recognize(self, image: np.ndarray) -> OCRResult:
        try:
            data = pytesseract.image_to_data(
                image, lang=self.language, config=self.config, output_type=Output.DICT
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError("Tesseract OCR is not installed or not available on PATH.") from exc

        tokens: list[OCRToken] = []
        lines: dict[int, list[str]] = defaultdict(list)
        for index, text in enumerate(data["text"]):
            text = text.strip()
            confidence = float(data["conf"][index])
            if not text or confidence < 0:
                continue
            line = int(data["block_num"][index]) * 10_000 + int(data["par_num"][index]) * 100 + int(
                data["line_num"][index]
            )
            token = OCRToken(
                text=text,
                confidence=max(0.0, min(100.0, confidence)),
                left=int(data["left"][index]),
                top=int(data["top"][index]),
                width=int(data["width"][index]),
                height=int(data["height"][index]),
                line=line,
            )
            tokens.append(token)
            lines[line].append(text)

        raw_text = "\n".join(" ".join(lines[line]) for line in sorted(lines))
        confidence = round(sum(token.confidence for token in tokens) / len(tokens) / 100, 3) if tokens else 0.0
        return OCRResult(tokens=tokens, raw_text=raw_text, confidence=confidence)

