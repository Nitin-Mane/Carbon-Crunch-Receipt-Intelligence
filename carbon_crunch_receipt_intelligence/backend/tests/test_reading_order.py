import numpy as np

from app.domain.models import OCRToken
from app.services.deep_ocr import OCRCandidate, SelectiveReOCRService
from app.services.reading_order import ReadingOrderService
from app.services.text_detection import TextRegion


def token(text: str, left: int, top: int, width: int = 40, height: int = 12) -> OCRToken:
    return OCRToken(
        text=text,
        confidence=90,
        left=left,
        top=top,
        width=width,
        height=height,
    )


def test_reading_order_groups_lines_then_sorts_left_to_right() -> None:
    shuffled = [
        token("12.50", 180, 100),
        token("CARBON", 20, 20, width=70),
        token("TOTAL", 20, 100, width=60),
        token("SHOP", 105, 21, width=55),
    ]

    ordered = ReadingOrderService().order(shuffled)

    assert [item.text for item in ordered] == ["CARBON", "SHOP", "TOTAL", "12.50"]
    assert [item.line for item in ordered] == [0, 0, 1, 1]


class RecordingVietOCR:
    def __init__(self) -> None:
        self.boxes: list[tuple[int, int, int, int]] = []

    def recognize_regions(
        self,
        image: np.ndarray,
        regions: list[TextRegion],
    ) -> list[OCRCandidate]:
        self.boxes = [region.bbox for region in regions]
        return [
            OCRCandidate(text="TOTAL", confidence=0.94, engine="vietocr"),
            OCRCandidate(text="12.50", confidence=0.91, engine="vietocr"),
        ]


def test_selective_reocr_sends_only_low_confidence_regions() -> None:
    regions = [
        TextRegion(bbox=(0, 0, 70, 20)),
        TextRegion(bbox=(0, 30, 70, 50)),
        TextRegion(bbox=(80, 30, 140, 50)),
    ]
    candidates = [
        OCRCandidate(text="CARBON", confidence=0.93, engine="tesseract"),
        OCRCandidate(text="T0TAL", confidence=0.31, engine="tesseract"),
        OCRCandidate(text="I2.5O", confidence=0.42, engine="tesseract"),
    ]
    engine = RecordingVietOCR()

    recovered = SelectiveReOCRService(engine, threshold=0.60).recover(
        np.zeros((60, 160), dtype=np.uint8),
        regions,
        candidates,
    )

    assert engine.boxes == [(0, 30, 70, 50), (80, 30, 140, 50)]
    assert [candidate.text for candidate in recovered] == ["CARBON", "TOTAL", "12.50"]
    assert recovered[0].selection_reason == "baseline_confident"
    assert recovered[1].selection_reason == "higher_confidence_reocr"
