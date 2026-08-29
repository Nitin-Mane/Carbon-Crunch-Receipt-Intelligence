from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class TextRegion:
    bbox: tuple[int, int, int, int]
    confidence: float = 0.0
    kind: str = "line"


class TextDetector:
    """Detect receipt text-line regions using adaptive OpenCV morphology."""

    def detect(self, image: np.ndarray) -> list[TextRegion]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        block = max(31, min(101, min(gray.shape[:2]) // 16))
        block = block if block % 2 else block + 1
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            13,
        )
        height, width = binary.shape
        joined = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 45), 3)),
        )
        contours, _ = cv2.findContours(
            joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        regions = []
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            if (
                box_width >= max(30, int(width * 0.055))
                and 3 <= box_height <= max(45, int(height * 0.11))
                and box_width / max(box_height, 1) >= 1.8
            ):
                density = cv2.contourArea(contour) / max(box_width * box_height, 1)
                regions.append(
                    TextRegion(
                        bbox=(x, y, x + box_width, y + box_height),
                        confidence=float(np.clip(density, 0.0, 1.0)),
                    )
                )
        return sorted(regions, key=lambda region: (region.bbox[1], region.bbox[0]))
