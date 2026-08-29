from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.image_processing import ImageProcessor
from app.services.ocr import TesseractOCR
from app.repositories.artifacts import ArtifactRepository


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "AI-OCR dataset"
KNOWN_UPRIGHT_RECEIPTS = [
    "X51005433514.jpg",
    "X51005442327.jpg",
    "X51005442333.jpg",
    "X51005442376.jpg",
    "X51005442386.jpg",
    "X51005442394.jpg",
    "X51005719863.jpg",
    "X51005749904.jpg",
]


def horizontal_line_count(gray: np.ndarray) -> int:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        13,
    )
    height, width = binary.shape
    joined = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 45), 3)),
    )
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(
        1
        for contour in contours
        for _, _, box_width, box_height in [cv2.boundingRect(contour)]
        if box_width >= max(30, int(width * 0.055))
        and 3 <= box_height <= max(45, int(height * 0.11))
        and box_width / max(box_height, 1) >= 1.8
    )


def receipt_bytes(text: str = "CARBON SHOP   TOTAL 12.50") -> bytes:
    image = np.full((260, 900, 3), 255, dtype=np.uint8)
    cv2.putText(image, text, (35, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_decodes_and_preprocesses_receipt_with_quality_metrics() -> None:
    processed = ImageProcessor().process(receipt_bytes())

    assert processed.original.shape == (260, 900, 3)
    assert processed.ocr_image.ndim == 2
    assert 0 <= processed.quality.brightness <= 255
    assert processed.quality.contrast > 0
    assert processed.quality.blur_score > 0
    assert -15 <= processed.quality.skew_degrees <= 15


def test_rejects_bytes_that_are_not_an_image() -> None:
    with pytest.raises(ValueError, match="valid image"):
        ImageProcessor().process(b"not-an-image")


def test_tesseract_returns_normalized_tokens_and_confidence() -> None:
    processed = ImageProcessor().process(receipt_bytes())
    result = TesseractOCR().recognize(processed.ocr_image)

    assert "CARBON" in result.raw_text.upper()
    assert result.tokens
    assert all(token.width > 0 and token.height > 0 for token in result.tokens)
    assert all(0 <= token.confidence <= 100 for token in result.tokens)
    assert 0 <= result.confidence <= 1


@pytest.mark.parametrize("filename", KNOWN_UPRIGHT_RECEIPTS)
def test_known_upright_receipts_remain_upright_with_auditable_stages(filename: str) -> None:
    processed = ImageProcessor().process((DATA_DIR / filename).read_bytes())

    assert processed.transformations["rotation_degrees"] == 0
    assert processed.transformations["normalized_orientation_degrees"] == 0
    assert processed.display_image.ndim == 2
    assert {"input", "receipt_crop", "denoised", "ocr_ready_0deg"}.issubset(processed.stages)
    assert horizontal_line_count(processed.display_image) >= horizontal_line_count(
        np.ascontiguousarray(np.rot90(processed.display_image, 1))
    ) + 2


def test_clockwise_receipt_is_corrected_before_ocr() -> None:
    original = cv2.imread(str(DATA_DIR / "X51005749904.jpg"), cv2.IMREAD_COLOR)
    rotated = np.ascontiguousarray(np.rot90(original, 3))
    ok, encoded = cv2.imencode(".png", rotated)
    assert ok

    processed = ImageProcessor().process(encoded.tobytes())

    assert processed.transformations["rotation_degrees"] == 270
    assert processed.transformations["normalized_orientation_degrees"] == 0
    assert processed.display_image.shape[0] >= processed.display_image.shape[1]
    assert horizontal_line_count(processed.display_image) >= horizontal_line_count(
        np.ascontiguousarray(np.rot90(processed.display_image, 1))
    ) + 2


def test_artifact_repository_saves_original_and_processed_png_atomically(tmp_path: Path) -> None:
    repository = ArtifactRepository(tmp_path)
    original = np.full((20, 30, 3), 240, dtype=np.uint8)
    processed = np.full((20, 30), 180, dtype=np.uint8)

    assets = repository.save_images("receipt-123", original, processed)

    assert Path(assets.original).is_file()
    assert Path(assets.processed).is_file()
    assert Path(assets.original).suffix == ".png"
    assert Path(assets.processed).suffix == ".png"
    assert not list(tmp_path.rglob("*.tmp"))


def test_artifact_repository_rejects_unsafe_receipt_identifier(tmp_path: Path) -> None:
    repository = ArtifactRepository(tmp_path)
    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError, match="receipt identifier"):
        repository.save_images("../escape", image, image)
