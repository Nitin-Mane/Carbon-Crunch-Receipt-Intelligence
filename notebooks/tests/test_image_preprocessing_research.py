from pathlib import Path

import cv2
import nbformat
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "03_Image_Preprocessing_and_Augmentation.ipynb"
DATA_DIR = ROOT / "data" / "AI-OCR dataset"


def preprocessing_namespace():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    setup = next(
        cell.source for cell in notebook.cells
        if cell.cell_type == "code" and "split_payload" in cell.source
    )
    implementation = next(
        cell.source for cell in notebook.cells
        if cell.cell_type == "code" and "def preprocess(" in cell.source
    )
    namespace = {}
    exec(setup, namespace)
    exec(implementation, namespace)
    return namespace


@pytest.mark.parametrize(
    "filename",
    [
        "X51005433514.jpg",
        "X51005442327.jpg",
        "X51005442333.jpg",
        "X51005442376.jpg",
        "X51005442386.jpg",
        "X51005442394.jpg",
        "X51005719863.jpg",
        "X51005749904.jpg",
    ],
)
def test_known_upright_receipts_are_not_rotated_sideways(filename):
    """Catches low-confidence OCR scores overriding visibly upright receipt geometry."""
    namespace = preprocessing_namespace()
    processed, details = namespace["preprocess"](DATA_DIR / filename)
    assert details["rotation_degrees"] == 0
    assert processed.shape[0] >= processed.shape[1]


def test_preprocess_exposes_professional_stage_trace_and_quality_metrics():
    """Catches a pipeline that saves only a final image without auditable stages."""
    namespace = preprocessing_namespace()
    processed, details, stages = namespace["preprocess"](
        DATA_DIR / "X51005749904.jpg", return_stages=True
    )
    assert processed.shape == stages["ocr_ready_0deg"].shape
    assert {
        "input",
        "receipt_crop",
        "illumination_normalized",
        "denoised",
        "deblurred",
        "ocr_ready_0deg",
    }.issubset(stages)
    assert {
        "orientation_scores",
        "orientation_margin",
        "orientation_requires_review",
        "input_noise_sigma",
        "input_blur_score",
        "output_blur_score",
        "contrast_gain",
    }.issubset(details)


def test_clockwise_rotated_receipt_is_returned_as_upright_zero_degree(tmp_path):
    """Catches keeping a genuinely sideways receipt merely because it is landscape."""
    namespace = preprocessing_namespace()
    original = cv2.imread(str(DATA_DIR / "X51005749904.jpg"), cv2.IMREAD_GRAYSCALE)
    rotated_path = tmp_path / "clockwise_receipt.png"
    cv2.imwrite(str(rotated_path), np.ascontiguousarray(np.rot90(original, 3)))

    processed, details, _ = namespace["preprocess"](rotated_path, return_stages=True)

    final_boxes, _, _ = namespace["horizontal_text_components"](processed)
    sideways_boxes, _, _ = namespace["horizontal_text_components"](
        np.ascontiguousarray(np.rot90(processed, 1))
    )
    assert len(final_boxes) >= len(sideways_boxes) + 2
    assert details["rotation_degrees"] == 270
    assert processed.shape[0] >= processed.shape[1]
    assert details["orientation_requires_review"] is False
