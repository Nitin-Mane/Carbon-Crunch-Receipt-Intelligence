from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from app.domain.models import ImageQuality


ORIENTATION_ANGLES = (0, 90, 180, 270)
ORIENTATION_ROTATE_MARGIN = 8.0
RECEIPT_KEYWORDS = {
    "receipt", "invoice", "total", "amount", "cash", "change", "tax", "gst",
    "date", "item", "qty", "price", "thank", "payment", "subtotal", "balance",
}


@dataclass(slots=True)
class ProcessedImage:
    original: np.ndarray
    ocr_image: np.ndarray
    quality: ImageQuality
    display_image: np.ndarray | None = None
    transformations: dict[str, object] = field(default_factory=dict)
    stages: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.display_image is None:
            self.display_image = self.ocr_image


def _odd_kernel(value: int, minimum: int = 31, maximum: int = 151) -> int:
    value = int(np.clip(value, minimum, maximum))
    return value if value % 2 else value + 1


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    size = _odd_kernel(min(gray.shape[:2]) // 12, 41, 151)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def _noise_sigma(gray: np.ndarray) -> float:
    residual = gray.astype(np.float32) - cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    median = float(np.median(residual))
    return float(1.4826 * np.median(np.abs(residual - median)))


def _blur(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _contrast(gray: np.ndarray) -> float:
    low, high = np.percentile(gray, [5, 95])
    return float(high - low)


def _horizontal_lines(gray: np.ndarray) -> tuple[list[tuple[int, int, int, int]], float]:
    normalized = _normalize_illumination(gray)
    block = _odd_kernel(min(gray.shape[:2]) // 16, 31, 101)
    binary = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, 13,
    )
    height, width = binary.shape
    joined = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 45), 3)),
    )
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if (
            box_width >= max(30, int(width * 0.055))
            and 3 <= box_height <= max(45, int(height * 0.11))
            and box_width / max(box_height, 1) >= 1.8
        ):
            boxes.append((x, y, box_width, box_height))
    coverage = sum(box_width * box_height for _, _, box_width, box_height in boxes) / max(binary.size, 1)
    return boxes, float(coverage)


def _rotate_quadrant(gray: np.ndarray, angle: int) -> np.ndarray:
    rotations = {0: 0, 90: 3, 180: 2, 270: 1}
    if angle not in rotations:
        raise ValueError(f"Unsupported quadrant rotation: {angle}")
    return np.ascontiguousarray(np.rot90(gray, rotations[angle]))


def _quick_ocr(gray: np.ndarray) -> dict[str, float | int]:
    height, width = gray.shape
    scale = min(1.0, 1500 / max(height, width))
    preview = gray if scale == 1.0 else cv2.resize(
        gray, (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    preview = cv2.copyMakeBorder(preview, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
    try:
        data = pytesseract.image_to_data(
            preview, config="--oem 3 --psm 6", output_type=Output.DICT, timeout=15,
        )
    except (RuntimeError, pytesseract.TesseractError):
        return {"score": 0.0, "mean_confidence": 0.0, "word_count": 0, "character_count": 0, "keyword_hits": 0}
    words, confidences = [], []
    for text, confidence in zip(data["text"], data["conf"]):
        text = text.strip()
        confidence = float(confidence)
        if text and confidence >= 0:
            words.append(text)
            confidences.append(confidence)
    joined = " ".join(words).lower()
    characters = sum(character.isalnum() for character in joined)
    keywords = len(set(re.findall(r"[a-z]+", joined)) & RECEIPT_KEYWORDS)
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    return {
        "score": mean_confidence * 0.25 + min(characters, 220) * 0.10 + min(len(words), 45) * 0.45 + keywords * 2.5,
        "mean_confidence": mean_confidence,
        "word_count": len(words),
        "character_count": characters,
        "keyword_hits": keywords,
    }


def _osd(gray: np.ndarray) -> dict[str, object]:
    try:
        result = pytesseract.image_to_osd(gray, config="--psm 0", output_type=Output.DICT, timeout=15)
        return {
            "rotate": int(result.get("rotate", 0)),
            "orientation_confidence": float(result.get("orientation_conf", 0.0)),
            "script": str(result.get("script", "unknown")),
            "script_confidence": float(result.get("script_conf", 0.0)),
            "available": True,
        }
    except (RuntimeError, pytesseract.TesseractError):
        return {"rotate": 0, "orientation_confidence": 0.0, "script": "unavailable", "script_confidence": 0.0, "available": False}


def _orientation_candidate(gray: np.ndarray, angle: int, osd: dict[str, object]) -> tuple[np.ndarray, dict[str, float | int]]:
    candidate = _rotate_quadrant(gray, angle)
    boxes, coverage = _horizontal_lines(candidate)
    ocr = _quick_ocr(candidate)
    aspect = candidate.shape[0] / max(candidate.shape[1], 1)
    shape_score = 10.0 if aspect >= 1.08 else -8.0 if aspect <= 0.92 else 0.0
    geometry = min(len(boxes), 25) * 1.8 + min(coverage, 0.30) * 70.0
    osd_bonus = 0.0
    if bool(osd["available"]) and int(osd["rotate"]) == angle and float(osd["orientation_confidence"]) >= 5.0:
        osd_bonus = min(15.0, float(osd["orientation_confidence"]))
    return candidate, {
        "total_score": round(geometry + float(ocr["score"]) + shape_score + osd_bonus, 3),
        "geometry_score": round(geometry, 3),
        "horizontal_line_count": len(boxes),
        "line_coverage": round(coverage, 5),
        "ocr_score": round(float(ocr["score"]), 3),
        "ocr_mean_confidence": round(float(ocr["mean_confidence"]), 3),
        "ocr_word_count": int(ocr["word_count"]),
        "ocr_character_count": int(ocr["character_count"]),
        "receipt_keyword_hits": int(ocr["keyword_hits"]),
        "shape_score": shape_score,
        "osd_bonus": round(osd_bonus, 3),
    }


def _orient(gray: np.ndarray) -> tuple[np.ndarray, int, dict[str, object]]:
    osd = _osd(gray)
    candidates, scores = {}, {}
    for angle in ORIENTATION_ANGLES:
        candidates[angle], scores[angle] = _orientation_candidate(gray, angle, osd)
    ranked = sorted(ORIENTATION_ANGLES, key=lambda angle: float(scores[angle]["total_score"]), reverse=True)
    best_angle = ranked[0]
    best, zero = scores[best_angle], scores[0]
    best_margin = float(best["total_score"]) - float(zero["total_score"])
    osd_agrees = bool(osd["available"]) and int(osd["rotate"]) == best_angle and float(osd["orientation_confidence"]) >= 12.0
    selected_angle = best_angle
    if best_angle in (90, 270):
        structural_gain = int(best["horizontal_line_count"]) >= int(zero["horizontal_line_count"]) + 2 or float(best["geometry_score"]) >= float(zero["geometry_score"]) + 8.0
        sufficient_text = int(best["horizontal_line_count"]) >= 3 and int(best["ocr_character_count"]) >= 10
        overwhelming = (
            int(best["horizontal_line_count"]) >= 10
            and int(best["horizontal_line_count"]) >= max(2, int(zero["horizontal_line_count"])) * 2
            and float(best["line_coverage"]) >= float(zero["line_coverage"]) * 2
        )
        if not (best_margin >= ORIENTATION_ROTATE_MARGIN and (sufficient_text or overwhelming) and (structural_gain or osd_agrees or overwhelming)):
            selected_angle = 0
    elif best_angle == 180:
        textual_gain = float(best["ocr_score"]) >= float(zero["ocr_score"]) + 10.0
        sufficient_text = int(best["ocr_character_count"]) >= 20
        if not (best_margin >= ORIENTATION_ROTATE_MARGIN and sufficient_text and (textual_gain or osd_agrees)):
            selected_angle = 0
    selected = scores[selected_angle]
    margin = float(selected["total_score"]) - max(float(scores[a]["total_score"]) for a in ORIENTATION_ANGLES if a != selected_angle)
    opposite_margin = abs(float(selected["total_score"]) - float(scores[{90: 270, 270: 90}[selected_angle]]["total_score"])) if selected_angle in (90, 270) else float("inf")
    review = bool(
        int(selected["horizontal_line_count"]) < 2
        or int(selected["ocr_character_count"]) < 10
        or (selected_angle == 0 and best_angle != 0)
        or (selected_angle != 0 and margin < ORIENTATION_ROTATE_MARGIN)
        or opposite_margin < ORIENTATION_ROTATE_MARGIN
    )
    return candidates[selected_angle], selected_angle, {
        "orientation_scores": {str(angle): scores[angle] for angle in ORIENTATION_ANGLES},
        "orientation_margin": round(margin, 3),
        "orientation_requires_review": review,
        "orientation_best_candidate": best_angle,
        "orientation_method": "text_lines+ocr+shape+osd",
        "osd": osd,
    }


def _resolve_direction(gray: np.ndarray, rotation: int, review: bool) -> tuple[np.ndarray, int, bool, dict[str, object]]:
    current = _quick_ocr(gray)
    opposite_image = _rotate_quadrant(gray, 180)
    opposite = _quick_ocr(opposite_image)
    delta = float(current["score"]) - float(opposite["score"])
    evidence: dict[str, object] = {"applied": rotation in (90, 270) and review, "current": current, "opposite": opposite, "score_delta": round(delta, 3), "flipped_180": False, "decisive": False}
    if rotation not in (90, 270) or not review:
        return gray, rotation, review, evidence
    if delta >= ORIENTATION_ROTATE_MARGIN and (int(current["keyword_hits"]) > int(opposite["keyword_hits"]) or float(current["mean_confidence"]) >= float(opposite["mean_confidence"]) + 10.0):
        evidence["decisive"] = True
        return gray, rotation, False, evidence
    if delta <= -ORIENTATION_ROTATE_MARGIN and (int(opposite["keyword_hits"]) > int(current["keyword_hits"]) or float(opposite["mean_confidence"]) >= float(current["mean_confidence"]) + 10.0):
        evidence.update({"decisive": True, "flipped_180": True})
        return opposite_image, (rotation + 180) % 360, False, evidence
    return gray, rotation, True, evidence


def _perspective_crop(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 145)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:15]:
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        coverage = cv2.contourArea(contour) / max(gray.size, 1)
        if len(polygon) != 4 or not 0.30 <= coverage <= 0.99:
            continue
        points = polygon.reshape(4, 2).astype(np.float32)
        sums, differences = points.sum(axis=1), np.diff(points, axis=1).ravel()
        top_left, bottom_right = points[np.argmin(sums)], points[np.argmax(sums)]
        top_right, bottom_left = points[np.argmin(differences)], points[np.argmax(differences)]
        width = int(max(np.linalg.norm(bottom_right - bottom_left), np.linalg.norm(top_right - top_left)))
        height = int(max(np.linalg.norm(top_right - bottom_right), np.linalg.norm(top_left - bottom_left)))
        if width < 200 or height < 200:
            continue
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(np.array([top_left, top_right, bottom_right, bottom_left]), target)
        return cv2.warpPerspective(gray, matrix, (width, height), borderValue=255), True
    return gray, False


def _content_crop(gray: np.ndarray) -> tuple[np.ndarray, bool, list[int], int]:
    boxes, _ = _horizontal_lines(gray)
    if len(boxes) < 3:
        return gray, False, [0, 0, gray.shape[1], gray.shape[0]], len(boxes)
    ordered = sorted(boxes, key=lambda box: box[1])
    gaps = [ordered[i + 1][1] - (ordered[i][1] + ordered[i][3]) for i in range(len(ordered) - 1)]

    def edge_cut(candidate_gaps: list[int]) -> int:
        positive = [gap for gap in candidate_gaps if gap > 0]
        threshold = max(25.0, (float(np.median(positive)) if positive else 0.0) * 2.5)
        cut = 0
        for index in range(min(max(1, len(ordered) // 6), len(candidate_gaps))):
            if candidate_gaps[index] >= threshold:
                cut = index + 1
        return cut

    leading, trailing = edge_cut(gaps), edge_cut(list(reversed(gaps)))
    core = ordered[leading:len(ordered) - trailing]
    if len(core) < 3:
        core = boxes
    x0, y0 = min(box[0] for box in core), min(box[1] for box in core)
    x1 = max(x + width for x, _, width, _ in core)
    y1 = max(y + height for _, y, _, height in core)
    pad_x, pad_y = max(18, int(gray.shape[1] * 0.045)), max(18, int(gray.shape[0] * 0.035))
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(gray.shape[1], x1 + pad_x), min(gray.shape[0], y1 + pad_y)
    cropped = gray[y0:y1, x0:x1]
    if cropped.shape[0] < 180 or cropped.shape[1] < 180 or cropped.size / max(gray.size, 1) > 0.94:
        return gray, False, [0, 0, gray.shape[1], gray.shape[0]], len(boxes)
    return cropped, True, [x0, y0, x1, y1], len(boxes)


def _skew(gray: np.ndarray) -> tuple[float, int]:
    binary = cv2.threshold(_normalize_illumination(gray), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold=100, minLineLength=max(60, gray.shape[1] // 5), maxLineGap=20)
    if lines is None:
        return 0.0, 0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if -7 <= angle <= 7:
            angles.append(angle)
    if len(angles) < 5:
        return 0.0, len(angles)
    median = float(np.median(angles))
    return (median if abs(median) >= 0.5 else 0.0), len(angles)


def _rotate_bound(gray: np.ndarray, angle: float) -> np.ndarray:
    if angle == 0:
        return gray
    height, width = gray.shape
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = int(height * sine + width * cosine), int(height * cosine + width * sine)
    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]
    return cv2.warpAffine(gray, matrix, (new_width, new_height), flags=cv2.INTER_CUBIC, borderValue=255)


class ImageProcessor:
    """Produce an upright, restored receipt image with auditable evidence."""

    def __init__(self, max_dimension: int = 2200) -> None:
        self.max_dimension = max_dimension

    def process(self, content: bytes) -> ProcessedImage:
        original = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if original is None:
            raise ValueError("The uploaded file is not a valid image.")
        working = self._resize(original)
        input_gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
        input_blur, input_contrast, input_noise = _blur(input_gray), _contrast(input_gray), _noise_sigma(input_gray)

        perspective, perspective_applied = _perspective_crop(input_gray)
        _, rotation, orientation = _orient(perspective)
        oriented = _rotate_quadrant(perspective, rotation)
        receipt_crop, crop_applied, crop_bbox, crop_support = _content_crop(oriented)
        illumination = _normalize_illumination(receipt_crop)
        normalized_noise = _noise_sigma(illumination)
        if normalized_noise >= 3.5:
            denoise_strength = float(np.clip(normalized_noise * 0.70, 4.0, 11.0))
            denoised = cv2.fastNlMeansDenoising(illumination, None, denoise_strength, 7, 21)
            denoise_method = "fast_non_local_means"
        else:
            denoised, denoise_strength, denoise_method = illumination.copy(), 0.0, "not_required"
        pre_deblur = _blur(denoised)
        if pre_deblur < 180:
            deblur_strength = 0.85 if pre_deblur < 80 else 0.50
            smooth = cv2.GaussianBlur(denoised, (0, 0), 1.15)
            deblurred = cv2.addWeighted(denoised, 1.0 + deblur_strength, smooth, -deblur_strength, 0)
            deblur_method = "controlled_unsharp_mask"
        else:
            deblurred, deblur_strength, deblur_method = denoised.copy(), 0.0, "not_required"
        skew, skew_support = _skew(deblurred)
        deskewed = _rotate_bound(deblurred, -skew)
        clahe_clip = 2.2 if _contrast(deskewed) < 90 else 1.6
        display = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(deskewed)

        display, rotation, review, direction = _resolve_direction(display, rotation, bool(orientation["orientation_requires_review"]))
        if bool(direction["flipped_180"]):
            oriented = _rotate_quadrant(oriented, 180)
            receipt_crop = _rotate_quadrant(receipt_crop, 180)
            illumination = _rotate_quadrant(illumination, 180)
            denoised = _rotate_quadrant(denoised, 180)
            deblurred = _rotate_quadrant(deblurred, 180)
            deskewed = _rotate_quadrant(deskewed, 180)
        orientation["orientation_requires_review"] = review
        orientation["orientation_post_restoration"] = direction
        if bool(direction["decisive"]):
            orientation["orientation_initial_margin"] = orientation["orientation_margin"]
            orientation["orientation_margin"] = round(abs(float(direction["score_delta"])), 3)
            orientation["orientation_method"] = str(orientation["orientation_method"]) + "+post_restoration_180_check"

        output_contrast = _contrast(display)
        if output_contrast < 80:
            ocr_image = cv2.adaptiveThreshold(display, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, _odd_kernel(min(display.shape[:2]) // 16, 31, 101), 13)
            ocr_variant = "adaptive_binary"
        else:
            ocr_image, ocr_variant = display.copy(), "enhanced_grayscale"
        quality = ImageQuality(
            blur_score=round(input_blur, 2), brightness=round(float(input_gray.mean()), 2),
            contrast=round(float(input_gray.std()), 2), skew_degrees=round(float(-skew), 2),
        )
        transformations: dict[str, object] = {
            "perspective_applied": perspective_applied,
            "content_crop_applied": crop_applied,
            "content_crop_bbox": crop_bbox,
            "content_crop_line_support": crop_support,
            "rotation_degrees": rotation,
            "normalized_orientation_degrees": 0,
            "deskew_degrees": round(float(-skew), 3),
            "deskew_line_support": skew_support,
            "denoise_method": denoise_method,
            "denoise_strength": round(denoise_strength, 3),
            "deblur_method": deblur_method,
            "deblur_strength": round(deblur_strength, 3),
            "clahe_clip_limit": clahe_clip,
            "ocr_variant": ocr_variant,
            "input_noise_sigma": round(input_noise, 3),
            "normalized_noise_sigma": round(normalized_noise, 3),
            "input_blur_score": round(input_blur, 3),
            "output_blur_score": round(_blur(display), 3),
            "input_contrast": round(input_contrast, 3),
            "output_contrast": round(output_contrast, 3),
            "contrast_gain": round(output_contrast / max(input_contrast, 1e-6), 3),
            **orientation,
        }
        stages = {
            "input": input_gray, "perspective_corrected": perspective, "oriented": oriented,
            "receipt_crop": receipt_crop, "illumination_normalized": illumination,
            "denoised": denoised, "deblurred": deblurred, "deskewed": deskewed,
            "ocr_ready_0deg": display, "ocr_input": ocr_image,
        }
        return ProcessedImage(original, ocr_image, quality, display, transformations, stages)

    def _resize(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        scale = min(1.0, self.max_dimension / max(height, width))
        if scale == 1.0:
            return image
        return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
