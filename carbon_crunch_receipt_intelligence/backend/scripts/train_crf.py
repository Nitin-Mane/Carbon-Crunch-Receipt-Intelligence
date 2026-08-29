"""Train the receipt-specific CRF field-labeling model from weak labels.

No independent, human-labeled per-token ground truth exists for this
dataset. Weak labels are derived from notebook 06's rule-based extraction
evidence (bounding boxes for store name, date, total, and items), gated to
only the *high-precision* subset (`requires_review is False`) so noisy or
uncertain extractions do not poison training. Every printed metric this
script reports is explicitly a weak-label agreement number, not ground-truth
accuracy -- see AGENTS.md.

Usage:
    conda run -n project python backend/scripts/train_crf.py --project-root .. \
        --output backend/app/models/receipt_fields_crf.joblib
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.domain.models import OCRToken  # noqa: E402
from app.services.ocr import TesseractOCR  # noqa: E402
from app.services.sequence_labeling import (  # noqa: E402
    LABELS,
    build_crf,
    save_crf_artifact,
)

AMOUNT_PATTERN = re.compile(r"^-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})$|^-?\d+[.,]\d{2}$")


def _is_amount(text: str) -> bool:
    return bool(AMOUNT_PATTERN.match(text.strip().strip("$RM€£").strip()))


def _first_bbox(evidence: object) -> tuple[int, int, int, int] | None:
    """Evidence is a list of dicts for store/date/total and a single dict for
    items; only some entries carry a "bbox" (e.g. total's rejected-candidate
    and cross-check entries do not)."""
    if isinstance(evidence, dict):
        evidence = [evidence]
    if not isinstance(evidence, list):
        return None
    for entry in evidence:
        if isinstance(entry, dict) and "bbox" in entry and entry["bbox"]:
            return tuple(entry["bbox"])  # type: ignore[return-value]
    return None


def _token_center_within(token: OCRToken, bbox: tuple[int, int, int, int], margin: int = 4) -> bool:
    x1, y1, x2, y2 = bbox
    center_x = token.left + token.width / 2
    center_y = token.top + token.height / 2
    return (x1 - margin) <= center_x <= (x2 + margin) and (y1 - margin) <= center_y <= (y2 + margin)


def weak_labels_for_receipt(receipt: dict, tokens: list[OCRToken]) -> list[str]:
    labels = ["O"] * len(tokens)

    store = receipt["store_name"]
    if not store["requires_review"]:
        bbox = _first_bbox(store["evidence"])
        if bbox is not None:
            for index, token in enumerate(tokens):
                if _token_center_within(token, bbox):
                    labels[index] = "STORE"

    date = receipt["date"]
    if not date["requires_review"]:
        bbox = _first_bbox(date["evidence"])
        if bbox is not None:
            for index, token in enumerate(tokens):
                if _token_center_within(token, bbox):
                    labels[index] = "DATE"

    total = receipt["total_amount"]
    if not total["requires_review"]:
        bbox = _first_bbox(total["evidence"])
        if bbox is not None:
            for index, token in enumerate(tokens):
                if _token_center_within(token, bbox):
                    labels[index] = "TOTAL"

    for item in receipt["items"]:
        if item["requires_review"]:
            continue
        bbox = _first_bbox(item["evidence"])
        if bbox is None:
            continue
        for index, token in enumerate(tokens):
            if labels[index] != "O":
                continue
            if _token_center_within(token, bbox):
                labels[index] = "ITEM_PRICE" if _is_amount(token.text) else "ITEM"

    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    pipeline_dir = project_root / "outputs" / "notebook_pipeline"
    splits_path = pipeline_dir / "manifests" / "dataset_splits.json"
    manifest_path = pipeline_dir / "manifests" / "preprocessing_manifest.json"
    receipts_path = pipeline_dir / "extracted" / "receipts.json"

    splits_bytes = splits_path.read_bytes()
    split_manifest_sha256 = hashlib.sha256(splits_bytes).hexdigest()
    split_by_file = {row["source_file"]: row["split"] for row in json.loads(splits_bytes)["receipts"]}

    manifest = {row["source_file"]: row for row in json.loads(manifest_path.read_text(encoding="utf-8"))}
    receipts = json.loads(receipts_path.read_text(encoding="utf-8"))

    ocr = TesseractOCR()
    sequences: dict[str, list[list[OCRToken]]] = {"train": [], "validation": [], "test": []}
    label_sequences: dict[str, list[list[str]]] = {"train": [], "validation": [], "test": []}
    image_sizes: dict[str, list[tuple[int, int]]] = {"train": [], "validation": [], "test": []}
    label_counts: Counter[str] = Counter({label: 0 for label in LABELS})

    for index, receipt in enumerate(receipts, start=1):
        source_file = receipt["source_file"]
        split = split_by_file.get(source_file)
        if split not in sequences:
            continue
        manifest_row = manifest.get(source_file)
        if manifest_row is None:
            continue
        image_path = project_root / manifest_row["processed_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        result = ocr.recognize(image)
        if not result.tokens:
            continue
        labels = weak_labels_for_receipt(receipt, result.tokens)
        height, width = image.shape[:2]

        sequences[split].append(result.tokens)
        label_sequences[split].append(labels)
        image_sizes[split].append((width, height))
        for label in labels:
            label_counts[label] += 1

        if index % 50 == 0 or index == len(receipts):
            print(f"Processed {index}/{len(receipts)} receipts for weak-label CRF training")

    print(f"Train sequences: {len(sequences['train'])}, validation: {len(sequences['validation'])}, test: {len(sequences['test'])}")
    print(f"Weak label counts (train+val+test tokens): {dict(label_counts)}")

    model = build_crf(sequences["train"], label_sequences["train"], image_sizes["train"])

    train_label_counts: Counter[str] = Counter({label: 0 for label in LABELS})
    for labels in label_sequences["train"]:
        for label in labels:
            train_label_counts[label] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_crf_artifact(
        args.output,
        model,
        split_manifest_sha256=split_manifest_sha256,
        label_counts=dict(train_label_counts),
    )
    print(f"CRF artifact written to: {args.output}")

    def weak_label_agreement(split_name: str) -> float | None:
        seqs, labs, sizes = sequences[split_name], label_sequences[split_name], image_sizes[split_name]
        if not seqs:
            return None
        correct, total = 0, 0
        for tokens, gold, size in zip(seqs, labs, sizes):
            from app.services.sequence_labeling import sequence_features

            predicted = model.predict_single(sequence_features(tokens, size))
            for predicted_label, gold_label in zip(predicted, gold):
                total += 1
                if predicted_label == gold_label:
                    correct += 1
        return round(correct / total, 4) if total else None

    for split_name in ("train", "validation", "test"):
        agreement = weak_label_agreement(split_name)
        label = "weak-label agreement (not ground-truth accuracy)"
        print(f"{split_name}: {label} = {agreement}")


if __name__ == "__main__":
    main()
