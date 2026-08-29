from pathlib import Path

import pytest

from app.domain.models import OCRToken
from app.services.sequence_labeling import (
    CrfSequenceLabeler,
    build_crf,
    save_crf_artifact,
    token_features,
)


def receipt_tokens() -> list[OCRToken]:
    return [
        OCRToken(text="TOTAL", confidence=88, left=10, top=80, width=45, height=10),
        OCRToken(text="12.50", confidence=92, left=130, top=80, width=40, height=10),
    ]


def test_token_features_include_literal_layout_and_neighbor_evidence() -> None:
    features = token_features(receipt_tokens(), 0, image_width=200, image_height=100)

    assert features["bias"] == 1.0
    assert features["token.lower"] == "total"
    assert features["is_amount"] is False
    assert features["relative_y"] == pytest.approx(0.8)
    assert features["next.is_amount"] is True


def test_crf_artifact_round_trips_labels_and_marginal_probabilities(tmp_path: Path) -> None:
    sequences = [
        receipt_tokens(),
        [
            OCRToken(text="CARBON", confidence=95, left=10, top=5, width=60, height=10),
            OCRToken(text="SHOP", confidence=94, left=75, top=5, width=45, height=10),
        ],
    ]
    labels = [["TOTAL", "TOTAL"], ["STORE", "STORE"]]
    model = build_crf(sequences, labels, image_sizes=[(200, 100), (200, 100)])
    artifact_path = tmp_path / "receipt_fields_crf.joblib"
    save_crf_artifact(
        artifact_path,
        model,
        split_manifest_sha256="abc123",
        label_counts={"STORE": 2, "TOTAL": 2, "DATE": 0, "ITEM": 0, "ITEM_PRICE": 0, "O": 0},
    )

    labeler = CrfSequenceLabeler.load(artifact_path)
    predictions = labeler.predict(receipt_tokens(), image_size=(200, 100))

    assert len(predictions) == 2
    assert all(prediction.label in {"STORE", "DATE", "ITEM", "ITEM_PRICE", "TOTAL", "O"} for prediction in predictions)
    assert all(0.0 <= prediction.probability <= 1.0 for prediction in predictions)
    assert labeler.metadata["split_manifest_sha256"] == "abc123"


def test_missing_crf_artifact_reports_degraded_readiness(tmp_path: Path) -> None:
    labeler = CrfSequenceLabeler.load_optional(tmp_path / "missing.joblib")

    assert labeler is None
