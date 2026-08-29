"""Receipt-specific CRF sequence labeling.

Labels tokens as STORE, DATE, ITEM, ITEM_PRICE, TOTAL, or O using
`sklearn-crfsuite`. This is deliberately not generic POS tagging: features
are receipt-specific (amount/date shape, layout position, keyword context)
and the label set only covers the fields this application needs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sklearn_crfsuite

from app.domain.models import OCRToken

LABELS = ["STORE", "DATE", "ITEM", "ITEM_PRICE", "TOTAL", "O"]

_AMOUNT_PATTERN = re.compile(r"^-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})$|^-?\d+[.,]\d{2}$")
_DATE_PATTERN = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
_TOTAL_KEYWORDS = {"total", "subtotal", "grandtotal", "amountdue", "nettotal", "balance"}
_STORE_KEYWORDS = {
    "sdn", "bhd", "ltd", "llc", "inc", "enterprise", "trading",
    "restaurant", "market", "mart", "pharmacy", "sdn.", "co.",
}


def _is_amount(text: str) -> bool:
    cleaned = text.strip().strip("$RM€£").strip()
    return bool(_AMOUNT_PATTERN.match(cleaned))


def _is_date_like(text: str) -> bool:
    return bool(_DATE_PATTERN.search(text))


def _shape(text: str) -> str:
    mapped = []
    for character in text:
        if character.isdigit():
            mapped.append("d")
        elif character.isupper():
            mapped.append("X")
        elif character.islower():
            mapped.append("x")
        else:
            mapped.append(character)
    collapsed: list[str] = []
    for character in mapped:
        if not collapsed or collapsed[-1] != character:
            collapsed.append(character)
    return "".join(collapsed)


def _normalized_confidence(confidence: float) -> float:
    value = confidence / 100.0 if confidence > 1.0 else confidence
    return max(0.0, min(1.0, value))


def token_features(
    tokens: list[OCRToken], index: int, image_width: int, image_height: int
) -> dict[str, Any]:
    token = tokens[index]
    text = token.text
    lowered = text.lower()
    stripped_word = re.sub(r"[^a-z]", "", lowered)
    width = max(1, image_width)
    height = max(1, image_height)

    features: dict[str, Any] = {
        "bias": 1.0,
        "token.lower": lowered,
        "token.shape": _shape(text),
        "token.isupper": text.isupper(),
        "token.isdigit": text.isdigit(),
        "token.length": len(text),
        "is_amount": _is_amount(text),
        "is_date_like": _is_date_like(text),
        "has_currency_symbol": bool(re.search(r"[$€£]|\bRM\b|\bMYR\b|\bUSD\b", text, re.I)),
        "relative_x": token.left / width,
        "relative_y": token.top / height,
        "line": token.line,
        "confidence": _normalized_confidence(token.confidence),
        "keyword.total": stripped_word in _TOTAL_KEYWORDS,
        "keyword.store": stripped_word in _STORE_KEYWORDS,
    }

    if index > 0:
        previous = tokens[index - 1]
        features["previous.lower"] = previous.text.lower()
        features["previous.is_amount"] = _is_amount(previous.text)
    else:
        features["BOS"] = True

    if index < len(tokens) - 1:
        following = tokens[index + 1]
        features["next.lower"] = following.text.lower()
        features["next.is_amount"] = _is_amount(following.text)
    else:
        features["EOS"] = True

    return features


def sequence_features(
    tokens: list[OCRToken], image_size: tuple[int, int]
) -> list[dict[str, Any]]:
    width, height = image_size
    return [token_features(tokens, index, width, height) for index in range(len(tokens))]


def build_crf(
    sequences: list[list[OCRToken]],
    labels: list[list[str]],
    image_sizes: list[tuple[int, int]],
    **crf_params: Any,
) -> sklearn_crfsuite.CRF:
    x_train = [
        sequence_features(tokens, size) for tokens, size in zip(sequences, image_sizes)
    ]
    params: dict[str, Any] = {
        "algorithm": "lbfgs",
        "c1": 0.1,
        "c2": 0.1,
        "max_iterations": 100,
        "all_possible_transitions": True,
    }
    params.update(crf_params)
    model = sklearn_crfsuite.CRF(**params)
    model.fit(x_train, labels)
    return model


def save_crf_artifact(
    path: Path,
    model: sklearn_crfsuite.CRF,
    *,
    split_manifest_sha256: str,
    label_counts: dict[str, int],
    feature_schema_version: str = "1",
) -> None:
    artifact = {
        "model": model,
        "feature_schema_version": feature_schema_version,
        "labels": LABELS,
        "split_manifest_sha256": split_manifest_sha256,
        "label_counts": label_counts,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(artifact, tmp_path)
    tmp_path.replace(path)


@dataclass
class LabeledToken:
    token: OCRToken
    label: str
    probability: float


class CrfSequenceLabeler:
    """Loads a trained CRF artifact and labels token sequences.

    Weak-label provenance: the artifact this loads is trained on evidence
    derived from notebook 06's rule-based extraction, not independently
    verified per-token ground truth (none exists for this dataset). Metadata
    on the loaded artifact records that scope explicitly rather than letting
    a caller mistake CRF agreement for verified accuracy.
    """

    def __init__(self, model: sklearn_crfsuite.CRF, metadata: dict[str, Any]) -> None:
        self.model = model
        self.metadata = metadata

    @classmethod
    def load(cls, path: Path) -> "CrfSequenceLabeler":
        artifact = joblib.load(path)
        metadata = {key: value for key, value in artifact.items() if key != "model"}
        return cls(model=artifact["model"], metadata=metadata)

    @classmethod
    def load_optional(cls, path: Path) -> "CrfSequenceLabeler | None":
        """Return None (degraded readiness) rather than raising when the
        artifact is absent -- the health endpoint reports this explicitly so
        a missing model never silently pretends to be a working one."""
        if not path.exists():
            return None
        try:
            return cls.load(path)
        except Exception:
            return None

    def predict(
        self, tokens: list[OCRToken], image_size: tuple[int, int]
    ) -> list[LabeledToken]:
        if not tokens:
            return []
        features = sequence_features(tokens, image_size)
        labels = self.model.predict_single(features)
        marginals = self.model.predict_marginals_single(features)
        return [
            LabeledToken(
                token=token,
                label=label,
                probability=float(marginal.get(label, 0.0)),
            )
            for token, label, marginal in zip(tokens, labels, marginals)
        ]
