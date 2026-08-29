from __future__ import annotations

import os
from pathlib import Path
import re

import cv2
import numpy as np

from app.domain.models import ImageAssets


SAFE_RECEIPT_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class ArtifactRepository:
    """Persist receipt images under a configured directory with atomic writes."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = artifact_dir.resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def save_images(
        self,
        receipt_id: str,
        original: np.ndarray,
        processed: np.ndarray,
    ) -> ImageAssets:
        if not SAFE_RECEIPT_ID.fullmatch(receipt_id):
            raise ValueError("Unsafe receipt identifier.")
        receipt_dir = (self.artifact_dir / receipt_id).resolve()
        if receipt_dir.parent != self.artifact_dir:
            raise ValueError("Unsafe receipt identifier.")
        receipt_dir.mkdir(parents=True, exist_ok=True)

        original_path = receipt_dir / "original.png"
        processed_path = receipt_dir / "processed.png"
        self._write_png(original_path, original)
        self._write_png(processed_path, processed)
        return ImageAssets(
            original=str(original_path),
            processed=str(processed_path),
        )

    @staticmethod
    def _write_png(path: Path, image: np.ndarray) -> None:
        encoded, payload = cv2.imencode(".png", image)
        if not encoded:
            raise ValueError(f"Unable to encode image artifact: {path.name}")
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary.write_bytes(payload.tobytes())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
