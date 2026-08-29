import hashlib
import re
from datetime import datetime

from app.domain.models import (
    ConfidenceField,
    ImageQuality,
    OCRToken,
    ReceiptItem,
    ReceiptRecord,
)
from app.services.parsing import DateParser


AMOUNT = r"(?:[$€£]|RM\s*)?(-?\d{1,6}[.,]\d{2})"
NON_ITEM_WORDS = re.compile(
    r"\b(total|subtotal|tax|cash|change|tender|discount|balance|amount|rounding|service)\b",
    re.IGNORECASE,
)
MONTH_NAME_DATE = re.compile(
    r"\b\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{2,4}\b",
    re.IGNORECASE,
)


def rows_from_tokens(tokens: list[OCRToken], y_tolerance_ratio: float = 0.6) -> list[str]:
    """Reconstruct printed rows from token geometry rather than trusting
    Tesseract's own line/paragraph grouping alone. A left-aligned item name
    and its right-aligned price are frequently split across two of
    Tesseract's own "lines" when there is a wide gap between them -- the
    same bbox/reading-order reconstruction problem found and fixed for the
    research notebooks' line detector, here applied to word-level tokens
    grouped by vertical-center proximity instead."""
    if not tokens:
        return []
    heights = sorted(max(1, token.height) for token in tokens)
    median_height = heights[len(heights) // 2]
    tolerance = max(6.0, median_height * y_tolerance_ratio)
    ordered = sorted(tokens, key=lambda token: (token.top, token.left))

    rows: list[list[OCRToken]] = []
    for token in ordered:
        center = token.top + token.height / 2
        placed = False
        for row in rows:
            row_center = sum(member.top + member.height / 2 for member in row) / len(row)
            if abs(center - row_center) <= tolerance:
                row.append(token)
                placed = True
                break
        if not placed:
            rows.append([token])

    for row in rows:
        row.sort(key=lambda member: member.left)
    rows.sort(key=lambda row: min(member.top for member in row))
    return [re.sub(r"\s+", " ", " ".join(member.text for member in row)).strip() for row in rows]


class ReceiptExtractionService:
    """Convert OCR text into conservative, confidence-aware receipt fields."""

    def __init__(self, low_confidence_threshold: float = 0.70) -> None:
        self.threshold = low_confidence_threshold
        self._date_parser = DateParser()

    def extract(
        self,
        tokens: list[OCRToken],
        raw_text: str,
        quality: ImageQuality,
        source_file: str,
        processing_ms: int,
    ) -> ReceiptRecord:
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines() if line.strip()]
        rows = [row for row in rows_from_tokens(tokens) if row] or lines
        ocr_confidence = self._ocr_confidence(tokens)
        vendor = self._vendor(lines, ocr_confidence)
        date = self._date(lines, ocr_confidence)
        total = self._total(rows, ocr_confidence)
        items = self._items(rows, ocr_confidence)
        warnings = [
            f"{name}_requires_review"
            for name, field in (("store_name", vendor), ("date", date), ("total_amount", total))
            if field.low_confidence
        ]

        return ReceiptRecord(
            id=hashlib.sha256(f"{source_file}\n{raw_text}".encode("utf-8")).hexdigest()[:16],
            source_file=source_file,
            store_name=vendor,
            date=date,
            items=items,
            total_amount=total,
            currency=self._currency(raw_text),
            ocr_confidence=ocr_confidence,
            raw_text=raw_text,
            quality=quality,
            processing_ms=processing_ms,
            warnings=warnings,
        )

    def _field(self, value: str | float | None, confidence: float) -> ConfidenceField:
        confidence = round(max(0.0, min(1.0, confidence)), 3)
        return ConfidenceField(
            value=value,
            confidence=confidence,
            low_confidence=value is None or confidence < self.threshold,
        )

    @staticmethod
    def _ocr_confidence(tokens: list[OCRToken]) -> float:
        usable = [token.confidence for token in tokens if token.text.strip() and token.confidence >= 0]
        return round(sum(usable) / len(usable) / 100, 3) if usable else 0.0

    def _vendor(self, lines: list[str], ocr_confidence: float) -> ConfidenceField:
        blocked = re.compile(r"^(receipt|invoice|tax invoice|thank you|welcome)$", re.IGNORECASE)
        value = next(
            (
                line[:80]
                for line in lines[:8]
                if len(re.findall(r"[A-Za-z]", line)) >= 3
                and not blocked.match(line)
                and not re.search(r"\b(total|date|cashier|tel|phone)\b", line, re.IGNORECASE)
            ),
            None,
        )
        return self._field(value, min(0.98, ocr_confidence + 0.05) if value else 0.0)

    def _date(self, lines: list[str], ocr_confidence: float) -> ConfidenceField:
        patterns = (
            (r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", ("%d/%m/%Y", "%m/%d/%Y")),
            (r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2})\b", ("%m/%d/%y", "%d/%m/%y")),
            (r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", ("%Y-%m-%d",)),
        )
        for line in lines:
            for pattern, formats in patterns:
                match = re.search(pattern, line)
                if not match:
                    continue
                candidate = match.group(0).replace("-", "/") if "%Y-%m-%d" not in formats else match.group(0)
                for date_format in formats:
                    try:
                        parsed = datetime.strptime(candidate, date_format)
                        return self._field(parsed.date().isoformat(), min(0.99, ocr_confidence + 0.08))
                    except ValueError:
                        continue
        # Numeric slash/dash formats above cover most receipts; a month-name
        # date ("14 Mar 2018") never matches them, so `DateParser` (backed by
        # `dateparser`) is tried only on lines that already look date-shaped,
        # to avoid it guessing a date out of unrelated digit-heavy text.
        for line in lines:
            match = MONTH_NAME_DATE.search(line)
            if not match:
                continue
            # Pass only the matched date span, not the whole noisy OCR line --
            # dateparser can fail to parse a clean date when trailing
            # unrelated text (garbled digits, punctuation) follows it.
            parsed = self._date_parser.parse(match.group(0))
            if parsed is None:
                continue
            try:
                if int(parsed[:4]) > datetime.now().year:
                    continue
            except ValueError:
                continue
            return self._field(parsed, min(0.95, ocr_confidence + 0.05))
        return self._field(None, 0.0)

    def _total(self, lines: list[str], ocr_confidence: float) -> ConfidenceField:
        candidates: list[tuple[int, float]] = []
        for line in lines:
            lower = line.lower()
            if "subtotal" in lower or not re.search(r"\b(total|amount due|balance due)\b", lower):
                continue
            amounts = re.findall(AMOUNT, line, re.IGNORECASE)
            if amounts:
                priority = 3 if re.match(r"^\s*(grand\s+)?total\b", lower) else 2
                candidates.append((priority, float(amounts[-1].replace(",", "."))))
        if not candidates:
            return self._field(None, 0.0)
        value = max(candidates, key=lambda candidate: candidate[0])[1]
        return self._field(value, min(0.99, ocr_confidence + 0.07))

    @staticmethod
    def _items(lines: list[str], ocr_confidence: float) -> list[ReceiptItem]:
        items: list[ReceiptItem] = []
        pattern = re.compile(rf"^(.*?[A-Za-z][A-Za-z0-9 '&/().-]*?)\s+{AMOUNT}\s*[A-Z]?$", re.IGNORECASE)
        for line in lines:
            if NON_ITEM_WORDS.search(line):
                continue
            match = pattern.match(line)
            if not match:
                continue
            name = re.sub(r"\s+", " ", match.group(1)).strip(" -:")
            if len(name) < 2:
                continue
            items.append(
                ReceiptItem(name=name, price=float(match.group(2).replace(",", ".")), confidence=round(ocr_confidence, 3))
            )
        return items

    @staticmethod
    def _currency(text: str) -> str | None:
        upper = text.upper()
        if re.search(r"\bRM\s*\d", upper):
            return "MYR"
        if "€" in text:
            return "EUR"
        if "£" in text:
            return "GBP"
        if "$" in text or re.search(r"\b(USD|WAL-?MART|DOLLAR)\b", upper):
            return "USD"
        return None

