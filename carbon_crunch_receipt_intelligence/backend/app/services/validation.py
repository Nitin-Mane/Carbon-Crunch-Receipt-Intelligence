"""Consistency and financial validation.

Checks report facts about the extracted data; they never mutate it. Forcing
a receipt to "balance" by silently rewriting an observed price or total
would hide a real extraction error behind a fabricated one -- the honest
outcome is a failed, visible check.
"""
from __future__ import annotations

from decimal import Decimal

from app.domain.models import ReceiptItem, ValidationCheck
from app.services.parsing import ParsedFields


class ReceiptValidationService:
    def validate(self, fields: ParsedFields, items: list[ReceiptItem]) -> list[ValidationCheck]:
        checks: list[ValidationCheck] = []
        checks.append(self._duplicate_items_check(items))
        item_total_check = self._item_total_check(fields, items)
        if item_total_check is not None:
            checks.append(item_total_check)
        return checks

    @staticmethod
    def _duplicate_items_check(items: list[ReceiptItem]) -> ValidationCheck:
        seen: dict[tuple[str, float], int] = {}
        for item in items:
            key = (item.name.strip().lower(), round(item.price, 2))
            seen[key] = seen.get(key, 0) + 1
        duplicates = [f"{name} x{count}" for (name, _price), count in seen.items() if count > 1]
        passed = not duplicates
        return ValidationCheck(
            code="duplicate_items",
            passed=passed,
            message="No duplicate items detected" if passed else f"Duplicate items detected: {', '.join(duplicates)}",
            severity="info" if passed else "warning",
            details={"duplicates": duplicates},
        )

    @staticmethod
    def _item_total_check(fields: ParsedFields, items: list[ReceiptItem]) -> ValidationCheck | None:
        if fields.total_amount is None or not items:
            return None
        item_sum = sum((Decimal(str(item.price)) for item in items), Decimal("0"))
        tolerance = max(Decimal("0.05"), fields.total_amount * Decimal("0.02"))
        difference = abs(item_sum - fields.total_amount)
        passed = difference <= tolerance
        return ValidationCheck(
            code="item_total_matches_receipt_total",
            passed=passed,
            message=(
                "Item sum matches the receipt total"
                if passed
                else f"Item sum {item_sum} does not match receipt total {fields.total_amount} (difference {difference})"
            ),
            severity="info" if passed else "warning",
            details={
                "item_sum": str(item_sum),
                "receipt_total": str(fields.total_amount),
                "difference": str(difference),
                "tolerance": str(tolerance),
            },
        )
