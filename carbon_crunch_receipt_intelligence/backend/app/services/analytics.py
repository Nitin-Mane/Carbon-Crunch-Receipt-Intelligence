from collections import defaultdict

from app.core.config import Settings
from app.domain.models import ReceiptRecord


class AnalyticsService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def summary(self, records: list[ReceiptRecord]) -> dict:
        spend_by_store: dict[str, float] = defaultdict(float)
        spend_by_currency: dict[str, float] = defaultdict(float)
        totals = []
        confidence = []
        low_confidence_fields = 0
        for record in records:
            store = str(record.store_name.value or "Unknown store")
            if record.total_amount.value is not None:
                amount = float(record.total_amount.value)
                spend_by_store[store] += amount
                spend_by_currency[record.currency or "UNKNOWN"] += amount
                totals.append(amount)
            confidence.append(record.ocr_confidence)
            low_confidence_fields += sum(
                field.low_confidence for field in (record.store_name, record.date, record.total_amount)
            )

        usd_converted_total = 0.0
        usd_converted_count = 0
        usd_excluded_count = 0
        usd_review_pending_count = 0
        for record in records:
            if record.total_amount.value is None:
                continue
            if record.total_amount.low_confidence:
                usd_review_pending_count += 1
                continue
            conversion = record.currency_conversion
            if conversion is not None and conversion.converted and conversion.usd_amount is not None:
                usd_converted_total += float(conversion.usd_amount)
                usd_converted_count += 1
            else:
                usd_excluded_count += 1

        paper_baseline = len(records) * self.settings.paper_receipt_kg_co2e
        processing_hours = sum(record.processing_ms for record in records) / 3_600_000
        processing_kg = (
            processing_hours
            * self.settings.device_power_watts
            / 1000
            * self.settings.grid_kg_co2e_per_kwh
        )
        currencies = sorted(spend_by_currency)
        return {
            "transactions": len(records),
            "total_spend": round(sum(totals), 2),
            "detected_total_count": len(totals),
            "spend_by_currency": {
                key: round(spend_by_currency[key], 2) for key in currencies
            },
            "has_mixed_currencies": len(currencies) > 1,
            "financial_note": (
                "Amounts are grouped by currency. The total_spend field is a raw compatibility sum "
                "and must not be used as an accounting total when currencies are mixed."
            ),
            "spend_by_store": {key: round(value, 2) for key, value in sorted(spend_by_store.items())},
            "usd_summary": {
                "converted_total": round(usd_converted_total, 2),
                "converted_count": usd_converted_count,
                "excluded_count": usd_excluded_count,
                "review_pending_count": usd_review_pending_count,
                "note": (
                    "converted_total only includes ACCEPTED-confidence totals with a successful "
                    "currency conversion; review_pending_count and excluded_count are kept out of it "
                    "deliberately rather than estimated."
                ),
            },
            "average_ocr_confidence": round(sum(confidence) / len(confidence), 3) if confidence else 0.0,
            "low_confidence_fields": low_confidence_fields,
            "average_processing_ms": round(sum(r.processing_ms for r in records) / len(records)) if records else 0,
            "sustainability": {
                "methodology": "modeled_estimate",
                "paper_baseline_kg_co2e": round(paper_baseline, 6),
                "processing_kg_co2e": round(processing_kg, 6),
                "net_avoided_kg_co2e": round(max(0.0, paper_baseline - processing_kg), 6),
                "assumptions": {
                    "paper_receipt_kg_co2e": self.settings.paper_receipt_kg_co2e,
                    "device_power_watts": self.settings.device_power_watts,
                    "grid_kg_co2e_per_kwh": self.settings.grid_kg_co2e_per_kwh,
                },
            },
        }
