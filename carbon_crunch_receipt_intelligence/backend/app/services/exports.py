import csv
import io
import json

from openpyxl import Workbook

from app.domain.models import ReceiptRecord


class ExportService:
    COLUMNS = (
        "id",
        "source_file",
        "store_name",
        "date",
        "items",
        "total_amount",
        "currency",
        "ocr_confidence",
        "processing_ms",
        "warnings",
    )

    def render(self, format_name: str, records: list[ReceiptRecord]) -> tuple[bytes, str, str]:
        if format_name == "json":
            data = json.dumps([record.model_dump(mode="json") for record in records], indent=2, ensure_ascii=False)
            return data.encode("utf-8"), "application/json", "carbon-crunch-receipts.json"
        rows = [self._row(record) for record in records]
        if format_name == "csv":
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=self.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            return output.getvalue().encode("utf-8-sig"), "text/csv", "carbon-crunch-receipts.csv"
        if format_name == "xlsx":
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Receipts"
            sheet.append(self.COLUMNS)
            for row in rows:
                sheet.append([row[column] for column in self.COLUMNS])
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            output = io.BytesIO()
            workbook.save(output)
            return (
                output.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "carbon-crunch-receipts.xlsx",
            )
        raise ValueError("Export format must be json, csv, or xlsx.")

    @staticmethod
    def _row(record: ReceiptRecord) -> dict[str, str | float | int | None]:
        return {
            "id": record.id,
            "source_file": record.source_file,
            "store_name": record.store_name.value,
            "date": record.date.value,
            "items": "; ".join(f"{item.name}: {item.price:.2f}" for item in record.items),
            "total_amount": record.total_amount.value,
            "currency": record.currency,
            "ocr_confidence": record.ocr_confidence,
            "processing_ms": record.processing_ms,
            "warnings": "; ".join(record.warnings),
        }

