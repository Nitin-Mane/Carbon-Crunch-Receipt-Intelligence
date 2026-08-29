from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
from typing import Any

import requests

from app.domain.models import CurrencyConversion


FRANKFURTER_RATES_URL = "https://api.frankfurter.dev/v2/rates"


@dataclass(frozen=True, slots=True)
class RateSnapshot:
    rates: dict[str, Decimal]
    dates: dict[str, date]
    source: str = FRANKFURTER_RATES_URL
    used_cached_rates: bool = False


class FrankfurterClient:
    def __init__(
        self,
        cache_path: Path,
        transport: Any = requests,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: int = 86_400,
    ) -> None:
        self.cache_path = cache_path
        self.transport = transport
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds

    def rates_to_usd(self, currencies: list[str]) -> RateSnapshot:
        requested = sorted({currency.upper() for currency in currencies if currency.upper() != "USD"})
        if not requested:
            today = datetime.now(timezone.utc).date()
            return RateSnapshot(rates={"USD": Decimal("1")}, dates={"USD": today})
        try:
            response = self.transport.get(
                FRANKFURTER_RATES_URL,
                params={"base": "USD", "quotes": ",".join(requested)},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            rows = response.json()
            snapshot = self._snapshot_from_rows(rows)
            self._save_cache(snapshot)
            return snapshot
        except Exception as error:
            cached = self._load_cache(requested)
            if cached is not None:
                return cached
            raise RuntimeError(f"Frankfurter rates unavailable: {error}") from error

    @staticmethod
    def _snapshot_from_rows(rows: object) -> RateSnapshot:
        if not isinstance(rows, list):
            raise ValueError("Frankfurter v2 rates response must be a list")
        rates: dict[str, Decimal] = {"USD": Decimal("1")}
        dates: dict[str, date] = {}
        for row in rows:
            if not isinstance(row, dict) or str(row.get("base", "")).upper() != "USD":
                continue
            quote = str(row.get("quote", "")).upper()
            if not quote:
                continue
            rates[quote] = Decimal(str(row["rate"]))
            dates[quote] = date.fromisoformat(str(row["date"]))
        if dates:
            dates["USD"] = max(dates.values())
        return RateSnapshot(rates=rates, dates=dates)

    def _save_cache(self, snapshot: RateSnapshot) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "source": snapshot.source,
            "rates": {
                currency: {
                    "rate": str(rate),
                    "date": snapshot.dates.get(currency, datetime.now(timezone.utc).date()).isoformat(),
                }
                for currency, rate in snapshot.rates.items()
            },
        }
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, self.cache_path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_cache(self, requested: list[str]) -> RateSnapshot | None:
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(payload["fetched_at"])
            if fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
            if age > self.cache_ttl_seconds:
                return None
            rows = payload["rates"]
            if any(currency not in rows for currency in requested):
                return None
            rates = {currency: Decimal(str(value["rate"])) for currency, value in rows.items()}
            dates = {currency: date.fromisoformat(value["date"]) for currency, value in rows.items()}
            return RateSnapshot(
                rates=rates,
                dates=dates,
                source=str(payload.get("source", FRANKFURTER_RATES_URL)),
                used_cached_rates=True,
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None


class CurrencyConversionService:
    def __init__(self, client: FrankfurterClient) -> None:
        self.client = client

    def convert(self, amount: Decimal, currency: str) -> CurrencyConversion:
        code = currency.upper()
        if code == "USD":
            return CurrencyConversion(
                original_amount=amount,
                original_currency=code,
                usd_amount=amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
                rate=Decimal("1"),
                rate_date=datetime.now(timezone.utc).date(),
                rate_source=FRANKFURTER_RATES_URL,
                converted=True,
            )
        try:
            snapshot = self.client.rates_to_usd([code])
        except RuntimeError as error:
            return CurrencyConversion(
                original_amount=amount,
                original_currency=code,
                converted=False,
                error=str(error),
            )
        rate = snapshot.rates.get(code)
        rate_date = snapshot.dates.get(code)
        if rate is None or rate_date is None:
            return CurrencyConversion(
                original_amount=amount,
                original_currency=code,
                converted=False,
                error=f"Unsupported currency: {code}",
            )
        usd_amount = (amount / rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return CurrencyConversion(
            original_amount=amount,
            original_currency=code,
            usd_amount=usd_amount,
            rate=rate,
            rate_date=rate_date,
            rate_source=snapshot.source,
            converted=True,
            used_cached_rates=snapshot.used_cached_rates,
        )
