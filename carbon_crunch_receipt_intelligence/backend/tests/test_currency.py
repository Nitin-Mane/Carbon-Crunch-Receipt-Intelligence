from decimal import Decimal

from app.services.currency import CurrencyConversionService, FrankfurterClient


class FakeResponse:
    def __init__(self, payload: list[dict[str, str]]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self, **_: object) -> list[dict[str, str]]:
        return self.payload


class FakeTransport:
    def __init__(self, payload: list[dict[str, str]] | None = None, error: Exception | None = None) -> None:
        self.payload = payload or []
        self.error = error
        self.calls = 0

    def get(self, *_: object, **__: object) -> FakeResponse:
        self.calls += 1
        if self.error:
            raise self.error
        return FakeResponse(self.payload)


def rate_payload() -> list[dict[str, str]]:
    return [
        {"date": "2026-08-29", "base": "USD", "quote": "MYR", "rate": "4.028"},
        {"date": "2026-08-29", "base": "USD", "quote": "EUR", "rate": "0.8600"},
    ]


def test_myr_conversion_uses_decimal_and_dated_frankfurter_rate(tmp_path) -> None:
    client = FrankfurterClient(tmp_path / "rates.json", transport=FakeTransport(rate_payload()))

    conversion = CurrencyConversionService(client).convert(Decimal("40.28"), "MYR")

    assert conversion.converted is True
    assert conversion.usd_amount == Decimal("10.00")
    assert conversion.rate == Decimal("4.028")
    assert conversion.rate_date.isoformat() == "2026-08-29"
    assert conversion.used_cached_rates is False


def test_timeout_uses_valid_cache_and_reports_cache_provenance(tmp_path) -> None:
    cache_path = tmp_path / "rates.json"
    FrankfurterClient(cache_path, transport=FakeTransport(rate_payload())).rates_to_usd(["MYR"])
    failing = FakeTransport(error=TimeoutError("offline"))

    snapshot = FrankfurterClient(cache_path, transport=failing).rates_to_usd(["MYR"])

    assert snapshot.used_cached_rates is True
    assert snapshot.rates["MYR"] == Decimal("4.028")


def test_timeout_without_cache_and_unsupported_currency_are_explicit(tmp_path) -> None:
    unavailable = CurrencyConversionService(
        FrankfurterClient(tmp_path / "missing.json", transport=FakeTransport(error=TimeoutError("offline")))
    ).convert(Decimal("10.00"), "MYR")
    unsupported = CurrencyConversionService(
        FrankfurterClient(tmp_path / "rates.json", transport=FakeTransport(rate_payload()))
    ).convert(Decimal("10.00"), "ZZZ")

    assert unavailable.converted is False
    assert "offline" in unavailable.error.lower()
    assert unsupported.converted is False
    assert "unsupported" in unsupported.error.lower()
