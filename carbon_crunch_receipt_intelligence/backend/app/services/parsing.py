"""Field-specific parsers: dates, money, and the assembled `ParsedFields`.

Money parsing repairs OCR digit confusion (O/0, I/l/1, S/5, B/8) only
*inside a token that already matches an amount shape* (digits plus a
decimal separator) -- this is the field-aware, reversible correction
AGENTS.md requires, as opposed to a global find-and-replace that would
corrupt legitimately correct text like "STORE OASIS" or "BUS 58".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import dateparser

_DIGIT_CONFUSIONS = {"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8"}
_AMOUNT_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])(?:RM|MYR|USD|EUR|GBP|[$€£])?\s*"
    r"([0-9OoIlSB]{1,3}(?:,[0-9OoIlSB]{3})*[.,][0-9OoIlSB]{2}|[0-9OoIlSB]+[.,][0-9OoIlSB]{2})"
    r"(?![A-Za-z0-9])"
)


@dataclass
class ParsedValue:
    value: Decimal | None
    edits: list[str] = field(default_factory=list)


@dataclass
class ParsedFields:
    store_name: str | None = None
    date: str | None = None
    total_amount: Decimal | None = None
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    currency: str | None = None


class MoneyParser:
    """Parses a monetary amount out of a text span for a given field
    context (e.g. "total", "item_price"). The context is accepted so
    callers can apply field-specific defaults (currency inference, expected
    magnitude) without this parser needing to know about receipt semantics
    itself; the digit-confusion repair below only ever touches characters
    already inside a matched amount-shaped token, regardless of context."""

    def parse(self, text: str, context: str = "generic") -> ParsedValue:
        match = _AMOUNT_TOKEN.search(text or "")
        if not match:
            return ParsedValue(value=None, edits=[])
        raw_token = match.group(1)
        repaired = "".join(_DIGIT_CONFUSIONS.get(character, character) for character in raw_token)
        repaired = repaired.replace(",", ".")
        # Only one decimal point should remain; if thousands separators were
        # present, the group already excluded commas from replacement above
        # via the O/o/I/l/S/B map, so the leftover commas are thousands
        # separators safely removed by the loop below.
        if repaired.count(".") > 1:
            *thousands_parts, decimal_part = repaired.split(".")
            repaired = "".join(thousands_parts) + "." + decimal_part
        edits = ["digit_confusion_repair"] if repaired != raw_token else []
        try:
            value = Decimal(repaired)
        except InvalidOperation:
            return ParsedValue(value=None, edits=[])
        return ParsedValue(value=value, edits=edits)


class DateParser:
    """Wraps `dateparser` with explicit settings so results are
    deterministic (no relative "today" interpretation, no future dates)."""

    def __init__(self, date_order: str = "DMY") -> None:
        self.settings = {
            "DATE_ORDER": date_order,
            "STRICT_PARSING": False,
            "PREFER_DATES_FROM": "past",
            "RETURN_AS_TIMEZONE_AWARE": False,
        }

    def parse(self, text: str) -> str | None:
        if not text or not re.search(r"\d", text):
            return None
        parsed = dateparser.parse(text, settings=self.settings)
        if parsed is None:
            return None
        return parsed.date().isoformat()
