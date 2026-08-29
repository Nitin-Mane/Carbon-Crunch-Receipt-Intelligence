"""Safe, reversible Unicode cleanup -- never a semantic rewrite.

`ftfy` fixes mojibake/encoding artifacts (e.g. double-encoded UTF-8) and
NFKC normalizes compatibility characters. Neither touches character
*content* the way a global OCR-confusion substitution (O->0, S->5, B->8)
would -- that kind of correction belongs only inside a parser that already
knows it is looking at a number (see `parsing.MoneyParser`), never applied
blindly across arbitrary text.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import ftfy


@dataclass
class NormalizedText:
    text: str
    raw: str
    edits: list[str] = field(default_factory=list)


class SafeTextNormalizer:
    def normalize(self, raw: str | None) -> NormalizedText:
        original = raw or ""
        fixed = ftfy.fix_text(original)
        fixed = unicodedata.normalize("NFKC", fixed)
        fixed = re.sub(r"[ \t]+", " ", fixed).strip()
        edits = [] if fixed == original else ["ftfy_unicode_cleanup"]
        return NormalizedText(text=fixed, raw=original, edits=edits)
