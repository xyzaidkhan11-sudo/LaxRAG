"""Regex-based legal pattern recognition for queries and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class LegalQuerySignals:
    """Structured legal entities and metadata filters extracted from a user query."""

    section_numbers: List[str] = field(default_factory=list)
    article_numbers: List[str] = field(default_factory=list)
    chapter_refs: List[str] = field(default_factory=list)
    part_refs: List[str] = field(default_factory=list)
    act_shorts: List[str] = field(default_factory=list)
    page_numbers: List[int] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)

    def to_metadata_filters(self) -> Dict[str, object]:
        """Convert unambiguous query signals into metadata filter hints."""
        filters: Dict[str, object] = {}
        if len(self.act_shorts) == 1:
            filters["act_short"] = self.act_shorts[0]
        if len(self.section_numbers) == 1 and not self.article_numbers:
            filters["section_number"] = self.section_numbers[0]
        if len(self.article_numbers) == 1 and not self.section_numbers:
            filters["article_number"] = self.article_numbers[0]
        if len(self.page_numbers) == 1:
            filters["page_number"] = self.page_numbers[0]
        return filters


_SECTION_QUERY_RE = re.compile(
    r"\b(?:section|sections|sec\.?|s\.)\s*(\d+[A-Z]?)\b",
    re.IGNORECASE,
)
_ARTICLE_QUERY_RE = re.compile(
    r"\b(?:article|articles|art\.?)\s*(\d+[A-Z]?)\b",
    re.IGNORECASE,
)
_CHAPTER_QUERY_RE = re.compile(
    r"\bchapter\s+([IVXLC]+|\d+)\b",
    re.IGNORECASE,
)
_PART_QUERY_RE = re.compile(
    r"\bpart\s+([IVXLC]+[A-Z]?)\b",
    re.IGNORECASE,
)
_PAGE_QUERY_RE = re.compile(
    r"\b(?:page|pg\.?|p\.)\s*(\d{1,4})\b",
    re.IGNORECASE,
)

_ACT_PATTERNS = [
    ("BNS 2023", re.compile(r"\b(?:bns|bharatiya\s+nyaya\s+sanhita)\b", re.IGNORECASE)),
    ("BSA 2023", re.compile(r"\b(?:bsa|bharatiya\s+sakshya\s+adhiniyam)\b", re.IGNORECASE)),
    ("Constitution", re.compile(r"\b(?:constitution(?:\s+of\s+india)?|fundamental\s+rights?|directive\s+principles?|preamble)\b", re.IGNORECASE)),
]


def extract_legal_query_signals(query: str) -> LegalQuerySignals:
    """Extract section numbers, article numbers, acts, chapters, and page refs from a query."""
    signals = LegalQuerySignals()
    if not query:
        return signals

    signals.section_numbers = list(dict.fromkeys(m.upper() for m in _SECTION_QUERY_RE.findall(query)))
    signals.article_numbers = list(dict.fromkeys(m.upper() for m in _ARTICLE_QUERY_RE.findall(query)))
    signals.chapter_refs = list(dict.fromkeys(m.upper() for m in _CHAPTER_QUERY_RE.findall(query)))
    signals.part_refs = list(dict.fromkeys(m.upper() for m in _PART_QUERY_RE.findall(query)))
    signals.page_numbers = list(dict.fromkeys(int(m) for m in _PAGE_QUERY_RE.findall(query)))

    for act_short, pat in _ACT_PATTERNS:
        if pat.search(query):
            signals.act_shorts.append(act_short)

    for s in signals.section_numbers:
        signals.citations.append(f"Section {s}")
    for a in signals.article_numbers:
        signals.citations.append(f"Article {a}")
    for c in signals.chapter_refs:
        signals.citations.append(f"Chapter {c}")
    for p in signals.part_refs:
        signals.citations.append(f"Part {p}")

    return signals
