"""Legal document text cleaning, noise removal, normalization, and deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, List, Set

# Patterns for Gazette / PDF running headers, footers, and encoding noise
_NOISE_LINE_PATTERNS: List[re.Pattern[str]] = [
    # BNS2023 running headers
    re.compile(r"^\s*Chapters and Sections\s*$", re.IGNORECASE),
    re.compile(r"^\s*HomePage\s*$", re.IGNORECASE),
    re.compile(r"^\s*Index\s+HomePage\s*$", re.IGNORECASE),
    # Constitution running headers & printed page numbers
    re.compile(r"^\s*THE CONSTITUTION OF\s+INDIA\s*$", re.IGNORECASE),
    re.compile(r"^\s*\((?:Part|PART)\s+[IVXLC]+[^\)]*\)\s*$"),
    re.compile(r"^\s*\((?:Appendix|APPENDIX)\s+[IVXLC0-9]+[^\)]*\)\s*$"),
    re.compile(
        r"^\s*\((?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth)\s+Schedule\)\s*$",
        re.IGNORECASE,
    ),
    # Gazette of India (bsa2023.pdf) boilerplate & legacy font noise
    re.compile(r"^\s*THE GAZETTE OF INDIA EXTRAORDINARY\s*$", re.IGNORECASE),
    re.compile(r"^\s*SEC\.\s*1\]\s*(?:THE GAZETTE OF INDIA EXTRAORDINARY)?\s*\d*\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d*\s*THE GAZETTE OF INDIA EXTRAORDINARY\s*\[PART\s+II.*$", re.IGNORECASE),
    re.compile(r"^\s*(?:vlk/kkj\.k|izkf/kdkj ls izdkf'kr|Hkkx II|lañ \d+|ubZ fnYyh|bl Hkkx esa|jftLVªh lañ).*$"),
    re.compile(r"^\s*(?:xxxGIDHxxx|xxxGIDExxx)\s*$"),
    re.compile(r"^\s*CG-DL-E-\d+-\d+\s*$"),
    re.compile(r"^\s*सी\.जी\.-डी\.एल\..*$"),
    re.compile(r"^\s*REGISTERED NO\. DL.*$"),
    re.compile(r"^\s*PUBLISHED BY AUTHORITY\s*$", re.IGNORECASE),
    re.compile(r"^\s*Separate paging is given to this Part.*$", re.IGNORECASE),
    re.compile(r"^\s*EXTRAORDINARY\s*$"),
    re.compile(r"^\s*PART II\s*[—–-]\s*Section 1\s*$", re.IGNORECASE),
    re.compile(r"^\s*No\.\s*\d+\]\s*NEW DELHI,.*$"),
    # Garbled KrutiDev/legacy Hindi font on Constitution title page
    re.compile(r"^.*[£É®ºÆ´ÉvÉxÉBÉE]{3,}.*$"),
    # Pure separator lines (underscores/dashes)
    re.compile(r"^\s*[_\-—=]{5,}\s*$"),
]

_STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters, smart quotes, dashes, and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "—",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def fix_pdf_spacing_artifacts(text: str) -> str:
    """Fix known PDF word-joining artifacts in Indian legal Gazette PDFs."""
    text = re.sub(r"\bCHAPTER([IVXLC]+)\b", r"CHAPTER \1", text)
    text = re.sub(r"\bPART([IVXLC]+)\b", r"PART \1", text)
    text = text.replace("BHARATIYASAKSHYAADHINIYAM", "BHARATIYA SAKSHYA ADHINIYAM")
    text = text.replace("LAWAND JUSTICE", "LAW AND JUSTICE")
    return text


def clean_legal_page_text(raw_text: str, document_name: str = "") -> str:
    """Clean a single page of legal PDF text while preserving legal structure.

    Args:
        raw_text: Raw text extracted from a PDF page.
        document_name: Source filename for context-aware cleaning.

    Returns:
        Cleaned and normalized page text.
    """
    if not raw_text:
        return ""

    text = normalize_unicode(raw_text)
    text = fix_pdf_spacing_artifacts(text)

    cleaned_lines: List[str] = []
    lines = text.splitlines()

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            # Preserve single blank line boundaries
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Skip standalone page numbers near the top or bottom of the page
        if _STANDALONE_PAGE_NUM_RE.match(stripped) and (idx < 5 or idx > len(lines) - 4):
            continue

        if any(pat.match(stripped) for pat in _NOISE_LINE_PATTERNS):
            continue

        # Collapse excessive internal spaces
        normalized_line = re.sub(r"[ \t]{2,}", " ", stripped)
        cleaned_lines.append(normalized_line)

    # Strip leading/trailing blank lines
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    joined = "\n".join(cleaned_lines)
    # Collapse 3+ newlines into 2
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined


def content_hash(text: str) -> str:
    """Compute a normalized SHA-256 hash for duplicate detection."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deduplicate_texts(items: Iterable[str]) -> List[str]:
    """Remove exact/near-exact duplicate text blocks while preserving order."""
    seen: Set[str] = set()
    unique: List[str] = []
    for item in items:
        h = content_hash(item)
        if h not in seen:
            seen.add(h)
            unique.append(item)
    return unique
