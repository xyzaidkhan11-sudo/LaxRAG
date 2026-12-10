"""Document-aware hierarchical parser for Indian legal PDFs (Statutes & Constitution)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.ingestion.cleaner import clean_legal_page_text
from app.ingestion.pdf_extractor import ExtractedPage


@dataclass
class LegalUnit:
    """A logical legal unit (e.g., a Section, Article, Preamble, or Schedule block)."""

    unit_id: str
    document_name: str
    act_name: str
    act_short: str
    doc_type: str  # "statute" | "constitution"
    unit_type: str  # "Section" | "Article" | "Preamble" | "Schedule" | "Comparison Table" | "General"
    unit_number: str
    unit_title: str
    part: str
    chapter: str
    page_start: int
    page_end: int
    text: str
    clauses: List[str] = field(default_factory=list)
    legal_references: List[str] = field(default_factory=list)


# Document identification profiles
def identify_document_profile(document_name: str, first_pages_text: str = "") -> Dict[str, str]:
    """Identify act name, short name, and document type from filename/content."""
    lower = document_name.lower()
    if "bns" in lower or "nyaya sanhita" in first_pages_text.lower():
        return {
            "act_name": "Bharatiya Nyaya Sanhita, 2023",
            "act_short": "BNS 2023",
            "doc_type": "statute",
            "unit_label": "Section",
        }
    if "bsa" in lower or "sakshya" in first_pages_text.lower():
        return {
            "act_name": "Bharatiya Sakshya Adhiniyam, 2023",
            "act_short": "BSA 2023",
            "doc_type": "statute",
            "unit_label": "Section",
        }
    if "constitution" in lower or "constitution of india" in first_pages_text.lower():
        return {
            "act_name": "Constitution of India",
            "act_short": "Constitution",
            "doc_type": "constitution",
            "unit_label": "Article",
        }
    stem = document_name.rsplit(".", 1)[0]
    return {
        "act_name": stem,
        "act_short": stem,
        "doc_type": "statute",
        "unit_label": "Section",
    }


# Regex patterns for structural markers
_PART_RE = re.compile(r"^(PART\s+[IVXLC]+[A-Z]?)\b(.*)$", re.IGNORECASE)
_CHAPTER_RE = re.compile(r"^(CHAPTER\s+[IVXLC]+[A-Z]?)\b(.*)$", re.IGNORECASE)
_SCHEDULE_RE = re.compile(
    r"^((?:THE\s+)?(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)?\s*SCHEDULE)\b(.*)$",
    re.IGNORECASE,
)
_APPENDIX_RE = re.compile(r"^(APPENDIX\s+[IVXLC0-9]+)\b(.*)$", re.IGNORECASE)
_PREAMBLE_RE = re.compile(r"^PREAMBLE\s*$", re.IGNORECASE)

# Section / Article start at beginning of line:
# e.g. "103. (1) Whoever commits murder..." or "21. Protection of life and personal liberty.—..."
# or "21A. Right to education.—..." or "3[2A. [Sikkim..."
_SECTION_START_RE = re.compile(
    r"^(?:\d+\[)?(\d+[A-Z]{0,2})\.\s+(.+)$"
)

# Clause & reference extractors
_CLAUSE_RE = re.compile(r"(?:^|\n)\s*(\(\d+\)|\([a-z]{1,3}\)|\([ivxlc]+\))", re.IGNORECASE)
_REF_RE = re.compile(
    r"\b((?:section|sections|sec\.|article|articles|art\.|clause|schedule)\s+\d+[A-Z]?(?:\(\d+\))?(?:\([a-z]+\))?)",
    re.IGNORECASE,
)


def _is_toc_or_index_page(cleaned_text: str, page_number: int, doc_name: str) -> bool:
    """Detect pure Table of Contents / Arrangement of Sections pages to avoid polluting RAG."""
    lower_name = doc_name.lower()
    if "bns2023" in lower_name and 2 <= page_number <= 19:
        return True
    if "constitution" in lower_name and 2 <= page_number <= 31:
        return True
    # Heuristic fallback: many short lines ending with "." or page numbers
    if "arrangement of sections" in cleaned_text.lower() and page_number <= 25:
        return True
    return False


def _is_bns_comparison_page(cleaned_text: str, page_number: int, doc_name: str) -> bool:
    """Detect the IPC-to-BNS comparison table section in BNS2023.pdf (pages 20-73)."""
    if "bns2023" in doc_name.lower() and 20 <= page_number <= 73:
        return True
    if "corresponding section table" in cleaned_text.lower():
        return True
    return False


def _extract_unit_title(rest_of_line: str, prev_line: str = "") -> str:
    """Extract a concise title for a Section or Article."""
    # Constitution & BSA style: "Name and territory of the Union.—(1) ..."
    m = re.match(r"^([^.—\n]{3,120}?)\.\s*[—\-–]{1,2}\s*", rest_of_line)
    if m:
        return m.group(1).strip()
    # BNS style: previous short title line before "1. (1) ..."
    if prev_line and len(prev_line) < 100 and not prev_line.endswith(".") and not prev_line[0].isdigit():
        if not _PART_RE.match(prev_line) and not _CHAPTER_RE.match(prev_line):
            return prev_line.strip()
    return ""


def _extract_clauses_and_refs(text: str) -> Tuple[List[str], List[str]]:
    clauses = list(dict.fromkeys(_CLAUSE_RE.findall(text)))[:20]
    refs = list(dict.fromkeys(r.strip() for r in _REF_RE.findall(text)))[:25]
    return clauses, refs


def parse_legal_document(pages: List[ExtractedPage]) -> List[LegalUnit]:
    """Parse cleaned PDF pages into hierarchical LegalUnit objects.

    Handles differing structures across BNS2023.pdf, bsa2023.pdf, and Constitution.pdf.
    """
    if not pages:
        return []

    doc_name = pages[0].document_name
    sample_text = "\n".join(p.raw_text[:500] for p in pages[:3])
    profile = identify_document_profile(doc_name, sample_text)

    act_name = profile["act_name"]
    act_short = profile["act_short"]
    doc_type = profile["doc_type"]
    unit_label = profile["unit_label"]

    units: List[LegalUnit] = []
    current_part = ""
    current_chapter = ""
    current_schedule = ""

    active_unit: Optional[Dict] = None
    unit_counter = 0

    def flush_active_unit() -> None:
        nonlocal active_unit, unit_counter
        if not active_unit:
            return
        text = "\n".join(active_unit["lines"]).strip()
        if len(text) < 25:
            active_unit = None
            return
        unit_counter += 1
        clauses, refs = _extract_clauses_and_refs(text)
        units.append(
            LegalUnit(
                unit_id=f"{act_short.replace(' ', '_')}_{active_unit['unit_type']}_{active_unit['unit_number'] or unit_counter}_{unit_counter}",
                document_name=doc_name,
                act_name=act_name,
                act_short=act_short,
                doc_type=doc_type,
                unit_type=active_unit["unit_type"],
                unit_number=active_unit["unit_number"],
                unit_title=active_unit["unit_title"],
                part=active_unit["part"],
                chapter=active_unit["chapter"],
                page_start=active_unit["page_start"],
                page_end=active_unit["page_end"],
                text=text,
                clauses=clauses,
                legal_references=refs,
            )
        )
        active_unit = None

    for page in pages:
        cleaned = clean_legal_page_text(page.raw_text, doc_name)
        if not cleaned or len(cleaned.strip()) < 20:
            continue

        if _is_toc_or_index_page(cleaned, page.page_number, doc_name):
            continue

        # Handle BNS-IPC Comparison Table pages as self-contained comparison units
        if _is_bns_comparison_page(cleaned, page.page_number, doc_name):
            flush_active_unit()
            unit_counter += 1
            clauses, refs = _extract_clauses_and_refs(cleaned)
            units.append(
                LegalUnit(
                    unit_id=f"{act_short.replace(' ', '_')}_Comparison_{page.page_number}",
                    document_name=doc_name,
                    act_name=act_name,
                    act_short=act_short,
                    doc_type=doc_type,
                    unit_type="Comparison Table",
                    unit_number=f"p.{page.page_number}",
                    unit_title="Corresponding Section Table (BNS 2023 vs Repealed IPC)",
                    part="",
                    chapter="Comparison Table (BNS vs IPC)",
                    page_start=page.page_number,
                    page_end=page.page_number,
                    text=cleaned,
                    clauses=clauses,
                    legal_references=refs,
                )
            )
            continue

        lines = cleaned.splitlines()
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                if active_unit:
                    active_unit["lines"].append("")
                continue

            # Check for PREAMBLE
            if _PREAMBLE_RE.match(stripped) and doc_type == "constitution":
                flush_active_unit()
                active_unit = {
                    "unit_type": "Preamble",
                    "unit_number": "Preamble",
                    "unit_title": "Preamble to the Constitution of India",
                    "part": "Preamble",
                    "chapter": "",
                    "page_start": page.page_number,
                    "page_end": page.page_number,
                    "lines": [stripped],
                }
                continue

            # Check for PART heading
            m_part = _PART_RE.match(stripped)
            if m_part and len(stripped) < 90 and not stripped.endswith("."):
                part_title = stripped
                # Capture next line if it's an uppercase heading subtitle
                if idx + 1 < len(lines) and lines[idx + 1].strip().isupper() and len(lines[idx + 1].strip()) < 80:
                    part_title = f"{stripped} — {lines[idx + 1].strip()}"
                current_part = part_title
                current_chapter = ""
                current_schedule = ""
                continue

            # Check for CHAPTER heading
            m_chap = _CHAPTER_RE.match(stripped)
            if m_chap and len(stripped) < 90 and not stripped.endswith("."):
                chap_title = stripped
                if idx + 1 < len(lines) and lines[idx + 1].strip().isupper() and len(lines[idx + 1].strip()) < 80:
                    chap_title = f"{stripped} — {lines[idx + 1].strip()}"
                current_chapter = chap_title
                continue

            # Check for SCHEDULE / APPENDIX heading
            m_sched = _SCHEDULE_RE.match(stripped) or _APPENDIX_RE.match(stripped)
            if m_sched and len(stripped) < 80 and stripped.isupper():
                flush_active_unit()
                current_schedule = stripped
                active_unit = {
                    "unit_type": "Schedule",
                    "unit_number": stripped.title(),
                    "unit_title": stripped.title(),
                    "part": current_part,
                    "chapter": current_schedule,
                    "page_start": page.page_number,
                    "page_end": page.page_number,
                    "lines": [stripped],
                }
                continue

            # Check for Section / Article start
            m_sec = _SECTION_START_RE.match(stripped)
            if m_sec and not current_schedule:
                sec_num = m_sec.group(1)
                rest = m_sec.group(2)
                # Guard against false positives like years "2023. ..." or footnote numbers "1. Subs. by..."
                is_footnote = rest.startswith("Subs.") or rest.startswith("Ins.") or rest.startswith("Omitted")
                num_val = int(re.match(r"\d+", sec_num).group())
                if not is_footnote and 1 <= num_val <= 500:
                    prev_line = lines[idx - 1].strip() if idx > 0 else ""
                    title = _extract_unit_title(rest, prev_line)
                    flush_active_unit()
                    active_unit = {
                        "unit_type": unit_label,
                        "unit_number": sec_num,
                        "unit_title": title,
                        "part": current_part,
                        "chapter": current_chapter,
                        "page_start": page.page_number,
                        "page_end": page.page_number,
                        "lines": ([prev_line] if title and prev_line == title else []) + [stripped],
                    }
                    continue

            # Append line to active unit or start a general unit
            if active_unit is None:
                active_unit = {
                    "unit_type": "Schedule" if current_schedule else "General",
                    "unit_number": current_schedule or f"p.{page.page_number}",
                    "unit_title": "",
                    "part": current_part,
                    "chapter": current_chapter or current_schedule,
                    "page_start": page.page_number,
                    "page_end": page.page_number,
                    "lines": [stripped],
                }
            else:
                active_unit["page_end"] = page.page_number
                active_unit["lines"].append(stripped)

    flush_active_unit()
    return units
