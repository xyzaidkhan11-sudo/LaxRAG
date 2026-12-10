"""Tests for PDF extraction, cleaning, hierarchy parsing, and hierarchical-semantic chunking."""

from pathlib import Path

from app.ingestion.cleaner import clean_legal_page_text, deduplicate_texts
from app.ingestion.chunker import create_hierarchical_chunks
from app.ingestion.hierarchy_parser import parse_legal_document
from app.ingestion.pdf_extractor import extract_pdf_pages

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def test_clean_legal_page_text_removes_gazette_and_header_noise():
    raw = """THE CONSTITUTION OF INDIA
(Part III.—Fundamental Rights)
12
21. Protection of life and personal liberty.—No person shall be deprived of his life.
vlk/kkj.k
EXTRAORDINARY
xxxGIDHxxx
CG-DL-E-25122023-250882
"""
    cleaned = clean_legal_page_text(raw, "Constitution.pdf")
    assert "THE CONSTITUTION OF INDIA" not in cleaned
    assert "xxxGIDHxxx" not in cleaned
    assert "CG-DL-E" not in cleaned
    assert "21. Protection of life and personal liberty" in cleaned


def test_deduplicate_texts():
    items = ["Section 103. Murder.", "section  103.  murder.", "Section 104. Punishment."]
    deduped = deduplicate_texts(items)
    assert len(deduped) == 2


def test_parse_all_three_raw_pdfs():
    for fname, expected_act in [
        ("BNS2023.pdf", "BNS 2023"),
        ("bsa2023.pdf", "BSA 2023"),
        ("Constitution.pdf", "Constitution"),
    ]:
        pdf_path = RAW_DIR / fname
        assert pdf_path.exists(), f"Missing {pdf_path}"
        pages = extract_pdf_pages(pdf_path, enable_ocr=False)
        assert len(pages) > 0
        units = parse_legal_document(pages)
        assert len(units) > 20, f"Too few legal units parsed for {fname}: {len(units)}"
        assert all(u.act_short == expected_act for u in units)

        parents, children = create_hierarchical_chunks(units[:10], embed_fn=None)
        assert len(parents) >= 10
        assert len(children) >= len(parents)
        parent_ids = {p.parent_id for p in parents}
        assert all(c.parent_id in parent_ids for c in children)
