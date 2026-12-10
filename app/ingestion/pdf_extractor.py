"""PDF text extraction with automatic OCR fallback for scanned pages."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    """Represents raw extracted content and file-level metadata for a single PDF page."""

    document_name: str
    file_path: str
    page_number: int
    total_pages: int
    raw_text: str
    is_ocr: bool = False
    pdf_title: str = ""


def _ocr_page(page: pymupdf.Page, dpi: int = 300) -> str:
    """Render a PDF page to an image and run Tesseract OCR."""
    try:
        import pytesseract
    except ImportError:
        logger.warning("pytesseract not installed; skipping OCR for page %d", page.number + 1)
        return ""

    try:
        pix = page.get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang="eng")
        return text or ""
    except Exception as exc:
        logger.warning(
            "OCR failed on page %d (is Tesseract binary installed?): %s",
            page.number + 1,
            exc,
        )
        return ""


def extract_pdf_pages(
    pdf_path: Path,
    min_text_chars: int = 30,
    enable_ocr: bool = True,
) -> List[ExtractedPage]:
    """Extract text from every page of a PDF, falling back to OCR for scanned pages.

    Args:
        pdf_path: Path to the PDF file.
        min_text_chars: Minimum extracted character threshold below which OCR is attempted.
        enable_ocr: Whether to attempt OCR on sparse/scanned pages.

    Returns:
        List of ExtractedPage objects in page order (1-indexed).
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: List[ExtractedPage] = []
    with pymupdf.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        pdf_title = (doc.metadata or {}).get("title", "") or ""
        doc_name = pdf_path.name

        for idx in range(total_pages):
            page = doc[idx]
            text = page.get_text("text") or ""
            is_ocr = False

            if enable_ocr and len(text.strip()) < min_text_chars:
                ocr_text = _ocr_page(page)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
                    is_ocr = True

            pages.append(
                ExtractedPage(
                    document_name=doc_name,
                    file_path=str(pdf_path),
                    page_number=idx + 1,
                    total_pages=total_pages,
                    raw_text=text,
                    is_ocr=is_ocr,
                    pdf_title=pdf_title,
                )
            )

    logger.info(
        "Extracted %d pages from %s (OCR pages: %d)",
        len(pages),
        pdf_path.name,
        sum(1 for p in pages if p.is_ocr),
    )
    return pages
