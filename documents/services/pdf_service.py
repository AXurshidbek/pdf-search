"""Reading PDF files with PyMuPDF.

This module only knows about PDFs. Cleaning the extracted text and splitting
it into chunks is the job of ``chunking_service``.
"""

from dataclasses import dataclass
from pathlib import Path

import pymupdf

PDF_SIGNATURE = b"%PDF-"
# PDF readers accept the signature anywhere in the first 1024 bytes.
SIGNATURE_SEARCH_BYTES = 1024


class PdfError(Exception):
    """Raised when a file cannot be read as a PDF."""


@dataclass(frozen=True)
class PageText:
    """Raw text of one page. ``page_number`` is 1-based, as shown in PDF viewers."""

    page_number: int
    text: str


def has_pdf_signature(data: bytes) -> bool:
    """Return True if the PDF magic number appears where readers look for it."""
    return PDF_SIGNATURE in data[:SIGNATURE_SEARCH_BYTES]


def count_pages(data: bytes) -> int:
    """Open PDF bytes, check they are usable and return the number of pages.

    Raises PdfError for corrupted, encrypted or empty documents.
    """
    with _open(stream=data) as pdf:
        return pdf.page_count


def extract_pages(path: str | Path) -> list[PageText]:
    """Extract the text of every page, keeping the original page numbers.

    Pages without a text layer (blank or scanned pages) are returned with
    empty text rather than skipped, so numbering never shifts.
    """
    with _open(filename=str(path)) as pdf:
        return [
            PageText(page_number=index + 1, text=page.get_text("text"))
            for index, page in enumerate(pdf)
        ]


def _open(**source) -> pymupdf.Document:
    try:
        pdf = pymupdf.open(filetype="pdf", **source)
    except (pymupdf.FileDataError, pymupdf.FileNotFoundError) as exc:
        raise PdfError("Faylni PDF sifatida o‘qib bo‘lmadi.") from exc

    if pdf.needs_pass:
        pdf.close()
        raise PdfError("PDF parol bilan himoyalangan.")
    if pdf.page_count == 0:
        pdf.close()
        raise PdfError("PDF faylda sahifalar yo‘q.")
    return pdf
