import hashlib

import pymupdf
import pytest
from django.core.files.base import ContentFile

from documents.models import Document

UZBEK_SAMPLE = "Oʻzbekiston maʼnaviyati, gʻalaba va oʻqituvchi. Ўзбекистон қўшиқлари."


def make_pdf(pages: list[str]) -> bytes:
    """Build a text-based PDF in memory; one string per page ('' gives a blank page)."""
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            # insert_htmlbox embeds a Unicode font, so Uzbek letters survive.
            page.insert_htmlbox(pymupdf.Rect(50, 50, 545, 790), text)
    data = pdf.tobytes()
    pdf.close()
    return data


@pytest.fixture(autouse=True)
def media_root(settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path / "media"
    return settings.MEDIA_ROOT


@pytest.fixture
def create_document(db):
    """Factory that stores a PDF on disk and returns its Document row."""

    def factory(pages: list[str], name: str = "hujjat.pdf", **fields) -> Document:
        data = make_pdf(pages)
        document = Document(
            original_name=name,
            content_hash=hashlib.sha256(data + name.encode()).hexdigest(),
            **fields,
        )
        document.file.save(name, ContentFile(data), save=False)
        document.save()
        return document

    return factory
