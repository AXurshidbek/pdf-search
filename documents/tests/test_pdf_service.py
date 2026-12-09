import pymupdf
import pytest

from documents.services import pdf_service
from documents.services.pdf_service import PdfError

from .conftest import UZBEK_SAMPLE, make_pdf


@pytest.fixture
def pdf_file(tmp_path):
    def write(pages: list[str]):
        path = tmp_path / "test.pdf"
        path.write_bytes(make_pdf(pages))
        return path

    return write


def test_extract_pages_keeps_original_page_numbers(pdf_file):
    path = pdf_file(["Birinchi sahifa", "", "Uchinchi sahifa"])

    pages = pdf_service.extract_pages(path)

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert "Birinchi" in pages[0].text
    assert pages[1].text.strip() == ""
    assert "Uchinchi" in pages[2].text


def test_extract_pages_preserves_uzbek_characters(pdf_file):
    pages = pdf_service.extract_pages(pdf_file([UZBEK_SAMPLE]))

    text = " ".join(pages[0].text.split())
    assert "Oʻzbekiston maʼnaviyati" in text
    assert "gʻalaba" in text
    assert "Ўзбекистон қўшиқлари" in text


def test_count_pages():
    assert pdf_service.count_pages(make_pdf(["a", "b", "c"])) == 3


def test_count_pages_rejects_non_pdf_bytes():
    with pytest.raises(PdfError):
        pdf_service.count_pages(b"%PDF-1.7 this is not really a pdf")


def test_count_pages_rejects_encrypted_pdf():
    pdf = pymupdf.open()
    pdf.new_page()
    data = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="o")

    with pytest.raises(PdfError):
        pdf_service.count_pages(data)


def test_extract_pages_raises_for_missing_file(tmp_path):
    with pytest.raises(PdfError):
        pdf_service.extract_pages(tmp_path / "missing.pdf")


def test_has_pdf_signature():
    assert pdf_service.has_pdf_signature(b"%PDF-1.7\n...")
    assert pdf_service.has_pdf_signature(b"\n\n%PDF-1.4\n...")
    assert not pdf_service.has_pdf_signature(b"PK\x03\x04")
    assert not pdf_service.has_pdf_signature(b" " * 2000 + b"%PDF-1.7")
