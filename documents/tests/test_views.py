import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from documents.models import Document, DocumentPage
from documents.services import indexing_service

from .conftest import UZBEK_SAMPLE, make_pdf

pytestmark = pytest.mark.django_db


@pytest.fixture
def queued(monkeypatch):
    """Capture queued indexing jobs instead of sending them to Redis."""
    document_ids: list[int] = []
    monkeypatch.setattr(indexing_service, "queue_indexing", document_ids.append)
    return document_ids


def upload(client, name: str, content: bytes):
    file = SimpleUploadedFile(name, content, content_type="application/pdf")
    return client.post(reverse("documents:upload"), {"file": file})


def test_index_page_renders_in_uzbek(client):
    response = client.get(reverse("documents:index"))

    assert response.status_code == 200
    content = response.content.decode()
    assert '<html lang="uz">' in content
    assert "Hali hech qanday hujjat yuklanmagan" in content


class TestUpload:
    def test_valid_pdf_is_saved_and_queued(
        self, client, queued, django_capture_on_commit_callbacks
    ):
        with django_capture_on_commit_callbacks(execute=True):
            response = upload(client, "darslik.pdf", make_pdf([UZBEK_SAMPLE, "Ikkinchi"]))

        document = Document.objects.get()
        assert document.original_name == "darslik.pdf"
        assert document.status == Document.Status.PENDING
        assert document.page_count == 2
        assert queued == [document.pk]
        content = response.content.decode()
        assert "«darslik.pdf» yuklandi" in content
        assert 'hx-swap-oob="true"' in content
        assert 'hx-trigger="every 3s"' in content

    @pytest.mark.parametrize(
        ("name", "content", "message"),
        [
            ("rasm.png", make_pdf(["matn"]), "Faqat .pdf"),
            ("soxta.pdf", b"Bu oddiy matnli fayl, PDF emas.", "PDF formatida emas"),
            ("buzilgan.pdf", b"%PDF-1.7\n garbage without objects", "PDF sifatida"),
        ],
    )
    def test_invalid_files_are_rejected(self, client, queued, name, content, message):
        response = upload(client, name, content)

        assert message in response.content.decode()
        assert not Document.objects.exists()
        assert queued == []

    def test_file_larger_than_limit_is_rejected(self, client, queued, settings):
        settings.MAX_UPLOAD_SIZE_MB = 1
        too_big = make_pdf(["matn"]) + b"\n%" + b"0" * (1024 * 1024)

        response = upload(client, "katta.pdf", too_big)

        assert "1 MB dan oshmasligi kerak" in response.content.decode()
        assert not Document.objects.exists()

    def test_missing_file_is_rejected(self, client, queued):
        response = client.post(reverse("documents:upload"), {})

        assert "PDF faylni tanlang" in response.content.decode()

    def test_duplicate_upload_is_rejected(self, client, queued):
        data = make_pdf([UZBEK_SAMPLE])
        upload(client, "birinchi.pdf", data)

        response = upload(client, "nusxa.pdf", data)

        assert "allaqachon yuklangan" in response.content.decode()
        assert Document.objects.count() == 1

    def test_get_is_not_allowed(self, client):
        assert client.get(reverse("documents:upload")).status_code == 405


class TestDocumentList:
    def test_shows_status_and_error(self, client, create_document):
        create_document(["x"], name="yaxshi.pdf", status=Document.Status.READY)
        create_document(
            ["x"], name="yomon.pdf", status=Document.Status.FAILED, error_message="Matn topilmadi"
        )

        content = client.get(reverse("documents:document_list")).content.decode()

        assert "yaxshi.pdf" in content and "Tayyor" in content
        assert "yomon.pdf" in content and "Matn topilmadi" in content

    def test_polls_only_while_documents_are_in_progress(self, client, create_document):
        document = create_document(["x"], status=Document.Status.PROCESSING)
        url = reverse("documents:document_list")
        assert 'hx-trigger="every 3s"' in client.get(url).content.decode()

        Document.objects.filter(pk=document.pk).update(status=Document.Status.READY)

        assert "hx-trigger" not in client.get(url).content.decode()


class TestDelete:
    def test_delete_removes_document_and_returns_list(self, client, create_document):
        document = create_document(["x"], name="eski.pdf")
        DocumentPage.objects.create(document=document, page_number=1, text="x")

        response = client.post(reverse("documents:delete", args=[document.pk]))

        assert response.status_code == 200
        assert not Document.objects.exists()
        assert not DocumentPage.objects.exists()
        assert "eski.pdf" not in response.content.decode()

    def test_delete_requires_post(self, client, create_document):
        document = create_document(["x"])

        assert client.get(reverse("documents:delete", args=[document.pk])).status_code == 405
        assert Document.objects.exists()

    def test_delete_unknown_document_returns_404(self, client):
        assert client.post(reverse("documents:delete", args=[999])).status_code == 404


def test_document_file_is_served_inline(client, create_document):
    document = create_document(["x"], name="manba.pdf")

    response = client.get(reverse("documents:file", args=[document.pk]))

    assert response.status_code == 200
    assert response["Content-Type"] == "application/pdf"
    assert response["Content-Disposition"].startswith("inline")
    assert b"".join(response.streaming_content).startswith(b"%PDF-")
