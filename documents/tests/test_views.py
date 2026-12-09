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


HTMX = {"HX-Request": "true"}


def upload(client, name: str, content: bytes, headers=HTMX):
    file = SimpleUploadedFile(name, content, content_type="application/pdf")
    return client.post(reverse("documents:upload"), {"file": file}, headers=headers)


def test_index_page_renders_in_uzbek(client):
    response = client.get(reverse("documents:index"))

    assert response.status_code == 200
    content = response.content.decode()
    assert '<html lang="uz">' in content
    assert "Hali hujjat yuklanmagan" in content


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
        assert "<strong>darslik.pdf</strong> yuklandi" in content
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

    def test_several_files_are_handled_independently(self, client, queued):
        files = [
            SimpleUploadedFile("tarix.pdf", make_pdf(["Tarix"]), "application/pdf"),
            SimpleUploadedFile("eslatma.txt", b"oddiy matn", "text/plain"),
            SimpleUploadedFile("biologiya.pdf", make_pdf(["Biologiya"]), "application/pdf"),
        ]

        response = client.post(reverse("documents:upload"), {"file": files}, headers=HTMX)

        content = response.content.decode()
        names = sorted(Document.objects.values_list("original_name", flat=True))
        assert names == ["biologiya.pdf", "tarix.pdf"]
        assert "<strong>tarix.pdf</strong> yuklandi" in content
        assert "<strong>biologiya.pdf</strong> yuklandi" in content
        assert "<strong>eslatma.txt</strong>: Faqat .pdf" in content

    def test_same_file_twice_in_one_request_is_saved_once(self, client, queued):
        data = make_pdf([UZBEK_SAMPLE])
        files = [
            SimpleUploadedFile("a.pdf", data, "application/pdf"),
            SimpleUploadedFile("b.pdf", data, "application/pdf"),
        ]

        response = client.post(reverse("documents:upload"), {"file": files}, headers=HTMX)

        assert Document.objects.count() == 1
        assert "<strong>b.pdf</strong>: Bu fayl allaqachon yuklangan" in response.content.decode()

    def test_upload_works_without_javascript(self, client, queued):
        """Without htmx the form is a normal POST and the full page is returned."""
        response = upload(client, "oddiy.pdf", make_pdf(["Matn"]), headers={})

        content = response.content.decode()
        assert response.status_code == 200
        assert "<html" in content
        assert "<strong>oddiy.pdf</strong> yuklandi" in content
        assert Document.objects.filter(original_name="oddiy.pdf").exists()

    def test_upload_form_posts_without_htmx(self, client):
        content = client.get(reverse("documents:index")).content.decode()

        assert 'action="/documents/upload/" method="post"' in content
        assert 'enctype="multipart/form-data"' in content
        assert "csrfmiddlewaretoken" in content

    def test_upload_requires_csrf_token(self, queued):
        from django.test import Client

        strict_client = Client(enforce_csrf_checks=True)
        response = upload(strict_client, "a.pdf", make_pdf(["Matn"]))

        assert response.status_code == 403
        assert not Document.objects.exists()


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

        response = client.post(reverse("documents:delete", args=[document.pk]), headers=HTMX)

        assert response.status_code == 200
        assert not Document.objects.exists()
        assert not DocumentPage.objects.exists()
        assert "eski.pdf" not in response.content.decode()

    def test_delete_without_javascript_redirects_to_index(self, client, create_document):
        document = create_document(["x"])

        response = client.post(reverse("documents:delete", args=[document.pk]))

        assert response.status_code == 302
        assert response["Location"] == reverse("documents:index")
        assert not Document.objects.exists()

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


class TestSearchView:
    def test_htmx_request_returns_results_fragment(
        self, client, fake_model, create_document, settings
    ):
        settings.SEARCH_MIN_SIMILARITY = 0.0
        document = create_document(
            [" ".join(["Orol dengizi qurib bormoqda va suv sathi pasaymoqda."] * 3)],
            name="orol.pdf",
        )
        indexing_service.index_document(document.pk)

        response = client.get(
            reverse("documents:search"), {"q": "Orol dengizi"}, headers={"HX-Request": "true"}
        )

        content = response.content.decode()
        assert response.status_code == 200
        assert "<html" not in content
        assert "orol.pdf" in content
        assert "1-sahifa" in content
        assert "oʻxshashlik" in content
        assert f"/documents/{document.pk}/file/#page=1" in content

    def test_normal_request_returns_full_page_with_query(self, client, fake_model):
        response = client.get(reverse("documents:search"), {"q": "Amir Temur"})

        content = response.content.decode()
        assert "<html" in content
        assert 'value="Amir Temur"' in content

    def test_empty_query_shows_message(self, client, fake_model):
        response = client.get(reverse("documents:search"), {"q": "  "}, headers={"HX-Request": "1"})

        assert "Qidiruv soʻrovini kiriting" in response.content.decode()

    def test_no_ready_documents_shows_message(self, client, fake_model, create_document):
        create_document(["x"], status=Document.Status.PROCESSING)

        response = client.get(reverse("documents:search"), {"q": "Temur"})

        assert "tayyor hujjat yoʻq" in response.content.decode()

    def test_model_failure_shows_message(self, client, monkeypatch):
        from documents.services import search_service
        from documents.services.embedding_service import EmbeddingError

        def broken_search(query):
            raise EmbeddingError("model missing")

        monkeypatch.setattr(search_service, "search", broken_search)

        response = client.get(reverse("documents:search"), {"q": "Temur"})

        assert "Qidiruv modeli ishlamayapti" in response.content.decode()

    def test_query_without_answer_shows_no_results_message(
        self, client, fake_model, fake_reranker, create_document
    ):
        document = create_document(
            [" ".join(["Orol dengizi qurib bormoqda va suv sathi pasaymoqda."] * 3)],
            name="orol.pdf",
        )
        indexing_service.index_document(document.pk)

        response = client.get(
            reverse("documents:search"), {"q": "Futbol chempionati"}, headers=HTMX
        )

        content = response.content.decode()
        assert "Ushbu soʻrov boʻyicha mos maʼlumot topilmadi." in content
        assert "orol.pdf" not in content

    def test_reranked_results_show_labelled_scores(
        self, client, fake_model, fake_reranker, create_document
    ):
        document = create_document(
            [" ".join(["Orol dengizi qurib bormoqda va suv sathi pasaymoqda."] * 3)],
            name="orol.pdf",
        )
        indexing_service.index_document(document.pk)

        response = client.get(reverse("documents:search"), {"q": "Orol dengizi"}, headers=HTMX)

        content = response.content.decode()
        assert "orol.pdf" in content
        assert "Moslik" in content and "relevance-high" in content
        assert "Kosinus oʻxshashlik" in content

    def test_reranker_failure_shows_message(self, client, monkeypatch):
        from documents.services import search_service
        from documents.services.reranking_service import RerankingError

        def broken_search(query):
            raise RerankingError("model missing")

        monkeypatch.setattr(search_service, "search", broken_search)

        response = client.get(reverse("documents:search"), {"q": "Temur"})

        assert "Qidiruv modeli ishlamayapti" in response.content.decode()


class TestRetry:
    def test_retry_button_shown_for_failed_document(self, client, create_document):
        create_document(["x"], status=Document.Status.FAILED, error_message="Xato")

        content = client.get(reverse("documents:document_list")).content.decode()

        assert "Qayta indekslash" in content

    def test_retry_requeues_failed_document(self, client, create_document, queued):
        document = create_document(["x"], status=Document.Status.FAILED, error_message="Xato")

        response = client.post(reverse("documents:retry", args=[document.pk]), headers=HTMX)

        document.refresh_from_db()
        assert response.status_code == 200
        assert document.status == Document.Status.PENDING
        assert document.error_message == ""

    def test_retry_ignored_for_ready_document(self, client, create_document, queued):
        document = create_document(["x"], status=Document.Status.READY)

        client.post(reverse("documents:retry", args=[document.pk]), headers=HTMX)

        document.refresh_from_db()
        assert document.status == Document.Status.READY
        assert "Qayta indekslash" not in client.get(reverse("documents:index")).content.decode()


def test_stalled_document_stops_polling_and_explains(client, create_document):
    document = create_document(["x"], status=Document.Status.PROCESSING)
    Document.objects.filter(pk=document.pk).update(updated_at=Document.stalled_before())

    content = client.get(reverse("documents:document_list")).content.decode()

    assert "hx-trigger" not in content
    assert "toʻxtab qolgan" in content
    assert "Qayta indekslash" in content


def test_search_results_highlight_best_sentence(client, fake_model, create_document, settings):
    settings.SEARCH_MIN_SIMILARITY = 0.0
    sentences = [f"Bu {n}-gap boshqa mavzuda." for n in range(12)]
    sentences.insert(6, "Registon maydonida uchta madrasa bor.")
    document = create_document([" ".join(sentences)], name="samarqand.pdf")
    indexing_service.index_document(document.pk)

    response = client.get(
        reverse("documents:search"), {"q": "Registon madrasa"}, headers={"HX-Request": "1"}
    )

    content = response.content.decode()
    assert "<mark>Registon maydonida uchta madrasa bor.</mark>" in content
    assert "Toʻliq parchani koʻrsatish" in content
