from datetime import timedelta

import numpy as np
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from kombu.exceptions import OperationalError

from documents.models import Document, DocumentPage, TextChunk
from documents.services import embedding_service, indexing_service
from documents.services.chunking_service import SENTENCE_MAX_WORDS, split_sentences
from documents.services.embedding_service import EmbeddingError

from .conftest import UZBEK_SAMPLE, make_pdf

LONG_PAGE = " ".join(f"Bu {n}-gap Samarqand tarixi haqida." for n in range(80))

pytestmark = pytest.mark.django_db


def test_successful_indexing_stores_pages_chunks_and_embeddings(
    fake_model, create_document, settings
):
    document = create_document([UZBEK_SAMPLE, "", LONG_PAGE])

    indexing_service.index_document(document.pk)

    document.refresh_from_db()
    assert document.status == Document.Status.READY
    assert document.error_message == ""
    assert document.page_count == 3
    assert list(document.pages.values_list("page_number", flat=True)) == [1, 2, 3]

    chunks = TextChunk.objects.filter(page__document=document).select_related("page")
    assert {chunk.page.page_number for chunk in chunks} == {1, 3}
    assert chunks.filter(page__page_number=3).count() > 1
    assert chunks.get(page__page_number=1).text == UZBEK_SAMPLE
    for chunk in chunks:
        vector = embedding_service.vector_from_bytes(bytes(chunk.embedding))
        assert vector.shape == (settings.EMBEDDING_DIMENSION,)
        assert np.linalg.norm(vector) == pytest.approx(1.0, rel=1e-5)
        sentence_count = len(split_sentences(chunk.text, SENTENCE_MAX_WORDS))
        sentences = embedding_service.matrix_from_bytes(
            bytes(chunk.sentence_embeddings), sentence_count
        )
        np.testing.assert_allclose(np.linalg.norm(sentences, axis=1), 1.0, rtol=1e-5)


def test_pdf_without_text_fails_with_clear_message(fake_model, create_document):
    document = create_document(["", ""])

    indexing_service.index_document(document.pk)

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert document.error_message == indexing_service.NO_TEXT_MESSAGE
    assert not DocumentPage.objects.exists()


def test_unreadable_file_fails(fake_model, create_document):
    document = create_document([UZBEK_SAMPLE])
    with open(document.file.path, "wb") as file:
        file.write(b"%PDF-1.7 broken")

    indexing_service.index_document(document.pk)

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert "PDF" in document.error_message


def test_embedding_failure_leaves_no_partial_data(monkeypatch, create_document):
    def broken_embed(texts):
        raise EmbeddingError("model crashed")

    monkeypatch.setattr(embedding_service, "embed_passages", broken_embed)
    document = create_document([LONG_PAGE])

    indexing_service.index_document(document.pk)

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert "model crashed" in document.error_message
    assert not DocumentPage.objects.exists()
    assert not TextChunk.objects.exists()


def test_unexpected_error_marks_document_failed(monkeypatch, create_document):
    def explode(texts):
        raise MemoryError

    monkeypatch.setattr(embedding_service, "embed_passages", explode)
    document = create_document([LONG_PAGE])

    indexing_service.index_document(document.pk)

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert document.error_message == indexing_service.UNEXPECTED_ERROR_MESSAGE


@pytest.mark.parametrize(
    "status", [Document.Status.PROCESSING, Document.Status.READY, Document.Status.FAILED]
)
def test_only_pending_documents_are_indexed(fake_model, create_document, status):
    document = create_document([LONG_PAGE], status=status)

    indexing_service.index_document(document.pk)

    document.refresh_from_db()
    assert document.status == status
    assert fake_model.received_inputs == []


def test_indexing_twice_does_not_duplicate_chunks(fake_model, create_document):
    document = create_document([LONG_PAGE])

    indexing_service.index_document(document.pk)
    chunk_count = TextChunk.objects.count()
    indexing_service.index_document(document.pk)

    assert TextChunk.objects.count() == chunk_count


def test_document_deleted_during_indexing_is_not_saved(monkeypatch, fake_model, create_document):
    document = create_document([LONG_PAGE])
    real_build_index = indexing_service._build_index

    def build_then_delete(doc):
        result = real_build_index(doc)
        Document.objects.filter(pk=doc.pk).delete()
        return result

    monkeypatch.setattr(indexing_service, "_build_index", build_then_delete)

    indexing_service.index_document(document.pk)

    assert not DocumentPage.objects.exists()
    assert not TextChunk.objects.exists()


def test_create_document_queues_task_after_commit(monkeypatch, django_capture_on_commit_callbacks):
    queued = []
    monkeypatch.setattr(indexing_service, "queue_indexing", queued.append)
    data = make_pdf([UZBEK_SAMPLE])
    upload = SimpleUploadedFile("maqola.pdf", data, content_type="application/pdf")

    with django_capture_on_commit_callbacks(execute=True):
        document = indexing_service.create_document(upload, data, page_count=1)
        assert queued == []

    assert queued == [document.pk]
    assert document.status == Document.Status.PENDING
    assert document.original_name == "maqola.pdf"
    assert document.content_hash == indexing_service.content_hash(data)


def test_queue_failure_marks_document_failed(monkeypatch, create_document):
    from documents import tasks

    def broker_down(document_id):
        raise OperationalError("Connection refused")

    monkeypatch.setattr(tasks.index_document_task, "delay", broker_down)
    document = create_document([UZBEK_SAMPLE])

    indexing_service.queue_indexing(document.pk)

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert document.error_message == indexing_service.QUEUE_UNAVAILABLE_MESSAGE


def test_celery_task_runs_indexing(fake_model, create_document):
    from documents.tasks import index_document_task

    document = create_document([LONG_PAGE])

    index_document_task.apply(args=[document.pk])

    document.refresh_from_db()
    assert document.status == Document.Status.READY


def test_concurrent_duplicate_upload_is_rejected_and_file_removed(create_document, media_root):
    data = make_pdf([UZBEK_SAMPLE])
    create_document(["birinchi"], content_hash=indexing_service.content_hash(data))
    files_before = set(media_root.rglob("*.pdf"))
    upload = SimpleUploadedFile("nusxa.pdf", data, content_type="application/pdf")

    with pytest.raises(indexing_service.DuplicateDocumentError):
        indexing_service.create_document(upload, data, page_count=1)

    assert set(media_root.rglob("*.pdf")) == files_before
    assert Document.objects.count() == 1


def make_stale(document: Document) -> None:
    Document.objects.filter(pk=document.pk).update(
        updated_at=Document.stalled_before() - timedelta(minutes=1)
    )


class TestRetryIndexing:
    def test_failed_document_is_reindexed(
        self, fake_model, create_document, django_capture_on_commit_callbacks, monkeypatch
    ):
        monkeypatch.setattr(indexing_service, "queue_indexing", indexing_service.index_document)
        document = create_document([LONG_PAGE], status=Document.Status.FAILED, error_message="x")

        with django_capture_on_commit_callbacks(execute=True):
            assert indexing_service.retry_indexing(document.pk) is True

        document.refresh_from_db()
        assert document.status == Document.Status.READY
        assert document.error_message == ""
        assert TextChunk.objects.filter(page__document=document).exists()

    @pytest.mark.parametrize("status", [Document.Status.PENDING, Document.Status.PROCESSING])
    def test_stalled_document_can_be_retried(self, create_document, monkeypatch, status):
        queued = []
        monkeypatch.setattr(indexing_service, "queue_indexing", queued.append)
        document = create_document([LONG_PAGE], status=status)
        make_stale(document)
        document.refresh_from_db()
        assert document.is_stalled and document.can_retry and not document.is_in_progress

        assert indexing_service.retry_indexing(document.pk) is True

        document.refresh_from_db()
        assert document.status == Document.Status.PENDING
        assert not document.is_stalled

    @pytest.mark.parametrize(
        "status", [Document.Status.PENDING, Document.Status.PROCESSING, Document.Status.READY]
    )
    def test_active_or_ready_documents_are_not_reset(self, create_document, monkeypatch, status):
        queued = []
        monkeypatch.setattr(indexing_service, "queue_indexing", queued.append)
        document = create_document([LONG_PAGE], status=status)

        assert indexing_service.retry_indexing(document.pk) is False

        document.refresh_from_db()
        assert document.status == status
        assert queued == []
