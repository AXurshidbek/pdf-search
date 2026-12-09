"""Document lifecycle: accepting an upload and building its search index.

Indexing pipeline (run by a Celery worker, see tasks.py):

    pending -> processing -> extract pages -> chunk -> embed -> save -> ready
                         \\-> failed (with an error message)

All slow work (PDF parsing and embedding) happens in memory first. Pages,
chunks and the final "ready" status are then written in a single database
transaction, so a failure can never leave a half-indexed document behind.
"""

import hashlib
import logging
from dataclasses import dataclass

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from django.db import IntegrityError, transaction
from django.db.models import Q
from django.utils import timezone
from kombu.exceptions import OperationalError

from documents.models import Document, DocumentPage, TextChunk

from . import embedding_service, pdf_service
from .chunking_service import Chunk, chunk_pages
from .embedding_service import EmbeddingError
from .pdf_service import PageText, PdfError

logger = logging.getLogger(__name__)

NO_TEXT_MESSAGE = (
    "PDF faylda ajratib olinadigan matn topilmadi. Ehtimol, bu skanerlangan "
    "(rasm koʻrinishidagi) hujjat — bunday fayllar uchun OCR qoʻllab-quvvatlanmaydi."
)
QUEUE_UNAVAILABLE_MESSAGE = (
    "Indekslash navbatiga ulanib boʻlmadi. Hujjatni oʻchirib, qayta yuklang."
)
UNEXPECTED_ERROR_MESSAGE = "Kutilmagan xatolik yuz berdi. Batafsil maʼlumot server jurnalida."


class IndexingError(Exception):
    """A document that cannot be indexed; the message is shown to the user."""


class DuplicateDocumentError(Exception):
    """The same file content has already been uploaded."""


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_document(uploaded_file: UploadedFile, data: bytes, page_count: int) -> Document:
    """Save an already validated upload and queue it for indexing.

    The task is queued only after the transaction commits, so the worker
    can never pick up a document row that does not exist yet.

    Raises DuplicateDocumentError if an identical file was saved concurrently
    (the form already rejects known duplicates; the unique constraint is the
    final guard).
    """
    document = Document(
        original_name=uploaded_file.name,
        content_hash=content_hash(data),
        page_count=page_count,
    )
    document.file.save(uploaded_file.name, uploaded_file, save=False)
    try:
        with transaction.atomic():
            document.save()
            transaction.on_commit(lambda: queue_indexing(document.pk))
    except IntegrityError as exc:
        document.file.delete(save=False)
        raise DuplicateDocumentError from exc
    return document


def queue_indexing(document_id: int) -> None:
    """Send the indexing task to Celery; mark the document failed if Redis is down."""
    # Imported here because tasks.py imports this module.
    from documents.tasks import index_document_task

    try:
        index_document_task.delay(document_id)
    except OperationalError:
        logger.exception("Could not queue indexing for document %s", document_id)
        _mark_failed(document_id, QUEUE_UNAVAILABLE_MESSAGE)


def retry_indexing(document_id: int) -> bool:
    """Queue a failed or stalled document for indexing again.

    The status check and the reset are one UPDATE, so a document that is
    being indexed normally right now can never be reset. Returns False if the
    document cannot be retried.
    """
    retryable = Q(status=Document.Status.FAILED) | Q(
        status__in=Document.IN_PROGRESS_STATUSES, updated_at__lt=Document.stalled_before()
    )
    with transaction.atomic():
        reset = Document.objects.filter(retryable, pk=document_id).update(
            status=Document.Status.PENDING, error_message="", updated_at=timezone.now()
        )
        if not reset:
            return False
        # Indexing writes pages in one transaction, so none should exist;
        # removing them keeps a retry safe even if that ever changes.
        DocumentPage.objects.filter(document_id=document_id).delete()
        transaction.on_commit(lambda: queue_indexing(document_id))
    logger.info("Document %s queued for indexing again", document_id)
    return True


def index_document(document_id: int) -> None:
    """Build the search index for one document.

    Safe to call more than once: only a document in the "pending" state is
    processed, and the switch to "processing" is a single atomic UPDATE.
    """
    claimed = Document.objects.filter(pk=document_id, status=Document.Status.PENDING).update(
        status=Document.Status.PROCESSING, error_message="", updated_at=timezone.now()
    )
    if not claimed:
        logger.info("Document %s is not pending, skipping indexing", document_id)
        return

    document = Document.objects.get(pk=document_id)
    logger.info("Indexing document %s (%s)", document.pk, document.original_name)
    try:
        pages, chunks = _build_index(document)
    except IndexingError as exc:
        _mark_failed(document_id, str(exc))
        return
    except Exception:
        # Last line of defence: whatever goes wrong, the document must not
        # stay in "processing" forever. The traceback goes to the log.
        logger.exception("Unexpected error while indexing document %s", document_id)
        _mark_failed(document_id, UNEXPECTED_ERROR_MESSAGE)
        return

    _save_index(document_id, pages, chunks)


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk with its serialized passage and per-sentence embeddings."""

    chunk: Chunk
    embedding: bytes
    sentence_embeddings: bytes


def _build_index(document: Document) -> tuple[list[PageText], list[EmbeddedChunk]]:
    """Extract, chunk and embed the document in memory (no database writes)."""
    try:
        pages = pdf_service.extract_pages(document.file.path)
    except PdfError as exc:
        raise IndexingError(str(exc)) from exc

    chunks = chunk_pages(pages, settings.CHUNK_SIZE_WORDS, settings.CHUNK_OVERLAP_WORDS)
    if not chunks:
        raise IndexingError(NO_TEXT_MESSAGE)

    texts = [chunk.text for chunk in chunks]
    try:
        vectors = embedding_service.embed_passages(texts)
        sentence_matrices = embedding_service.embed_sentences(texts)
        embedded = [
            EmbeddedChunk(
                chunk=chunk,
                embedding=embedding_service.vector_to_bytes(vector),
                sentence_embeddings=embedding_service.matrix_to_bytes(matrix),
            )
            for chunk, vector, matrix in zip(chunks, vectors, sentence_matrices, strict=True)
        ]
    except EmbeddingError as exc:
        raise IndexingError(f"Matn vektorlarini hisoblashda xatolik: {exc}") from exc

    return pages, embedded


def _save_index(document_id: int, pages: list[PageText], chunks: list[EmbeddedChunk]) -> None:
    with transaction.atomic():
        # The user may have deleted the document while it was being processed.
        if not Document.objects.filter(pk=document_id).exists():
            logger.info("Document %s was deleted during indexing", document_id)
            return

        page_rows = DocumentPage.objects.bulk_create(
            DocumentPage(document_id=document_id, page_number=page.page_number, text=page.text)
            for page in pages
        )
        page_ids = {row.page_number: row.pk for row in page_rows}
        TextChunk.objects.bulk_create(
            TextChunk(
                page_id=page_ids[item.chunk.page_number],
                position=item.chunk.position,
                text=item.chunk.text,
                embedding=item.embedding,
                sentence_embeddings=item.sentence_embeddings,
            )
            for item in chunks
        )
        Document.objects.filter(pk=document_id).update(
            status=Document.Status.READY,
            page_count=len(pages),
            error_message="",
            updated_at=timezone.now(),
        )
    logger.info("Document %s is ready: %d chunks", document_id, len(chunks))


def _mark_failed(document_id: int, message: str) -> None:
    Document.objects.filter(pk=document_id).update(
        status=Document.Status.FAILED, error_message=message, updated_at=timezone.now()
    )
