from datetime import timedelta

from django.conf import settings
from django.db import models, transaction
from django.utils import timezone


class Document(models.Model):
    """An uploaded PDF and the state of its indexing."""

    class Status(models.TextChoices):
        PENDING = "pending", "Navbatda"
        PROCESSING = "processing", "Qayta ishlanmoqda"
        READY = "ready", "Tayyor"
        FAILED = "failed", "Xatolik"

    file = models.FileField(upload_to="documents/")
    original_name = models.CharField(max_length=255)
    # SHA-256 of the file content; used to reject the same PDF uploaded twice.
    content_hash = models.CharField(max_length=64, unique=True)
    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.PENDING, db_index=True
    )
    error_message = models.TextField(blank=True)
    page_count = models.PositiveIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return self.original_name

    IN_PROGRESS_STATUSES = (Status.PENDING, Status.PROCESSING)

    @classmethod
    def stalled_before(cls):
        """Documents still in progress last updated before this moment are stalled."""
        return timezone.now() - timedelta(minutes=settings.INDEXING_TIMEOUT_MINUTES)

    @property
    def is_stalled(self) -> bool:
        """Indexing started but never finished, e.g. because the worker was killed."""
        return self.status in self.IN_PROGRESS_STATUSES and self.updated_at < self.stalled_before()

    @property
    def is_in_progress(self) -> bool:
        return self.status in self.IN_PROGRESS_STATUSES and not self.is_stalled

    @property
    def can_retry(self) -> bool:
        return self.status == self.Status.FAILED or self.is_stalled

    def delete(self, *args, **kwargs):
        """Delete the database rows (pages and chunks cascade) and the stored PDF.

        The file is removed only after the transaction commits, so a rolled-back
        delete never leaves a database row pointing to a missing file.
        """
        file_name = self.file.name
        storage = self.file.storage
        result = super().delete(*args, **kwargs)
        if file_name:
            transaction.on_commit(lambda: storage.delete(file_name))
        return result


class DocumentPage(models.Model):
    """Text of a single PDF page, keyed by its original 1-based page number."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="pages")
    page_number = models.PositiveIntegerField()
    text = models.TextField(blank=True)

    class Meta:
        ordering = ["document", "page_number"]
        constraints = [
            models.UniqueConstraint(
                fields=["document", "page_number"], name="unique_page_per_document"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.document} — {self.page_number}-bet"


class TextChunk(models.Model):
    """A searchable passage from one page together with its embedding.

    A chunk never spans two pages, so its page number is always exact.
    The embedding is stored as raw float32 bytes (see embedding_service).
    """

    page = models.ForeignKey(DocumentPage, on_delete=models.CASCADE, related_name="chunks")
    position = models.PositiveIntegerField(help_text="Order of the chunk within its page.")
    text = models.TextField()
    embedding = models.BinaryField()
    # One vector per sentence of ``text`` (see embedding_service.embed_sentences),
    # used to pick the highlighted snippet in search results.
    sentence_embeddings = models.BinaryField(default=b"")

    class Meta:
        ordering = ["page", "position"]
        constraints = [
            models.UniqueConstraint(fields=["page", "position"], name="unique_chunk_position"),
        ]

    def __str__(self) -> str:
        return f"{self.page} #{self.position}"
