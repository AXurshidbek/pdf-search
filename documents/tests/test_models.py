from pathlib import Path

import pytest
from django.db import IntegrityError

from documents.models import Document, DocumentPage, TextChunk


@pytest.mark.django_db(transaction=True)
def test_deleting_document_removes_pages_chunks_and_file(create_document):
    document = create_document(["Matn"])
    page = DocumentPage.objects.create(document=document, page_number=1, text="Matn")
    TextChunk.objects.create(page=page, position=0, text="Matn", embedding=b"\x00" * 8)
    file_path = Path(document.file.path)
    assert file_path.exists()

    document.delete()

    assert not Document.objects.exists()
    assert not DocumentPage.objects.exists()
    assert not TextChunk.objects.exists()
    assert not file_path.exists()


def test_page_numbers_are_unique_per_document(create_document):
    document = create_document(["Matn"])
    DocumentPage.objects.create(document=document, page_number=1, text="a")

    with pytest.raises(IntegrityError):
        DocumentPage.objects.create(document=document, page_number=1, text="b")


def test_new_document_is_pending(create_document):
    document = create_document(["Matn"])

    assert document.status == Document.Status.PENDING
    assert document.is_in_progress
