import hashlib
import zlib

import numpy as np
import pymupdf
import pytest
from django.core.files.base import ContentFile

from documents.models import Document
from documents.services import embedding_service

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


class FakeEmbeddingModel:
    """Stand-in for SentenceTransformer that needs no download.

    Each word (prefix removed) is hashed into one of ``dimension`` buckets, so
    texts sharing words get similar vectors and ranking tests stay meaningful.
    """

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.received_inputs: list[str] = []

    def encode(self, inputs, normalize_embeddings, **kwargs):
        self.received_inputs.extend(inputs)
        vectors = np.zeros((len(inputs), self.dimension), dtype=np.float32)
        for row, text in enumerate(inputs):
            for word in text.split(": ", 1)[-1].lower().split():
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors /= np.where(norms == 0, 1, norms)
        return vectors


@pytest.fixture
def fake_model(monkeypatch, settings):
    model = FakeEmbeddingModel(settings.EMBEDDING_DIMENSION)
    monkeypatch.setattr(embedding_service, "get_model", lambda: model)
    return model
