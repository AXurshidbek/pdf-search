import numpy as np
import pytest

from documents.services import embedding_service
from documents.services.embedding_service import EmbeddingError


def test_passages_and_queries_get_e5_prefixes(fake_model):
    embedding_service.embed_passages(["Toshkent shahri"])
    embedding_service.embed_query("poytaxt")

    assert fake_model.received_inputs == ["passage: Toshkent shahri", "query: poytaxt"]


def test_model_input_has_unified_apostrophes(fake_model):
    embedding_service.embed_query("oʻzbek tili")

    assert fake_model.received_inputs == ["query: o'zbek tili"]


def test_embeddings_have_configured_dimension_and_unit_length(fake_model, settings):
    vectors = embedding_service.embed_passages(["bir", "ikki uch", "tort besh olti"])

    assert vectors.shape == (3, settings.EMBEDDING_DIMENSION)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


def test_embed_query_returns_single_vector(fake_model, settings):
    assert embedding_service.embed_query("soʻrov").shape == (settings.EMBEDDING_DIMENSION,)


def test_empty_input_does_not_call_model(fake_model, settings):
    vectors = embedding_service.embed_passages([])

    assert vectors.shape == (0, settings.EMBEDDING_DIMENSION)
    assert fake_model.received_inputs == []


def test_wrong_model_dimension_is_rejected(fake_model, settings):
    settings.EMBEDDING_DIMENSION = fake_model.dimension + 1

    with pytest.raises(EmbeddingError, match="dimension"):
        embedding_service.embed_passages(["matn"])


def test_model_runtime_error_becomes_embedding_error(monkeypatch):
    class BrokenModel:
        def encode(self, *args, **kwargs):
            raise RuntimeError("out of memory")

    monkeypatch.setattr(embedding_service, "get_model", lambda: BrokenModel())

    with pytest.raises(EmbeddingError, match="out of memory"):
        embedding_service.embed_query("matn")


def test_model_load_failure_becomes_embedding_error(monkeypatch, settings):
    def fail_to_load(*args, **kwargs):
        raise OSError("model not found")

    monkeypatch.setattr(embedding_service, "SentenceTransformer", fail_to_load)
    monkeypatch.setattr(embedding_service, "_model", None)

    with pytest.raises(EmbeddingError, match="could not be loaded"):
        embedding_service.get_model()


def test_vector_bytes_round_trip(settings):
    vector = np.random.default_rng(0).random(settings.EMBEDDING_DIMENSION, dtype=np.float32)

    restored = embedding_service.vector_from_bytes(embedding_service.vector_to_bytes(vector))

    np.testing.assert_array_equal(restored, vector)


def test_vector_from_bytes_rejects_wrong_size(settings):
    data = np.zeros(settings.EMBEDDING_DIMENSION - 1, dtype=np.float32).tobytes()

    with pytest.raises(EmbeddingError, match="expected"):
        embedding_service.vector_from_bytes(data)


def test_vector_to_bytes_rejects_wrong_dimension(settings):
    with pytest.raises(EmbeddingError):
        embedding_service.vector_to_bytes(np.zeros(settings.EMBEDDING_DIMENSION + 1))


def test_embed_sentences_returns_one_matrix_per_text(fake_model, settings):
    matrices = embedding_service.embed_sentences(["Bir. Ikki gap.", "Uchinchi."])

    assert [matrix.shape for matrix in matrices] == [
        (2, settings.EMBEDDING_DIMENSION),
        (1, settings.EMBEDDING_DIMENSION),
    ]
    assert fake_model.received_inputs == [
        "passage: Bir.",
        "passage: Ikki gap.",
        "passage: Uchinchi.",
    ]


def test_matrix_bytes_round_trip_and_validation(settings):
    matrix = np.random.default_rng(1).random((3, settings.EMBEDDING_DIMENSION), dtype=np.float32)
    data = embedding_service.matrix_to_bytes(matrix)

    np.testing.assert_array_equal(embedding_service.matrix_from_bytes(data, 3), matrix)
    with pytest.raises(EmbeddingError, match="expected"):
        embedding_service.matrix_from_bytes(data, 2)
