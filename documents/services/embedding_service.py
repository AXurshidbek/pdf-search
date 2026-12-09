"""Turning text into vectors with a local sentence-transformers model.

The model (``intfloat/multilingual-e5-small`` by default) is loaded lazily,
once per process, and reused for every later call. Loading takes a few
seconds and ~0.5 GB of RAM, so doing it per request or per chunk is not an
option.

E5 models are trained with input prefixes: documents must be embedded as
"passage: ..." and search queries as "query: ...". Using the wrong prefix (or
none) noticeably lowers retrieval quality.
"""

import logging
import threading

import numpy as np
from django.conf import settings
from sentence_transformers import SentenceTransformer

from .chunking_service import SENTENCE_MAX_WORDS, split_sentences, unify_apostrophes

logger = logging.getLogger(__name__)

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
VECTOR_DTYPE = np.float32

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


class EmbeddingError(Exception):
    """Raised when the model cannot be loaded or produces unusable vectors."""


def get_model() -> SentenceTransformer:
    """Return the shared model instance, loading it on first use.

    The lock makes sure that two threads serving the first requests at the
    same time do not both load the model.
    """
    global _model
    with _model_lock:
        if _model is None:
            _model = _load_model()
    return _model


def embed_passages(texts: list[str]) -> np.ndarray:
    """Embed document chunks. Returns a (len(texts), dimension) float32 matrix."""
    return _encode(texts, PASSAGE_PREFIX)


def embed_query(text: str) -> np.ndarray:
    """Embed a single search query. Returns a vector of length ``dimension``."""
    return _encode([text], QUERY_PREFIX)[0]


def embed_sentences(texts: list[str]) -> list[np.ndarray]:
    """Embed every sentence of every text in one batch.

    Returns one (number_of_sentences, dimension) matrix per text; row ``i``
    belongs to ``split_sentences(text, SENTENCE_MAX_WORDS)[i]``.
    """
    sentence_lists = [split_sentences(text, SENTENCE_MAX_WORDS) for text in texts]
    vectors = embed_passages([sentence for sentences in sentence_lists for sentence in sentences])

    matrices = []
    start = 0
    for sentences in sentence_lists:
        matrices.append(vectors[start : start + len(sentences)])
        start += len(sentences)
    return matrices


def vector_to_bytes(vector: np.ndarray) -> bytes:
    """Serialize one vector for storage in the database."""
    _check_dimension(vector.shape[-1])
    return vector.astype(VECTOR_DTYPE).tobytes()


def vector_from_bytes(data: bytes) -> np.ndarray:
    """Deserialize a stored vector, rejecting data of the wrong size."""
    expected_size = settings.EMBEDDING_DIMENSION * np.dtype(VECTOR_DTYPE).itemsize
    if len(data) != expected_size:
        raise EmbeddingError(
            f"Stored embedding has {len(data)} bytes, expected {expected_size} "
            f"({settings.EMBEDDING_DIMENSION} float32 values)."
        )
    return np.frombuffer(data, dtype=VECTOR_DTYPE)


def matrix_to_bytes(matrix: np.ndarray) -> bytes:
    """Serialize several vectors (one per row) for storage in the database."""
    _check_dimension(matrix.shape[-1])
    return matrix.astype(VECTOR_DTYPE).tobytes()


def matrix_from_bytes(data: bytes, rows: int) -> np.ndarray:
    """Deserialize ``rows`` stored vectors, rejecting data of the wrong size."""
    expected_size = rows * settings.EMBEDDING_DIMENSION * np.dtype(VECTOR_DTYPE).itemsize
    if len(data) != expected_size:
        raise EmbeddingError(
            f"Stored matrix has {len(data)} bytes, expected {expected_size} "
            f"({rows} vectors of {settings.EMBEDDING_DIMENSION} float32 values)."
        )
    return np.frombuffer(data, dtype=VECTOR_DTYPE).reshape(rows, settings.EMBEDDING_DIMENSION)


def _load_model() -> SentenceTransformer:
    model_name = settings.EMBEDDING_MODEL_NAME
    logger.info("Loading embedding model %s on %s", model_name, settings.EMBEDDING_DEVICE)
    try:
        model = SentenceTransformer(model_name, device=settings.EMBEDDING_DEVICE)
    except (OSError, ValueError) as exc:
        raise EmbeddingError(f"Embedding model '{model_name}' could not be loaded: {exc}") from exc

    _check_dimension(model.get_embedding_dimension())
    return model


def _encode(texts: list[str], prefix: str) -> np.ndarray:
    if not texts:
        return np.empty((0, settings.EMBEDDING_DIMENSION), dtype=VECTOR_DTYPE)

    inputs = [prefix + unify_apostrophes(text) for text in texts]
    try:
        vectors = get_model().encode(
            inputs,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except RuntimeError as exc:
        raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise EmbeddingError(f"Model returned an array of unexpected shape {vectors.shape}.")
    _check_dimension(vectors.shape[1])
    return vectors.astype(VECTOR_DTYPE, copy=False)


def _check_dimension(dimension: int | None) -> None:
    if dimension != settings.EMBEDDING_DIMENSION:
        raise EmbeddingError(
            f"Embedding dimension is {dimension}, but EMBEDDING_DIMENSION is "
            f"{settings.EMBEDDING_DIMENSION}. Check the model configuration."
        )
