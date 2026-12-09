"""Second-stage scoring of search candidates with a cross-encoder.

The embedding model compares a query vector with passage vectors that were
computed separately, so it only knows that both are "about the same topic".
That is why "Amir Temur qayerda tugʻilgan?" ranked a page saying Navoiy "was
born in Herat during the reign of Amir Temur's son" so high. A cross-encoder
reads the query and the passage *together* and scores whether the passage
answers the query. It is far too slow to run over every chunk, so it only
re-scores the few best candidates of the hybrid (dense + BM25) ranking.

Its score is a raw logit, not a probability and not a cosine similarity:
higher means more relevant. On the evaluation set the best passage for a
query without an answer never scored above 0.01, and a correct first answer
never scored below 0.37, so the default threshold is 0.2 (see README,
"Relevance threshold").
"""

import logging
import threading

import numpy as np
from django.conf import settings
from sentence_transformers import CrossEncoder

from .chunking_service import unify_apostrophes

logger = logging.getLogger(__name__)

_model: CrossEncoder | None = None
_model_lock = threading.Lock()


class RerankingError(Exception):
    """Raised when the reranker cannot be loaded or fails to score."""


def is_enabled() -> bool:
    return bool(settings.RERANKER_MODEL_NAME)


def get_model() -> CrossEncoder:
    """Return the shared cross-encoder, loading it on first use."""
    global _model
    with _model_lock:
        if _model is None:
            _model = _load_model()
    return _model


def score(query: str, passages: list[str]) -> np.ndarray:
    """Relevance score of each passage for ``query`` (higher is more relevant)."""
    if not passages:
        return np.empty(0, dtype=np.float32)
    pairs = [(unify_apostrophes(query), unify_apostrophes(passage)) for passage in passages]
    try:
        scores = get_model().predict(
            pairs, batch_size=len(pairs), convert_to_numpy=True, show_progress_bar=False
        )
    except RuntimeError as exc:
        raise RerankingError(f"Reranking failed: {exc}") from exc
    return np.asarray(scores, dtype=np.float32).reshape(len(passages))


def _load_model() -> CrossEncoder:
    model_name = settings.RERANKER_MODEL_NAME
    logger.info("Loading reranker model %s", model_name)
    try:
        return CrossEncoder(
            model_name,
            device=settings.EMBEDDING_DEVICE,
            max_length=settings.RERANKER_MAX_LENGTH,
        )
    except (OSError, ValueError) as exc:
        raise RerankingError(f"Reranker model '{model_name}' could not be loaded: {exc}") from exc
