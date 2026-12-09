"""Hybrid search with reranking over the chunks of ready documents.

How a query is answered:

1. The query is cleaned and validated.
2. **Dense retrieval.** The query is embedded ("query: " prefix) and compared
   with every stored chunk vector. Vectors are L2-normalized, so
   ``matrix @ query`` is the cosine similarity of every chunk at once.
3. **Lexical retrieval.** BM25 scores every chunk by the (stemmed) query
   words it contains. This catches exact names, places and rare terms that
   embeddings blur (see lexical_service).
4. **Fusion.** The two rankings are merged with Reciprocal Rank Fusion:
   ``1 / (60 + dense_rank) + 1 / (60 + bm25_rank)``. RRF uses only ranks, so
   the incompatible score scales (cosine 0.8–0.9, BM25 0–30) do not matter,
   and keyword matching can add evidence but never replace the semantic rank.
5. **Reranking.** The best ``SEARCH_CANDIDATES`` chunks are re-scored by a
   cross-encoder that reads query and passage together (reranking_service).
6. **Relevance threshold.** Chunks whose reranker score is below
   ``SEARCH_MIN_RELEVANCE`` are dropped, then the best chunk of each page is
   kept, up to ``limit`` results. Cosine similarity alone cannot do this:
   E5 gives unrelated queries about the same scores (≈0.82–0.85) as real
   answers (≈0.83–0.92), measured on the evaluation set.
7. For display, the sentence most similar to the query is highlighted
   (sentence vectors are stored at indexing time).

If no reranker is configured (``RERANKER_MODEL_NAME`` empty) the fused order
is used and the old cosine floor ``SEARCH_MIN_SIMILARITY`` is the only filter.

For the expected data size (thousands of chunks) a brute-force scan takes
milliseconds; the cost of a search is dominated by the reranker.
"""

import logging
import threading
from dataclasses import dataclass

import numpy as np
from django.conf import settings
from django.db.models import Count, Max

from documents.models import Document, TextChunk

from . import embedding_service, reranking_service
from .chunking_service import SENTENCE_MAX_WORDS, normalize_text, split_sentences
from .embedding_service import EmbeddingError
from .lexical_service import BM25Index

logger = logging.getLogger(__name__)


class SearchError(Exception):
    """A search that cannot be run; the message is shown to the user."""


# Standard RRF constant: damps the influence of the very top ranks so that
# one ranking cannot dominate the other.
RRF_K = 60

# Up to this many words of the neighbouring sentences are shown around the
# best-matching sentence.
SNIPPET_CONTEXT_WORDS = 12

# Reranker scores at or above these values are labelled "high" / "medium".
# Chosen from the evaluation set: correct top answers had a median score of
# about 4, the weakest correct answers scored between 0 and 1.5.
HIGH_RELEVANCE = 4.0
MEDIUM_RELEVANCE = 1.5


@dataclass(frozen=True)
class Snippet:
    """The best-matching sentence of a passage with a little context around it."""

    before: str
    match: str
    after: str


@dataclass(frozen=True)
class SearchResult:
    document_name: str
    document_id: int
    page_number: int
    text: str
    similarity: float
    snippet: Snippet
    relevance: float | None = None

    @property
    def similarity_percent(self) -> float:
        """Cosine similarity shown as a percentage (negative values shown as 0)."""
        return round(max(self.similarity, 0.0) * 100, 1)

    @property
    def relevance_level(self) -> str | None:
        """ "high", "medium" or "low" from the reranker score, if there is one."""
        if self.relevance is None:
            return None
        if self.relevance >= HIGH_RELEVANCE:
            return "high"
        if self.relevance >= MEDIUM_RELEVANCE:
            return "medium"
        return "low"


@dataclass(frozen=True)
class SearchIndex:
    """Everything needed to rank the chunks of ready documents, kept in memory."""

    chunk_ids: list[int]
    page_ids: list[int]
    texts: list[str]
    matrix: np.ndarray
    bm25: BM25Index


def clean_query(query: str) -> str:
    """Normalize whitespace/Unicode and reject queries too short to search for."""
    query = normalize_text(query or "")
    if not query:
        raise SearchError("Qidiruv soʻrovini kiriting.")
    if len(query) < settings.SEARCH_MIN_QUERY_LENGTH:
        raise SearchError(
            f"Soʻrov juda qisqa: kamida {settings.SEARCH_MIN_QUERY_LENGTH} ta belgi kiriting."
        )
    return query


def search(query: str, limit: int | None = None) -> list[SearchResult]:
    """Return up to ``limit`` relevant passages for ``query``, best first.

    The list may be shorter than ``limit`` or empty: passages that do not
    pass the relevance threshold are never shown just to fill the list.
    """
    query = clean_query(query)
    limit = limit or settings.SEARCH_RESULT_LIMIT

    index = get_index()
    if not index.chunk_ids:
        raise SearchError(
            "Qidirish uchun tayyor hujjat yoʻq. PDF yuklang yoki indekslash tugashini kuting."
        )

    query_vector = embedding_service.embed_query(query)
    similarities = index.matrix @ query_vector
    if settings.SEARCH_USE_BM25:
        fused = fuse_rankings(similarities, index.bm25.scores(query))
    else:
        fused = similarities

    if reranking_service.is_enabled():
        candidates = top_indices(fused, settings.SEARCH_CANDIDATES)
        scores = reranking_service.score(query, [index.texts[row] for row in candidates])
        ranked = [
            (row, float(score))
            for row, score in zip(candidates, scores, strict=True)
            if score >= settings.SEARCH_MIN_RELEVANCE
        ]
        ranked.sort(key=lambda item: -item[1])
    else:
        ranked = [
            (row, None)
            for row in top_indices(fused, len(fused))
            if similarities[row] >= settings.SEARCH_MIN_SIMILARITY
        ]

    matches = best_per_group(ranked, index.page_ids, limit)
    return _build_results(
        [(index.chunk_ids[row], float(similarities[row]), score) for row, score in matches],
        query_vector,
    )


def fuse_rankings(dense: np.ndarray, lexical: np.ndarray, k: int = RRF_K) -> np.ndarray:
    """Reciprocal Rank Fusion of the dense and the BM25 ranking of the same rows.

    Each ranking contributes ``1 / (k + rank)`` (rank 1 = best). Every row
    has a dense rank; a BM25 score of 0 means "no query word occurs here",
    which is not a rank, so such rows get no lexical contribution.
    """
    return _reciprocal_ranks(dense, k) + np.where(lexical > 0, _reciprocal_ranks(lexical, k), 0.0)


def _reciprocal_ranks(scores: np.ndarray, k: int) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return 1.0 / (k + ranks)


def top_indices(scores: np.ndarray, count: int) -> list[int]:
    """Indices of the ``count`` highest scores, best first."""
    return [int(row) for row in np.argsort(-scores, kind="stable")[:count]]


def best_per_group(
    ranked: list[tuple[int, float | None]], group_ids: list[int], limit: int
) -> list[tuple[int, float | None]]:
    """Keep the first (best) entry of each group (page), up to ``limit`` entries."""
    matches = []
    seen: set[int] = set()
    for row, score in ranked:
        if group_ids[row] in seen:
            continue
        seen.add(group_ids[row])
        matches.append((row, score))
        if len(matches) == limit:
            break
    return matches


def rank_by_similarity(
    matrix: np.ndarray, query_vector: np.ndarray, group_ids: list[int], limit: int
) -> list[tuple[int, float]]:
    """Rank rows of ``matrix`` by cosine similarity, best row per group only.

    Both sides must be L2-normalized; then the dot product *is* the cosine
    similarity. Returns ``(row_index, similarity)`` pairs, best first.
    """
    scores = matrix @ query_vector
    ranked = [(row, float(scores[row])) for row in top_indices(scores, len(scores))]
    return best_per_group(ranked, group_ids, limit)


_index_cache: tuple[tuple, SearchIndex] | None = None
_index_lock = threading.Lock()


def get_index() -> SearchIndex:
    """The search index of all ready chunks, rebuilt only when they change.

    Chunks are written in one transaction together with the document's
    "ready" status (which updates ``updated_at``) and deleted with the
    document, so these numbers change whenever the set of chunks changes.
    """
    global _index_cache
    ready = TextChunk.objects.filter(page__document__status=Document.Status.READY)
    documents = Document.objects.filter(status=Document.Status.READY).aggregate(
        count=Count("id"), last_change=Max("updated_at")
    )
    chunks = ready.aggregate(count=Count("id"), last_id=Max("id"))
    signature = (*documents.values(), *chunks.values())
    with _index_lock:
        if _index_cache is None or _index_cache[0] != signature:
            _index_cache = (signature, _build_index(ready))
        return _index_cache[1]


def clear_index_cache() -> None:
    global _index_cache
    with _index_lock:
        _index_cache = None


def _build_index(chunks) -> SearchIndex:
    """Load vectors and texts of the given chunks and build the BM25 index.

    Chunks whose stored vector has the wrong size (for example, indexed with
    a different model) are skipped and logged instead of breaking the search.
    """
    chunk_ids: list[int] = []
    page_ids: list[int] = []
    texts: list[str] = []
    vectors: list[np.ndarray] = []
    rows = chunks.values_list("id", "page_id", "text", "embedding")
    for chunk_id, page_id, text, data in rows.iterator():
        try:
            vectors.append(embedding_service.vector_from_bytes(bytes(data)))
        except EmbeddingError as exc:
            logger.warning("Skipping chunk %s with an invalid embedding: %s", chunk_id, exc)
            continue
        chunk_ids.append(chunk_id)
        page_ids.append(page_id)
        texts.append(text)

    if vectors:
        matrix = np.vstack(vectors)
    else:
        matrix = np.empty((0, settings.EMBEDDING_DIMENSION), dtype=np.float32)
    return SearchIndex(chunk_ids, page_ids, texts, matrix, BM25Index(texts))


def _build_results(
    matches: list[tuple[int, float, float | None]], query_vector: np.ndarray
) -> list[SearchResult]:
    chunks = TextChunk.objects.select_related("page__document").in_bulk(
        [chunk_id for chunk_id, _, _ in matches]
    )
    # A document may have been deleted while we were ranking.
    found = [(chunks[chunk_id], sim, rel) for chunk_id, sim, rel in matches if chunk_id in chunks]
    snippets = pick_snippets([chunk for chunk, _, _ in found], query_vector)
    return [
        SearchResult(
            document_name=chunk.page.document.original_name,
            document_id=chunk.page.document_id,
            page_number=chunk.page.page_number,
            text=chunk.text,
            similarity=similarity,
            snippet=snippet,
            relevance=relevance,
        )
        for (chunk, similarity, relevance), snippet in zip(found, snippets, strict=True)
    ]


def pick_snippets(chunks: list[TextChunk], query_vector: np.ndarray) -> list[Snippet]:
    """For each chunk, find the sentence most similar to the query."""
    sentence_lists = [split_sentences(chunk.text, SENTENCE_MAX_WORDS) for chunk in chunks]
    matrices = _sentence_vectors(chunks, sentence_lists)
    return [
        _snippet_around(sentences, int(np.argmax(matrix @ query_vector)))
        for sentences, matrix in zip(sentence_lists, matrices, strict=True)
    ]


def _sentence_vectors(chunks: list[TextChunk], sentence_lists: list[list[str]]) -> list[np.ndarray]:
    """Stored sentence vectors of each chunk, computed now where they are missing.

    Vectors are missing for chunks indexed before they were stored, and
    unusable if the sentence count no longer matches (e.g. after a change
    to the sentence splitter). Those are embedded now, in one batch.
    """
    matrices: list[np.ndarray | None] = []
    for chunk, sentences in zip(chunks, sentence_lists, strict=True):
        stored = bytes(chunk.sentence_embeddings)
        try:
            matrices.append(embedding_service.matrix_from_bytes(stored, len(sentences)))
        except EmbeddingError:
            matrices.append(None)

    missing = [index for index, matrix in enumerate(matrices) if matrix is None]
    if missing:
        computed = embedding_service.embed_sentences([chunks[index].text for index in missing])
        for index, matrix in zip(missing, computed, strict=True):
            matrices[index] = matrix
    return matrices


def _snippet_around(sentences: list[str], index: int) -> Snippet:
    before = sentences[index - 1].split() if index > 0 else []
    after = sentences[index + 1].split() if index + 1 < len(sentences) else []
    return Snippet(
        before=_tail(before, SNIPPET_CONTEXT_WORDS),
        match=sentences[index],
        after=_head(after, SNIPPET_CONTEXT_WORDS),
    )


def _tail(words: list[str], count: int) -> str:
    text = " ".join(words[-count:])
    return f"… {text}" if len(words) > count else text


def _head(words: list[str], count: int) -> str:
    text = " ".join(words[:count])
    return f"{text} …" if len(words) > count else text
