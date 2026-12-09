"""Semantic search over the chunks of ready documents.

How a query is answered:

1. The query is cleaned and validated.
2. It is embedded with the "query: " prefix (embedding_service).
3. All stored chunk vectors of *ready* documents are stacked into a matrix.
4. Vectors are L2-normalized, so ``matrix @ query`` gives the cosine
   similarity of every chunk in one NumPy operation.
5. Chunks are sorted by similarity; only the best chunk of each page is kept
   (overlapping chunks of one page would otherwise crowd the list) and the
   top ``limit`` are returned.
6. Passages below ``SEARCH_MIN_SIMILARITY`` are dropped. E5 similarities are
   compressed into a high range: on the sample corpus even unrelated queries
   ("futbol chempionati") reach about 0.82, so the floor (0.80) only removes
   clearly weak passages; it cannot prove that a result is relevant.
7. A 150-word passage is too long to read as an answer, so for each result
   the sentence most similar to the query is picked as a highlighted snippet.
   Sentence vectors are computed once at indexing time and stored with the
   chunk. This only affects what is displayed, never the ranking or the score.

For the expected data size (a few thousand chunks of 384 floats, a few MB)
this brute-force scan takes milliseconds, so no vector database is needed.
"""

import logging
from dataclasses import dataclass

import numpy as np
from django.conf import settings

from documents.models import Document, TextChunk

from . import embedding_service
from .chunking_service import SENTENCE_MAX_WORDS, normalize_text, split_sentences
from .embedding_service import EmbeddingError

logger = logging.getLogger(__name__)


class SearchError(Exception):
    """A search that cannot be run; the message is shown to the user."""


# Up to this many words of the neighbouring sentences are shown around the
# best-matching sentence.
SNIPPET_CONTEXT_WORDS = 12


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

    @property
    def similarity_percent(self) -> float:
        """Cosine similarity shown as a percentage (negative values shown as 0)."""
        return round(max(self.similarity, 0.0) * 100, 1)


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
    """Return up to ``limit`` passages most similar to ``query``, best first."""
    query = clean_query(query)
    limit = limit or settings.SEARCH_RESULT_LIMIT

    chunk_ids, page_ids, matrix = _load_ready_vectors()
    if not chunk_ids:
        raise SearchError(
            "Qidirish uchun tayyor hujjat yoʻq. PDF yuklang yoki indekslash tugashini kuting."
        )

    query_vector = embedding_service.embed_query(query)
    matches = rank_by_similarity(matrix, query_vector, page_ids, limit)
    return _build_results(
        [
            (chunk_ids[index], score)
            for index, score in matches
            if score >= settings.SEARCH_MIN_SIMILARITY
        ],
        query_vector,
    )


def rank_by_similarity(
    matrix: np.ndarray, query_vector: np.ndarray, group_ids: list[int], limit: int
) -> list[tuple[int, float]]:
    """Rank rows of ``matrix`` by cosine similarity to ``query_vector``.

    Both sides must be L2-normalized; then the dot product *is* the cosine
    similarity. Only the best row of each group (page) is kept.
    Returns ``(row_index, similarity)`` pairs, highest similarity first.
    """
    scores = matrix @ query_vector
    order = np.argsort(-scores, kind="stable")

    matches: list[tuple[int, float]] = []
    seen_groups: set[int] = set()
    for index in order:
        if group_ids[index] in seen_groups:
            continue
        seen_groups.add(group_ids[index])
        matches.append((int(index), float(scores[index])))
        if len(matches) == limit:
            break
    return matches


def _load_ready_vectors() -> tuple[list[int], list[int], np.ndarray]:
    """Load the embeddings of every chunk that belongs to a ready document.

    Chunks whose stored vector has the wrong size (for example, indexed with
    a different model) are skipped and logged instead of breaking the search.
    """
    rows = TextChunk.objects.filter(page__document__status=Document.Status.READY).values_list(
        "id", "page_id", "embedding"
    )

    chunk_ids: list[int] = []
    page_ids: list[int] = []
    vectors: list[np.ndarray] = []
    for chunk_id, page_id, data in rows.iterator():
        try:
            vectors.append(embedding_service.vector_from_bytes(bytes(data)))
        except EmbeddingError as exc:
            logger.warning("Skipping chunk %s with an invalid embedding: %s", chunk_id, exc)
            continue
        chunk_ids.append(chunk_id)
        page_ids.append(page_id)

    if not vectors:
        return [], [], np.empty((0, settings.EMBEDDING_DIMENSION), dtype=np.float32)
    return chunk_ids, page_ids, np.vstack(vectors)


def _build_results(
    matches: list[tuple[int, float]], query_vector: np.ndarray
) -> list[SearchResult]:
    chunks = TextChunk.objects.select_related("page__document").in_bulk(
        [chunk_id for chunk_id, _ in matches]
    )
    # A document may have been deleted while we were ranking.
    found = [(chunks[chunk_id], score) for chunk_id, score in matches if chunk_id in chunks]
    snippets = pick_snippets([chunk for chunk, _ in found], query_vector)
    return [
        SearchResult(
            document_name=chunk.page.document.original_name,
            document_id=chunk.page.document_id,
            page_number=chunk.page.page_number,
            text=chunk.text,
            similarity=score,
            snippet=snippet,
        )
        for (chunk, score), snippet in zip(found, snippets, strict=True)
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
