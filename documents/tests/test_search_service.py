import numpy as np
import pytest

from documents.models import Document, DocumentPage, TextChunk
from documents.services import embedding_service, search_service
from documents.services.search_service import (
    SearchError,
    SearchResult,
    Snippet,
    best_per_group,
    fuse_rankings,
    pick_snippets,
    rank_by_similarity,
    top_indices,
)


def add_page(document: Document, page_number: int, *chunk_texts: str) -> DocumentPage:
    """Store a page and its chunks, embedded with the active (fake) model."""
    page = DocumentPage.objects.create(
        document=document, page_number=page_number, text=" ".join(chunk_texts)
    )
    vectors = embedding_service.embed_passages(list(chunk_texts))
    for position, (text, vector) in enumerate(zip(chunk_texts, vectors, strict=True)):
        TextChunk.objects.create(
            page=page,
            position=position,
            text=text,
            embedding=embedding_service.vector_to_bytes(vector),
        )
    return page


@pytest.fixture
def ready_document(create_document):
    return create_document(["x"], name="tarix.pdf", status=Document.Status.READY)


class TestRankBySimilarity:
    def test_dot_product_of_unit_vectors_is_cosine_similarity(self):
        a = np.array([3.0, 4.0]) / 5.0
        b = np.array([4.0, 3.0]) / 5.0
        cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

        [(index, score)] = rank_by_similarity(np.array([a]), b, [1], limit=1)

        assert index == 0
        assert score == pytest.approx(cosine) == pytest.approx(0.96)

    def test_orders_by_descending_similarity(self):
        query = np.array([1.0, 0.0])
        matrix = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8], [-1.0, 0.0]])

        matches = rank_by_similarity(matrix, query, [1, 2, 3, 4], limit=10)

        assert [index for index, _ in matches] == [1, 2, 0, 3]
        assert [score for _, score in matches] == pytest.approx([1.0, 0.6, 0.0, -1.0])

    def test_respects_limit(self):
        matrix = np.eye(20)

        matches = rank_by_similarity(matrix, matrix[0], list(range(20)), limit=10)

        assert len(matches) == 10

    def test_keeps_only_best_row_per_group(self):
        query = np.array([1.0, 0.0])
        matrix = np.array([[0.9, 0.436], [1.0, 0.0], [0.6, 0.8]])

        matches = rank_by_similarity(matrix, query, [7, 7, 8], limit=10)

        assert [index for index, _ in matches] == [1, 2]


class TestCleanQuery:
    @pytest.mark.parametrize("query", ["", "   ", "\n\t", None])
    def test_empty_query_is_rejected(self, query):
        with pytest.raises(SearchError, match="kiriting"):
            search_service.clean_query(query)

    def test_too_short_query_is_rejected(self, settings):
        settings.SEARCH_MIN_QUERY_LENGTH = 3

        with pytest.raises(SearchError, match="juda qisqa"):
            search_service.clean_query(" ab ")

    def test_whitespace_is_normalized_and_letters_kept(self):
        assert search_service.clean_query("  Oʻzbekiston \n tarixi ") == "Oʻzbekiston tarixi"


@pytest.mark.django_db
class TestSearch:
    @pytest.fixture(autouse=True)
    def no_similarity_floor(self, settings):
        # The fake model's scores are lower than real E5 scores.
        settings.SEARCH_MIN_SIMILARITY = 0.0

    def test_no_documents_gives_clear_error(self, fake_model):
        with pytest.raises(SearchError, match="tayyor hujjat yoʻq"):
            search_service.search("Amir Temur")

    def test_documents_that_are_not_ready_are_ignored(self, fake_model, create_document):
        for index, status in enumerate(
            [Document.Status.PENDING, Document.Status.PROCESSING, Document.Status.FAILED]
        ):
            document = create_document(["x"], name=f"{status}{index}.pdf", status=status)
            add_page(document, 1, "Amir Temur davlati")

        with pytest.raises(SearchError, match="tayyor hujjat yoʻq"):
            search_service.search("Amir Temur")

    def test_returns_results_with_document_page_text_and_score(self, fake_model, ready_document):
        add_page(ready_document, 4, "Samarqand qadimiy shahar")
        add_page(ready_document, 9, "Amir Temur buyuk sarkarda edi")

        results = search_service.search("Amir Temur sarkarda")

        assert results[0] == SearchResult(
            document_name="tarix.pdf",
            document_id=ready_document.id,
            page_number=9,
            text="Amir Temur buyuk sarkarda edi",
            similarity=pytest.approx(results[0].similarity),
            snippet=Snippet(before="", match="Amir Temur buyuk sarkarda edi", after=""),
        )
        assert results[0].similarity > results[1].similarity
        assert 0 < results[0].similarity_percent <= 100

    def test_results_are_limited_to_ten(self, fake_model, ready_document, settings):
        settings.SEARCH_RESULT_LIMIT = 10
        words = ["daryo", "suv", "dengiz", "koʻl", "toʻlqin", "qirgʻoq"]
        for page_number in range(1, 16):
            add_page(ready_document, page_number, " ".join(words[: page_number % 6 + 1]))

        results = search_service.search("daryo suv dengiz")

        assert len(results) == 10
        assert len({result.page_number for result in results}) == 10
        # Pages containing all three query words come first.
        assert all("dengiz" in result.text for result in results[:3])

    def test_each_page_appears_once(self, fake_model, ready_document):
        add_page(ready_document, 1, "Navoiy gʻazallari", "Navoiy dostonlari", "Navoiy hayoti")
        add_page(ready_document, 2, "Navoiy va Husayn Boyqaro")

        results = search_service.search("Navoiy")

        assert sorted(result.page_number for result in results) == [1, 2]

    def test_passages_below_minimum_similarity_are_dropped(
        self, fake_model, ready_document, settings
    ):
        settings.SEARCH_MIN_SIMILARITY = 0.5
        add_page(ready_document, 1, "Orol dengizi qurimoqda")
        add_page(ready_document, 2, "Navoiy gʻazallari")

        assert [r.page_number for r in search_service.search("Orol dengizi qurimoqda")] == [1]
        assert search_service.search("futbol chempionati") == []

    def test_invalid_stored_embedding_is_skipped(self, fake_model, ready_document):
        page = add_page(ready_document, 1, "Orol dengizi")
        TextChunk.objects.create(page=page, position=1, text="buzilgan", embedding=b"\x00" * 10)

        results = search_service.search("Orol dengizi")

        assert [result.text for result in results] == ["Orol dengizi"]


def test_similarity_percent_formatting():
    snippet = Snippet("", "matn", "")
    result = SearchResult("a.pdf", 1, 1, "matn", similarity=0.87654, snippet=snippet)

    assert result.similarity_percent == 87.7
    negative = SearchResult("a.pdf", 1, 1, "matn", similarity=-0.2, snippet=snippet)
    assert negative.similarity_percent == 0.0


def chunk(text: str, store_sentence_vectors: bool = False) -> TextChunk:
    """An unsaved chunk, optionally with its sentence vectors already stored."""
    stored = b""
    if store_sentence_vectors:
        [matrix] = embedding_service.embed_sentences([text])
        stored = embedding_service.matrix_to_bytes(matrix)
    return TextChunk(text=text, sentence_embeddings=stored)


class TestPickSnippets:
    PASSAGE = (
        "Samarqand qadimiy shahar. "
        "Registon maydonida uchta madrasa joylashgan. "
        "Shahar aholisi bir million kishiga yaqin."
    )

    def test_picks_sentence_most_similar_to_query(self, fake_model):
        query_vector = embedding_service.embed_query("Registon maydonida madrasa")

        [snippet] = pick_snippets([chunk(self.PASSAGE)], query_vector)

        assert snippet.match == "Registon maydonida uchta madrasa joylashgan."
        assert snippet.before == "Samarqand qadimiy shahar."
        assert snippet.after == "Shahar aholisi bir million kishiga yaqin."

    def test_long_context_is_trimmed(self, fake_model):
        long_before = " ".join(f"oldingi{n}" for n in range(30)) + "."
        long_after = " ".join(f"keyingi{n}" for n in range(30)) + "."
        text = f"{long_before} Orol dengizi qurimoqda. {long_after}"

        [snippet] = pick_snippets([chunk(text)], embedding_service.embed_query("Orol dengizi"))

        assert snippet.match == "Orol dengizi qurimoqda."
        assert snippet.before.startswith("… ") and len(snippet.before.split()) == 13
        assert snippet.after.endswith(" …") and len(snippet.after.split()) == 13

    def test_stored_sentence_vectors_are_used_without_calling_the_model(self, fake_model):
        stored_chunk = chunk(self.PASSAGE, store_sentence_vectors=True)
        query_vector = embedding_service.embed_query("Registon madrasa")
        calls_before = len(fake_model.received_inputs)

        [snippet] = pick_snippets([stored_chunk], query_vector)

        assert snippet.match == "Registon maydonida uchta madrasa joylashgan."
        assert len(fake_model.received_inputs) == calls_before

    def test_missing_or_stale_vectors_are_computed_in_one_batch(self, fake_model, settings):
        stale = chunk("Navoiy shoir. Xamsa.")
        stale.sentence_embeddings = b"\x00" * settings.EMBEDDING_DIMENSION * 4  # 1 row, not 2
        stored = chunk("Temur. Navoiy davri.", store_sentence_vectors=True)
        query_vector = embedding_service.embed_query("Navoiy")
        calls_before = len(fake_model.received_inputs)

        snippets = pick_snippets([stale, stored, chunk("Bobur. Navoiy keldi.")], query_vector)

        assert [s.match for s in snippets] == ["Navoiy shoir.", "Navoiy davri.", "Navoiy keldi."]
        assert fake_model.received_inputs[calls_before:] == [
            "passage: Navoiy shoir.",
            "passage: Xamsa.",
            "passage: Bobur.",
            "passage: Navoiy keldi.",
        ]


class TestFuseRankings:
    def test_reciprocal_rank_values(self):
        dense = np.array([0.5, 0.9])
        lexical = np.array([4.0, 0.0])

        fused = fuse_rankings(dense, lexical, k=60)

        assert fused == pytest.approx([1 / 62 + 1 / 61, 1 / 61])

    def test_rows_ranked_well_by_both_lists_beat_a_single_first_place(self):
        dense = np.array([0.90, 0.85, 0.80])
        lexical = np.array([0.0, 3.0, 7.0])

        fused = fuse_rankings(dense, lexical, k=60)

        # Row 0 is 1st in dense only; rows 1 and 2 are also found by keywords.
        assert top_indices(fused, 3) == [2, 1, 0]

    def test_uses_ranks_not_raw_scores(self):
        dense = np.array([0.9, 0.1])
        lexical = np.array([2.0, 1.0])
        assert np.allclose(fuse_rankings(dense, lexical), fuse_rankings(dense * 1000, lexical / 7))

    def test_without_keyword_matches_dense_order_is_kept(self):
        dense = np.array([0.2, 0.9, 0.0])

        fused = fuse_rankings(dense, np.zeros(3))

        assert top_indices(fused, 3) == [1, 0, 2]


def test_best_per_group_keeps_first_entry_of_each_group():
    ranked = [(0, 5.0), (1, 4.0), (2, 3.0), (3, 2.0)]
    assert best_per_group(ranked, [10, 10, 11, 12], limit=2) == [(0, 5.0), (2, 3.0)]


@pytest.mark.django_db
class TestHybridSearch:
    """Search without a reranker: dense + BM25 fused with RRF."""

    @pytest.fixture(autouse=True)
    def no_similarity_floor(self, settings):
        settings.SEARCH_MIN_SIMILARITY = 0.0

    def test_exact_rare_name_is_found_by_keywords(self, fake_model, ready_document, monkeypatch):
        add_page(ready_document, 1, "Tarmoqlar tarixi haqida umumiy maʼlumot")
        add_page(ready_document, 2, "AQShda ARPANET tarmogʻi yaratildi")
        # Make the dense ranking prefer the wrong page: the query vector *is* page 1.
        wrong_page_vector = embedding_service.embed_passages(["Tarmoqlar tarixi haqida"])[0]
        monkeypatch.setattr(embedding_service, "embed_query", lambda query: wrong_page_vector)

        results = search_service.search("ARPANET")

        assert results[0].page_number == 2

    def test_inflected_query_matches_by_stem(self, fake_model, ready_document):
        add_page(ready_document, 1, "Samarqand qadimiy shahar")
        add_page(ready_document, 2, "Temurning yurishlari va saltanati")

        # The fake model sees "temur" and "temurning" as different words; BM25 stems match.
        results = search_service.search("Temur saltanat")

        assert results[0].page_number == 2


@pytest.mark.django_db
class TestRerankedSearch:
    def test_reranker_order_decides(self, fake_model, fake_reranker, ready_document):
        add_page(ready_document, 1, "Navoiy Temur davrida tugʻildi")
        add_page(ready_document, 2, "Temur shahar yaqinida tugʻildi")

        # Fake reranker: page 2 has all three query stems, page 1 two of them.
        results = search_service.search("Temur shahar tugʻildi")

        assert [result.page_number for result in results] == [2, 1]
        assert results[0].relevance == pytest.approx(5.0)

    def test_passages_below_threshold_are_hidden(self, fake_model, fake_reranker, ready_document):
        add_page(ready_document, 1, "Fotosintez yorugʻlik energiyasi bilan boradi")
        add_page(ready_document, 2, "Orol dengizi qurimoqda")

        results = search_service.search("Fotosintez yorugʻlik")

        assert [result.page_number for result in results] == [1]

    def test_query_without_answer_returns_no_results(
        self, fake_model, fake_reranker, ready_document
    ):
        add_page(ready_document, 1, "Navoiy Amir Temurning oʻgʻli davrida tugʻildi")
        add_page(ready_document, 2, "Orol dengizi qurimoqda")

        assert search_service.search("Futbol chempionati qayerda oʻtadi") == []

    def test_threshold_is_configurable(self, fake_model, fake_reranker, ready_document, settings):
        add_page(ready_document, 1, "Fotosintez yorugʻlik energiyasi bilan boradi")
        settings.SEARCH_MIN_RELEVANCE = 6.0

        assert search_service.search("Fotosintez yorugʻlik") == []

    def test_only_top_candidates_are_reranked(
        self, fake_model, fake_reranker, ready_document, settings
    ):
        settings.SEARCH_CANDIDATES = 3
        for page_number in range(1, 8):
            add_page(ready_document, page_number, f"Daryo suvi sahifa {page_number}")

        search_service.search("Daryo suvi")

        [(_, passages)] = fake_reranker.calls
        assert len(passages) == 3

    def test_results_are_limited(self, fake_model, fake_reranker, ready_document, settings):
        settings.SEARCH_CANDIDATES = 30
        for page_number in range(1, 16):
            add_page(ready_document, page_number, f"Daryo suvi oqadi {page_number}")

        results = search_service.search("Daryo suvi")

        assert len(results) == 10

    def test_multiple_documents_and_correct_pages(self, fake_model, fake_reranker, create_document):
        temur = create_document(["x"], name="temur.pdf", status=Document.Status.READY)
        navoiy = create_document(["y"], name="navoiy.pdf", status=Document.Status.READY)
        add_page(temur, 3, "Temur Kesh shahrida tugʻilgan")
        add_page(navoiy, 7, "Navoiy Hirot shahrida tugʻilgan")

        results = search_service.search("Navoiy tugʻilgan shahri")

        assert (results[0].document_name, results[0].page_number) == ("navoiy.pdf", 7)
        assert results[0].document_id == navoiy.id

    def test_relevance_level(self):
        def result(relevance):
            return SearchResult("a.pdf", 1, 1, "t", 0.9, Snippet("", "t", ""), relevance)

        assert result(5.0).relevance_level == "high"
        assert result(2.0).relevance_level == "medium"
        assert result(0.2).relevance_level == "low"
        assert result(None).relevance_level is None


@pytest.mark.django_db
def test_index_is_rebuilt_when_documents_change(fake_model, create_document):
    first = create_document(["x"], name="a.pdf", status=Document.Status.READY)
    add_page(first, 1, "Birinchi hujjat matni")
    assert len(search_service.get_index().chunk_ids) == 1

    second = create_document(["y"], name="b.pdf", status=Document.Status.READY)
    add_page(second, 1, "Ikkinchi hujjat matni")
    assert len(search_service.get_index().chunk_ids) == 2

    first.delete()
    assert len(search_service.get_index().chunk_ids) == 1
