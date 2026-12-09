import pytest

from documents.services.chunking_service import (
    MIN_CHUNK_WORDS,
    chunk_pages,
    clean_page_text,
    find_repeated_lines,
    normalize_text,
    split_into_chunks,
    split_sentences,
    unify_apostrophes,
)
from documents.services.pdf_service import PageText

from .conftest import UZBEK_SAMPLE


def numbered_sentences(count: int, words_per_sentence: int = 10) -> str:
    """Sentences like 's0w0 s0w1 ... s0w9.' so every word is unique and traceable."""
    sentences = []
    for s in range(count):
        words = [f"s{s}w{w}" for w in range(words_per_sentence)]
        sentences.append(" ".join(words) + ".")
    return " ".join(sentences)


class TestNormalizeText:
    def test_preserves_uzbek_characters(self):
        assert normalize_text(UZBEK_SAMPLE) == UZBEK_SAMPLE

    def test_collapses_line_breaks_and_spaces(self):
        assert normalize_text("Toshkent\n  shahri\t\n\n poytaxt") == "Toshkent shahri poytaxt"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("bir-\nbiridan", "bir-biridan"),
            ("1960-\nyilga", "1960-yilga"),
            ("ijtimoiy-  \n  siyosiy", "ijtimoiy-siyosiy"),
        ],
    )
    def test_hyphenated_word_split_over_lines_keeps_its_hyphen(self, raw, expected):
        assert normalize_text(raw) == expected

    def test_removes_soft_hyphens(self):
        assert normalize_text("oʻqitu\u00advchilar") == "oʻqituvchilar"

    def test_hyphen_before_space_is_kept_as_dash(self):
        assert normalize_text("Toshkent -\n poytaxt") == "Toshkent - poytaxt"

    def test_keeps_real_hyphens(self):
        assert normalize_text("1-Hirot, ilmiy-tadqiqot") == "1-Hirot, ilmiy-tadqiqot"

    def test_applies_nfc(self):
        decomposed = "Ўзбек".replace("Ў", "Ў")
        assert normalize_text(decomposed) == "Ўзбек"


def test_unify_apostrophes():
    assert unify_apostrophes("oʻzbek o‘zbek o’zbek o`zbek maʼno") == (
        "o'zbek o'zbek o'zbek o'zbek ma'no"
    )


class TestSplitIntoChunks:
    def test_short_text_is_one_chunk(self):
        text = numbered_sentences(2)
        assert split_into_chunks(text, size=50, overlap=5) == [text]

    def test_chunks_respect_size_limit(self):
        chunks = split_into_chunks(numbered_sentences(30), size=45, overlap=8)

        assert len(chunks) > 1
        assert all(len(chunk.split()) <= 45 for chunk in chunks)

    def test_keeps_sentences_whole(self):
        chunks = split_into_chunks(numbered_sentences(30), size=45, overlap=0)

        for chunk in chunks:
            assert chunk.startswith("s") and chunk.split()[0].endswith("w0")
            assert chunk.endswith(".")

    def test_consecutive_chunks_overlap(self):
        chunks = split_into_chunks(numbered_sentences(30), size=45, overlap=8)

        for previous, current in zip(chunks, chunks[1:], strict=False):
            assert previous.split()[-1] in current.split()[:8]

    def test_all_words_are_covered(self):
        text = numbered_sentences(30)
        chunks = split_into_chunks(text, size=45, overlap=8)

        covered = {word for chunk in chunks for word in chunk.split()}
        assert covered == set(text.split())

    def test_sentence_longer_than_chunk_is_split(self):
        chunks = split_into_chunks(numbered_sentences(1, words_per_sentence=120), 50, 10)

        assert all(len(chunk.split()) <= 50 for chunk in chunks)
        assert len(chunks) == 3

    def test_too_short_text_is_skipped(self):
        assert split_into_chunks("12", size=50, overlap=5) == []
        assert split_into_chunks("", size=50, overlap=5) == []
        assert len("bir ikki uch tort".split()) < MIN_CHUNK_WORDS

    @pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
    def test_rejects_invalid_parameters(self, size, overlap):
        with pytest.raises(ValueError):
            split_into_chunks(numbered_sentences(3), size=size, overlap=overlap)


def test_chunk_pages_keeps_page_numbers_and_never_mixes_pages():
    pages = [
        PageText(page_number=1, text=numbered_sentences(8)),
        PageText(page_number=2, text=""),
        PageText(page_number=3, text="Oʻzbekiston Respublikasi poytaxti Toshkent shahri."),
    ]

    chunks = chunk_pages(pages, size=40, overlap=5)

    assert {chunk.page_number for chunk in chunks} == {1, 3}
    page_one = [chunk for chunk in chunks if chunk.page_number == 1]
    assert [chunk.position for chunk in page_one] == list(range(len(page_one)))
    assert all("Toshkent" not in chunk.text for chunk in page_one)
    assert chunks[-1].text == "Oʻzbekiston Respublikasi poytaxti Toshkent shahri."
    assert chunks[-1].position == 0


def test_split_sentences_cuts_long_sentences():
    text = "Birinchi gap. " + " ".join(f"soz{n}" for n in range(50)) + ". Oxirgi gap!"

    sentences = split_sentences(text, max_words=20)

    assert sentences[0] == "Birinchi gap."
    assert sentences[-1] == "Oxirgi gap!"
    assert [len(sentence.split()) for sentence in sentences[1:-1]] == [20, 20, 10]


class TestNoiseRemoval:
    def test_removes_urls_and_citation_markers(self):
        text = (
            "Orol dengizi quriy boshladi[4][12]. Manba (https://kun.uz/uz/\n15165753) "
            "va www.example.uz sahifasi."
        )
        assert clean_page_text(text, set()) == "Orol dengizi quriy boshladi. Manba va sahifasi."

    def test_keeps_bracketed_words(self):
        assert clean_page_text("Navoiy [shoir] edi.", set()) == "Navoiy [shoir] edi."

    def test_repeated_header_and_footer_are_removed(self):
        bodies = ["Dengiz sathi pasaydi.", "Suv shoʻrlandi.", "Baliqchilik toʻxtadi.", "Qumlar."]
        pages = [
            PageText(n, f"Orol dengizi — Vikipediya\n{body}\n{n} / 4")
            for n, body in enumerate(bodies, start=1)
        ]
        repeated = find_repeated_lines(pages)

        assert [clean_page_text(page.text, repeated) for page in pages] == bodies

    def test_short_documents_keep_all_lines(self):
        pages = [PageText(n, "Sarlavha\nMatn.") for n in (1, 2)]
        assert find_repeated_lines(pages) == set()
