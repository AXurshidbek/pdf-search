"""Text normalization and page-aware chunking.

Chunks are built per page and never cross a page boundary, so every chunk
can be attributed to exactly one PDF page.

Chunk size is measured in words. For Uzbek text the E5 tokenizer produces
about 2.5 tokens per word (measured on the sample corpus), so the default of
150 words is roughly 375 tokens: inside the model's 512-token limit, with
room for the "passage: " prefix.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from .pdf_service import PageText

# Sentences longer than this are cut when sentences are embedded for result
# snippets (see embedding_service.embed_sentences).
SENTENCE_MAX_WORDS = 35

# Pages with fewer words than this (page numbers, running headers, a lone
# title) carry no searchable meaning and would only produce noisy matches.
MIN_CHUNK_WORDS = 5

# Uzbek Latin writes oʻ, gʻ and the tutuq belgisi (ʼ) with many look-alike
# characters. They tokenize differently, so we map all of them to a plain
# apostrophe before embedding. This is applied only to model input; the text
# shown to users keeps the original characters.
_APOSTROPHE_VARIANTS = str.maketrans(dict.fromkeys("ʻʼ‘’`´ʹ′", "'"))

_SOFT_HYPHEN = "­"
# A hyphen at the end of a line followed by a word ("bir-\nbiridan",
# "1960-\nyilga"). In Uzbek these are almost always real hyphens, so only the
# line break is removed. (Typesetting hyphenation uses the soft hyphen.)
_LINE_END_HYPHEN = re.compile(r"(?<=\w)-\s*\n\s*(?=\w)")
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")

# Text that carries no searchable meaning but matches many queries weakly:
# web addresses (often split over lines inside parentheses) and numeric
# citation markers such as "[12]" or "[3, 4]".
_URL_IN_PARENTHESES = re.compile(r"\(\s*(?:https?://|www\.)[^)]*\)")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_CITATION_MARKER = re.compile(r"\[\d+(?:\s*[,–-]\s*\d+)*\]")

# A short line that appears on at least this share of a document's pages is
# a running header or footer (title, date, site name, page URL).
REPEATED_LINE_MIN_SHARE = 0.6
REPEATED_LINE_MIN_PAGES = 3
REPEATED_LINE_MAX_WORDS = 12


@dataclass(frozen=True)
class Chunk:
    page_number: int
    position: int
    text: str


def normalize_text(text: str) -> str:
    """Clean text extracted from a PDF without changing its letters.

    - Unicode NFC, so composed and decomposed letters compare equal.
    - Soft hyphens (invisible typesetting hyphenation marks) are removed.
    - A hyphenated word broken over two lines ("bir-\\nbiridan") is rejoined
      with its hyphen, since Uzbek uses real hyphens in dates and paired words.
    - PDF line breaks are layout, not meaning: all whitespace becomes a space.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace(_SOFT_HYPHEN, "")
    text = _LINE_END_HYPHEN.sub("-", text)
    text = _CONTROL_CHARACTERS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def unify_apostrophes(text: str) -> str:
    """Replace every apostrophe variant with "'" (for embedding input only)."""
    return text.translate(_APOSTROPHE_VARIANTS)


def remove_noise(text: str) -> str:
    """Drop URLs and citation markers from normalized text."""
    text = _URL_IN_PARENTHESES.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _CITATION_MARKER.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def find_repeated_lines(pages: list[PageText]) -> set[str]:
    """Short lines repeated on most pages of a document (headers, footers)."""
    if len(pages) < REPEATED_LINE_MIN_PAGES:
        return set()
    counts: dict[str, int] = {}
    for page in pages:
        for line in {_line_key(line) for line in page.text.splitlines()}:
            if line and len(line.split()) <= REPEATED_LINE_MAX_WORDS:
                counts[line] = counts.get(line, 0) + 1
    needed = REPEATED_LINE_MIN_SHARE * len(pages)
    return {line for line, count in counts.items() if count >= needed}


def _line_key(line: str) -> str:
    # Page numbers inside a footer ("3 / 12") change from page to page.
    return re.sub(r"\d+", "#", normalize_text(line))


def clean_page_text(text: str, repeated_lines: set[str]) -> str:
    """Page text ready for chunking: headers/footers removed, normalized, de-noised."""
    if repeated_lines:
        text = "\n".join(
            line for line in text.splitlines() if _line_key(line) not in repeated_lines
        )
    return remove_noise(normalize_text(text))


def chunk_pages(pages: Iterable[PageText], size: int, overlap: int) -> list[Chunk]:
    """Clean every page and split it into chunks of at most ``size`` words."""
    pages = list(pages)
    repeated_lines = find_repeated_lines(pages)
    chunks: list[Chunk] = []
    for page in pages:
        page_text = clean_page_text(page.text, repeated_lines)
        for position, text in enumerate(split_into_chunks(page_text, size, overlap)):
            chunks.append(Chunk(page_number=page.page_number, position=position, text=text))
    return chunks


def split_into_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most ``size`` words.

    Sentences are kept whole where possible. Each new chunk starts with up to
    ``overlap`` words from the end of the previous one, so a passage that
    falls on a chunk boundary is still found.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")
    if len(text.split()) < MIN_CHUNK_WORDS:
        return []

    chunks: list[list[str]] = []
    current: list[str] = []
    for sentence in _sentence_pieces(text, size):
        if current and len(current) + len(sentence) > size:
            chunks.append(current)
            keep = min(overlap, size - len(sentence))
            current = current[len(current) - keep :]
        current = current + sentence
    if current:
        chunks.append(current)

    return [" ".join(words) for words in chunks]


def split_sentences(text: str, max_words: int) -> list[str]:
    """Split text into sentences, cutting any sentence longer than ``max_words``."""
    return [" ".join(words) for words in _sentence_pieces(text, max_words) if words]


def _sentence_pieces(text: str, size: int) -> list[list[str]]:
    """Split text into sentences (as word lists); longer-than-chunk sentences are cut."""
    pieces = []
    for sentence in _SENTENCE_END.split(text):
        words = sentence.split()
        for start in range(0, len(words), size):
            pieces.append(words[start : start + size])
    return pieces
