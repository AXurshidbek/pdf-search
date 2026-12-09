"""BM25 keyword ranking, used next to the dense (embedding) ranking.

Embeddings capture meaning but are weak at exact names, places, numbers and
rare terms: on the sample corpus the query "ARPANET" did not find the one
page that mentions it. BM25 scores a passage by how many query words it
contains, weighted by how rare each word is in the collection.

Uzbek is agglutinative: one stem takes many suffixes ("Temur", "Temurning",
"Temurga"). Instead of a full morphological analyser every word is cut to
its first ``STEM_LENGTH`` letters, a crude but effective stemmer that was
measured against whole words on the evaluation set (see README).
"""

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .chunking_service import unify_apostrophes

STEM_LENGTH = 5

# Question words and particles that appear in queries but say nothing about
# the topic ("qayerda", "qachon", "nima" …). Written with a plain apostrophe,
# because text is compared after unify_apostrophes.
STOPWORDS = frozenset(
    """
    va bilan uchun bu u ham deb da qaysi qanday qachon qayerda qayerga qancha
    nima nimaga kim necha nechta bo'lgan bo'ladi edi esa yoki lekin ammo bir
    shu o'z kabi haqida keyin
    """.split()
)

_WORD = re.compile(r"\w+(?:'\w+)*")

# Standard BM25 parameters: k1 limits how much repeating a word helps,
# b controls how strongly long passages are penalised.
K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercased word stems of ``text`` without stopwords."""
    stems = []
    for word in _WORD.findall(unify_apostrophes(text).lower()):
        if word in STOPWORDS:
            continue
        stems.append(word.replace("'", "")[:STEM_LENGTH])
    return stems


class BM25Index:
    """An in-memory BM25 index over a list of passages."""

    def __init__(self, passages: list[str]):
        self.size = len(passages)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        lengths = np.zeros(self.size, dtype=np.float32)

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, passage in enumerate(passages):
            stems = tokenize(passage)
            lengths[index] = len(stems)
            for stem, count in Counter(stems).items():
                postings[stem].append((index, count))

        average = float(lengths.mean()) if self.size and lengths.any() else 1.0
        self._length_norm = K1 * (1 - B + B * lengths / average)
        for stem, entries in postings.items():
            rows = np.array([row for row, _ in entries], dtype=np.int64)
            counts = np.array([count for _, count in entries], dtype=np.float32)
            self._postings[stem] = (rows, counts)
        self._idf = {
            stem: math.log(1 + (self.size - len(rows) + 0.5) / (len(rows) + 0.5))
            for stem, (rows, _) in self._postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage for ``query`` (0 where no word matches)."""
        scores = np.zeros(self.size, dtype=np.float32)
        for stem in set(tokenize(query)):
            if stem not in self._postings:
                continue
            rows, counts = self._postings[stem]
            scores[rows] += self._idf[stem] * counts * (K1 + 1) / (counts + self._length_norm[rows])
        return scores
