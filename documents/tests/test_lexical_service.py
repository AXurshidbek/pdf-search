import numpy as np

from documents.services.lexical_service import STEM_LENGTH, BM25Index, tokenize


class TestTokenize:
    def test_lowercases_and_drops_question_words(self):
        assert tokenize("Amir Temur qayerda tugʻilgan?") == ["amir", "temur", "tugil"]

    def test_apostrophe_variants_give_the_same_stem(self):
        assert tokenize("tugʻilgan") == tokenize("tug'ilgan") == tokenize("tug’ilgan")

    def test_suffixes_share_a_stem(self):
        assert tokenize("Samarqandning")[0] == tokenize("Samarqandda")[0] == "samar"

    def test_stems_are_at_most_stem_length(self):
        assert all(len(stem) <= STEM_LENGTH for stem in tokenize("rasadxonasini qurdirdi"))


class TestBM25Index:
    passages = [
        "Amir Temur 1336-yilda Kesh yaqinida tugʻilgan.",
        "Alisher Navoiy Hirotda tugʻilgan va gʻazallar yozgan.",
        "Fotosintez yorugʻlik energiyasi hisobiga boradi.",
    ]

    def test_exact_name_ranks_its_passage_first(self):
        scores = BM25Index(self.passages).scores("Temur")
        assert int(np.argmax(scores)) == 0
        assert scores[1] == scores[2] == 0

    def test_inflected_query_matches_stem(self):
        scores = BM25Index(self.passages).scores("Temurning tugʻilgan joyi")
        assert int(np.argmax(scores)) == 0

    def test_rare_words_weigh_more_than_common_ones(self):
        # "tugʻil…" is in two passages, "Kesh" only in one.
        index = BM25Index(self.passages)
        assert index.scores("Kesh")[0] > index.scores("tugʻilgan")[0]

    def test_unknown_words_score_zero(self):
        assert not BM25Index(self.passages).scores("futbol chempionati").any()

    def test_empty_index(self):
        assert BM25Index([]).scores("Temur").shape == (0,)
