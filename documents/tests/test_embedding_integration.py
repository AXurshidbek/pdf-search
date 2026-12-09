"""Checks with the real multilingual-e5-small model.

Skipped automatically when the model is not in the local Hugging Face cache,
so the unit test suite never needs network access.
"""

import numpy as np
import pytest
from django.conf import settings
from sentence_transformers import SentenceTransformer

from documents.services import embedding_service

pytestmark = pytest.mark.integration

PASSAGES = [
    "Orol dengizi soʻnggi oltmish yilda keskin qisqardi, suv sathi pasayib, "
    "dengiz tubidan tuzli changlar koʻtarilmoqda.",
    "Alisher Navoiy “Xamsa” asarini yaratgan buyuk shoir va mutafakkir boʻlib, "
    "turkiy adabiyot rivojiga ulkan hissa qoʻshgan.",
    "Fotosintez jarayonida yashil oʻsimliklar quyosh nuri yordamida karbonat "
    "angidrid va suvdan organik moddalar hosil qiladi.",
]


@pytest.fixture(scope="module")
def real_model():
    try:
        model = SentenceTransformer(
            settings.EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True
        )
    except OSError:
        pytest.skip("Embedding model is not downloaded.")
    return model


@pytest.fixture
def use_real_model(monkeypatch, real_model):
    monkeypatch.setattr(embedding_service, "get_model", lambda: real_model)


@pytest.mark.parametrize(
    ("query", "expected_index"),
    [
        ("dengiz suvining kamayishi", 0),
        ("mashhur oʻzbek shoiri va uning sheʼrlari", 1),
        ("oʻsimliklar yorugʻlikdan qanday oziqlanadi", 2),
    ],
)
def test_real_model_finds_passage_with_different_wording(use_real_model, query, expected_index):
    passages = embedding_service.embed_passages(PASSAGES)
    query_vector = embedding_service.embed_query(query)

    scores = passages @ query_vector

    assert int(np.argmax(scores)) == expected_index


def test_real_model_dimension_matches_settings(use_real_model):
    vectors = embedding_service.embed_passages(PASSAGES)

    assert vectors.shape == (len(PASSAGES), settings.EMBEDDING_DIMENSION)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
