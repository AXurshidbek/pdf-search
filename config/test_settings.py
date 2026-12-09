"""Settings used by pytest: the real settings with a throwaway secret key.

Values the tests depend on are pinned here so a developer's local .env
cannot change test behaviour.
"""

import os

os.environ.setdefault("DJANGO_SECRET_KEY", "test-only-secret-key")

from .settings import *  # noqa: E402, F403

DEBUG = False
CELERY_TASK_ALWAYS_EAGER = False
MAX_UPLOAD_SIZE_MB = 30
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSION = 384
CHUNK_SIZE_WORDS = 150
CHUNK_OVERLAP_WORDS = 30
SEARCH_RESULT_LIMIT = 10
SEARCH_MIN_QUERY_LENGTH = 3
SEARCH_MIN_SIMILARITY = 0.80
SEARCH_USE_BM25 = True
SEARCH_CANDIDATES = 12
SEARCH_MIN_RELEVANCE = 0.2
# Unit tests never load the real reranker; tests that need one enable a fake.
RERANKER_MODEL_NAME = ""
RERANKER_MAX_LENGTH = 512
INDEXING_TIMEOUT_MINUTES = 30
