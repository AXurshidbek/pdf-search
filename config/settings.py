"""Django settings for the Uzbek semantic search project.

All deployment-specific values come from environment variables so that the
same code runs locally, in tests and inside Docker without modification.
"""

import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured

BASE_DIR = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from a local .env file into os.environ.

    Variables that are already set (for example by Docker Compose) win, so
    the file only fills gaps when running `manage.py` directly.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env_file(BASE_DIR / ".env")


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


DEBUG = env_bool("DJANGO_DEBUG", False)

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "")
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured("DJANGO_SECRET_KEY must be set when DEBUG is off.")
    SECRET_KEY = "insecure-local-development-key"

ALLOWED_HOSTS = env_list("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1")
CSRF_TRUSTED_ORIGINS = env_list("DJANGO_CSRF_TRUSTED_ORIGINS", "")

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "documents",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
            ],
        },
    },
]

# Runtime data (database + uploaded files) lives in one directory so Docker
# can persist it with a single volume.
DATA_DIR = Path(os.environ.get("APP_DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": DATA_DIR / "db.sqlite3",
        "OPTIONS": {
            # The web server and the Celery worker write to the same file.
            # WAL lets readers proceed during a write; IMMEDIATE transactions
            # and a busy timeout make concurrent writers wait instead of
            # failing with "database is locked".
            "init_command": "PRAGMA journal_mode=WAL;",
            "transaction_mode": "IMMEDIATE",
            "timeout": 20,
        },
    }
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LANGUAGE_CODE = "uz"
TIME_ZONE = os.environ.get("TIME_ZONE", "Asia/Tashkent")
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]
# WhiteNoise serves static files in every mode. With USE_FINDERS it also
# finds files in the source directories, so the app works (including htmx,
# which the upload form needs) even when `collectstatic` has not been run,
# e.g. `manage.py runserver` with DEBUG off. In Docker the files collected at
# build time are used.
WHITENOISE_USE_FINDERS = True
WHITENOISE_AUTOREFRESH = DEBUG

MEDIA_ROOT = DATA_DIR / "media"
MEDIA_URL = "media/"

# Uploads
MAX_UPLOAD_SIZE_MB = env_int("MAX_UPLOAD_SIZE_MB", 30)
DATA_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024

# Celery
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_TASK_IGNORE_RESULT = True
# Local development without Redis: run tasks inside the request instead of
# queueing them. Uploads then wait for indexing, so keep this off in Docker.
CELERY_TASK_ALWAYS_EAGER = env_bool("CELERY_TASK_ALWAYS_EAGER", False)
CELERY_WORKER_PREFETCH_MULTIPLIER = 1

# A document still pending/processing after this long is shown as stalled
# (its worker was probably killed) and can be queued again from the UI.
INDEXING_TIMEOUT_MINUTES = env_int("INDEXING_TIMEOUT_MINUTES", 30)

# Embedding model (see documents/services/embedding_service.py)
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small")
EMBEDDING_DIMENSION = env_int("EMBEDDING_DIMENSION", 384)
EMBEDDING_BATCH_SIZE = env_int("EMBEDDING_BATCH_SIZE", 16)
EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE", "cpu")

# Chunking (see documents/services/chunking_service.py)
CHUNK_SIZE_WORDS = env_int("CHUNK_SIZE_WORDS", 150)
CHUNK_OVERLAP_WORDS = env_int("CHUNK_OVERLAP_WORDS", 30)

# Search (see documents/services/search_service.py)
SEARCH_RESULT_LIMIT = env_int("SEARCH_RESULT_LIMIT", 10)
SEARCH_MIN_QUERY_LENGTH = env_int("SEARCH_MIN_QUERY_LENGTH", 3)
# Only used when no reranker is configured: passages below this cosine
# similarity are hidden. It cannot tell relevant from unrelated passages.
SEARCH_MIN_SIMILARITY = float(os.environ.get("SEARCH_MIN_SIMILARITY", "0.80"))
# Combine the dense ranking with BM25 keyword ranking (see lexical_service).
SEARCH_USE_BM25 = env_bool("SEARCH_USE_BM25", True)
# This many hybrid (dense + BM25) candidates are re-scored by the reranker.
SEARCH_CANDIDATES = env_int("SEARCH_CANDIDATES", 12)
# Passages with a lower reranker score are not shown. Calibrated on the
# evaluation set (evaluation/README section in README.md).
SEARCH_MIN_RELEVANCE = float(os.environ.get("SEARCH_MIN_RELEVANCE", "0.0"))

# Cross-encoder reranker (see documents/services/reranking_service.py).
# Set RERANKER_MODEL_NAME to an empty string to disable reranking.
RERANKER_MODEL_NAME = os.environ.get(
    "RERANKER_MODEL_NAME", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
RERANKER_MAX_LENGTH = env_int("RERANKER_MAX_LENGTH", 512)

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"simple": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "simple"}},
    "root": {"handlers": ["console"], "level": os.environ.get("LOG_LEVEL", "INFO")},
}
