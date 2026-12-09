from celery import shared_task

from documents.services import indexing_service


@shared_task
def index_document_task(document_id: int) -> None:
    """Celery entry point; all logic lives in indexing_service.index_document."""
    indexing_service.index_document(document_id)
