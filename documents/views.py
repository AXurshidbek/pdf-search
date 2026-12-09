"""HTTP layer. Views only parse input, call a service and render a template.

The upload, list and delete endpoints return HTML fragments that HTMX swaps
into the page; search returns a fragment for HTMX and a full page otherwise.
"""

import logging

from django.conf import settings
from django.http import FileResponse, HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from documents.forms import DUPLICATE_MESSAGE, DocumentUploadForm
from documents.models import Document
from documents.services import indexing_service, search_service
from documents.services.embedding_service import EmbeddingError
from documents.services.reranking_service import RerankingError

logger = logging.getLogger(__name__)


@require_GET
def index(request: HttpRequest) -> HttpResponse:
    return render(request, "documents/index.html", _page_context())


@require_GET
def document_list(request: HttpRequest) -> HttpResponse:
    return render(request, "documents/partials/document_list.html", _document_list_context())


@require_POST
def upload_documents(request: HttpRequest) -> HttpResponse:
    """Validate and save every selected PDF; each file succeeds or fails on its own."""
    files = request.FILES.getlist("file")
    uploaded: list[str] = []
    errors: list[tuple[str, str]] = []
    if not files:
        errors.append(("", "Yuklash uchun kamida bitta PDF faylni tanlang."))

    for uploaded_file in files:
        form = DocumentUploadForm(files={"file": uploaded_file})
        if not form.is_valid():
            errors.append((uploaded_file.name, form.errors["file"][0]))
            continue
        try:
            document = indexing_service.create_document(
                uploaded_file, form.pdf_bytes, form.page_count
            )
        except indexing_service.DuplicateDocumentError:
            errors.append((uploaded_file.name, DUPLICATE_MESSAGE))
            continue
        uploaded.append(document.original_name)

    context = _page_context(uploaded_names=uploaded, upload_errors=errors)
    if request.headers.get("HX-Request"):
        return render(request, "documents/partials/upload_response.html", context)
    return render(request, "documents/index.html", context)


@require_POST
def delete_document(request: HttpRequest, pk: int) -> HttpResponse:
    document = get_object_or_404(Document, pk=pk)
    logger.info("Deleting document %s (%s)", document.pk, document.original_name)
    document.delete()
    if request.headers.get("HX-Request"):
        return render(request, "documents/partials/document_list.html", _document_list_context())
    return redirect("documents:index")


@require_POST
def retry_document(request: HttpRequest, pk: int) -> HttpResponse:
    document = get_object_or_404(Document, pk=pk)
    if not indexing_service.retry_indexing(document.pk):
        logger.info("Document %s is not failed or stalled; retry ignored", document.pk)
    if request.headers.get("HX-Request"):
        return render(request, "documents/partials/document_list.html", _document_list_context())
    return redirect("documents:index")


@require_GET
def document_file(request: HttpRequest, pk: int) -> FileResponse:
    """Serve the original PDF inline so links like ``.../file/#page=5`` open that page."""
    document = get_object_or_404(Document, pk=pk)
    return FileResponse(
        document.file.open("rb"),
        content_type="application/pdf",
        filename=document.original_name,
    )


@require_GET
def search(request: HttpRequest) -> HttpResponse:
    """Return the results fragment for HTMX, or the full page for a normal visit.

    The full-page variant lets the search URL be reloaded, bookmarked or opened
    without JavaScript.
    """
    query = request.GET.get("q", "")
    context: dict = {"query": query, "searched": True}
    try:
        context["results"] = search_service.search(query)
    except search_service.SearchError as exc:
        context["error"] = str(exc)
    except (EmbeddingError, RerankingError):
        logger.exception("Search failed because a search model is unavailable")
        context["error"] = "Qidiruv modeli ishlamayapti. Birozdan soʻng qayta urinib koʻring."

    if request.headers.get("HX-Request"):
        return render(request, "documents/partials/search_results.html", context)
    return render(request, "documents/index.html", _page_context(**context))


def _page_context(**extra) -> dict:
    """Everything the full page needs: upload settings and the document list."""
    return {
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        **_document_list_context(),
        **extra,
    }


def _document_list_context() -> dict:
    documents = list(Document.objects.all())
    return {
        "documents": documents,
        "ready_count": sum(document.status == Document.Status.READY for document in documents),
        "has_documents_in_progress": any(document.is_in_progress for document in documents),
    }
