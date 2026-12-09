"""HTTP layer. Views only parse input, call a service and render a template.

The upload, list and delete endpoints return HTML fragments that HTMX swaps
into the page; search returns a fragment for HTMX and a full page otherwise.
"""

import logging

from django.http import FileResponse, HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET, require_POST

from documents.forms import DUPLICATE_MESSAGE, DocumentUploadForm
from documents.models import Document
from documents.services import indexing_service, search_service
from documents.services.embedding_service import EmbeddingError

logger = logging.getLogger(__name__)


@require_GET
def index(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "documents/index.html",
        {"upload_form": DocumentUploadForm(), **_document_list_context()},
    )


@require_GET
def document_list(request: HttpRequest) -> HttpResponse:
    return render(request, "documents/partials/document_list.html", _document_list_context())


@require_POST
def upload_document(request: HttpRequest) -> HttpResponse:
    form = DocumentUploadForm(request.POST, request.FILES)
    uploaded_name = None
    if form.is_valid():
        try:
            document = indexing_service.create_document(
                form.cleaned_data["file"], form.pdf_bytes, form.page_count
            )
        except indexing_service.DuplicateDocumentError:
            form.add_error("file", DUPLICATE_MESSAGE)
        else:
            uploaded_name = document.original_name
            form = DocumentUploadForm()

    return render(
        request,
        "documents/partials/upload_response.html",
        {"upload_form": form, "uploaded_name": uploaded_name, **_document_list_context()},
    )


@require_POST
def delete_document(request: HttpRequest, pk: int) -> HttpResponse:
    document = get_object_or_404(Document, pk=pk)
    logger.info("Deleting document %s (%s)", document.pk, document.original_name)
    document.delete()
    return render(request, "documents/partials/document_list.html", _document_list_context())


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
    except EmbeddingError:
        logger.exception("Search failed because the embedding model is unavailable")
        context["error"] = "Qidiruv modeli ishlamayapti. Birozdan soʻng qayta urinib koʻring."

    if request.headers.get("HX-Request"):
        return render(request, "documents/partials/search_results.html", context)
    context.update(upload_form=DocumentUploadForm(), **_document_list_context())
    return render(request, "documents/index.html", context)


def _document_list_context() -> dict:
    documents = list(Document.objects.all())
    return {
        "documents": documents,
        "has_documents_in_progress": any(document.is_in_progress for document in documents),
    }
