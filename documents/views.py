"""HTTP layer. Views only parse input, call a service and render a template.

Endpoints other than ``index`` return HTML fragments for HTMX to swap into
the page.
"""

import logging

from django.http import FileResponse, HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET, require_POST

from documents.forms import DUPLICATE_MESSAGE, DocumentUploadForm
from documents.models import Document
from documents.services import indexing_service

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


def _document_list_context() -> dict:
    documents = list(Document.objects.all())
    return {
        "documents": documents,
        "has_documents_in_progress": any(document.is_in_progress for document in documents),
    }
