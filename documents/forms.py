from django import forms
from django.conf import settings

from documents.models import Document
from documents.services import pdf_service
from documents.services.indexing_service import content_hash

DUPLICATE_MESSAGE = "Bu fayl allaqachon yuklangan."


class DocumentUploadForm(forms.Form):
    """Validates an uploaded PDF: extension, size, real PDF content and duplicates.

    After ``is_valid()`` the file bytes and page count are available as
    ``pdf_bytes`` and ``page_count`` so the file is not parsed twice.
    """

    file = forms.FileField(
        label="PDF fayl",
        widget=forms.ClearableFileInput(attrs={"accept": ".pdf,application/pdf"}),
        error_messages={
            "required": "Yuklash uchun PDF faylni tanlang.",
            "empty": "Tanlangan fayl boʻsh.",
        },
    )

    @property
    def max_size_mb(self) -> int:
        return settings.MAX_UPLOAD_SIZE_MB

    def clean_file(self):
        uploaded = self.cleaned_data["file"]

        if not uploaded.name.lower().endswith(".pdf"):
            raise forms.ValidationError("Faqat .pdf kengaytmali fayllarni yuklash mumkin.")

        if uploaded.size > self.max_size_mb * 1024 * 1024:
            raise forms.ValidationError(f"Fayl hajmi {self.max_size_mb} MB dan oshmasligi kerak.")

        data = uploaded.read()
        uploaded.seek(0)
        if not pdf_service.has_pdf_signature(data):
            raise forms.ValidationError("Fayl PDF formatida emas (kengaytmasi .pdf boʻlsa ham).")
        try:
            self.page_count = pdf_service.count_pages(data)
        except pdf_service.PdfError as exc:
            raise forms.ValidationError(str(exc)) from exc

        if Document.objects.filter(content_hash=content_hash(data)).exists():
            raise forms.ValidationError(DUPLICATE_MESSAGE)

        self.pdf_bytes = data
        return uploaded
