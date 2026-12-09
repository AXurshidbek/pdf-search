from django.urls import path

from documents import views

app_name = "documents"

urlpatterns = [
    path("", views.index, name="index"),
    path("search/", views.search, name="search"),
    path("documents/", views.document_list, name="document_list"),
    path("documents/upload/", views.upload_documents, name="upload"),
    path("documents/<int:pk>/delete/", views.delete_document, name="delete"),
    path("documents/<int:pk>/retry/", views.retry_document, name="retry"),
    path("documents/<int:pk>/file/", views.document_file, name="file"),
]
