"""End-to-end search with the real embedding model and the real reranker.

The page texts are short excerpts of the uz.wikipedia.org articles used in
the evaluation set (evaluation/queries.json). Skipped automatically when a
model is not in the local Hugging Face cache, so the unit test suite never
needs network access.
"""

import pytest
from django.conf import settings
from sentence_transformers import CrossEncoder, SentenceTransformer

from documents.models import Document
from documents.services import (
    embedding_service,
    indexing_service,
    reranking_service,
    search_service,
)

pytestmark = [pytest.mark.integration, pytest.mark.django_db]

RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

TEMUR_PAGES = [
    "Amir Temur (toʻliq ismi: Amir Temur ibn Amir Taragʻoy ibn Amir Barqul) (1336-yil "
    "9-aprel, Kesh – 1405-yil 18-fevral, Oʻtror) – oʻrta asrlarning davlat arbobi, buyuk "
    "sarkarda, qoʻmondon, markazlashgan davlat asoschisi.",
    "Temurning yoshligi Keshda kechadi. Otasi Taragʻaybek oʻz chogʻining odatlariga koʻra "
    "Temurbekka ot minish, ov qilish, yoydan oʻq otishni oʻrgatuvchilarni tayin qiladi.",
]
# A page-length excerpt (about 150 words, one chunk), as the app indexes it.
# Context matters to the reranker: the second sentence alone ("…Amir
# Temurning oʻgli … davrida Hirotda tugʻildi") scores above the threshold for
# "Amir Temur qayerda tug'ilgan?", the whole passage clearly below it.
NAVOIY_PAGES = [
    "Husayn Boyqaro Alisher Navoiyga „muqarrabi hazrati sultoniy“ („sulton hazratlarining "
    "eng yaqin kishisi“) degan unvonni beradi. Unga koʻra Navoiy davlatning barcha ishlariga "
    "aralasha olardi. Alisher Navoiy tarjimai holi oʻz davrida Xondamir, Vosifiy, Husayn "
    "Boyqaro, Bobur kabi tarixchi va davlat arboblarining asarlarida aks etgan. Alisher "
    "Navoiy 1441-yil 9-fevralda Amir Temurning oʻgli Shohruh Mirzo shohligi davrida Hirotda "
    "tugʻildi. Zamondoshlari uning haqida koʻpincha „Nizomiddin Mir Alisher“ deb yozadilar. "
    "Nizomiddin — din-diyonat nizomi degani boʻlib, donishmand mansab egalariga beriladigan "
    "sifat, „mir“ amir demakdir. Uning otasi Gʻiyosiddin Muhammad (uni Gʻiyosiddin Kichkina "
    "ham der edilar) temuriylar saroyining amaldorlaridan, xonadonning ishonchli "
    "kishilaridan edi. Onasi amirzoda Shayh Abusaid Changning qizi boʻlgan, ismi maʼlum "
    "emas. Alisherning bobosi Temurning oʻgʻli Umarshayx bilan emikdosh (koʻkaldosh) "
    "boʻlgan. Buyuk shoir oʻz asarlarida bu qutlugʻ dargohga yaqinligidan iftixor etishini "
    "bayon qiladi.",
    "Navoiy besh dostonni ikki yilda tamomlaydi. 1483-yilda oʻz „Xamsa“sini yoza boshlab, "
    "1485-yilning boshida tugatadi.",
]
FOTOSINTEZ_PAGES = [
    "Fotosintez — yuksak oʻsimliklar, suvoʻtlar va ayrim fotosintezlovchi bakteriyalarda "
    "xlorofill va boshqa fotosintetik pigmentlar oʻzlashtiradigan yorugʻlik energiyasi "
    "hisobiga oddiy birikmalardan murakkab moddalar hosil boʻlishi. Fotosintezda barcha "
    "tirik organizmlarning nafas olishi uchun zarur boʻlgan kislorod atmosferaga ajralib "
    "chiqadi.",
]


@pytest.fixture(scope="module")
def real_models():
    try:
        embedder = SentenceTransformer(
            settings.EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True
        )
        reranker = CrossEncoder(RERANKER, device="cpu", max_length=512, local_files_only=True)
    except OSError:
        pytest.skip("Embedding or reranker model is not downloaded.")
    return embedder, reranker


@pytest.fixture
def use_real_models(monkeypatch, settings, real_models):
    embedder, reranker = real_models
    settings.RERANKER_MODEL_NAME = RERANKER
    monkeypatch.setattr(embedding_service, "get_model", lambda: embedder)
    monkeypatch.setattr(reranking_service, "get_model", lambda: reranker)


@pytest.fixture
def index(create_document, use_real_models):
    def factory(pages, name):
        document = create_document(pages, name=name)
        indexing_service.index_document(document.pk)
        document.refresh_from_db()
        assert document.status == Document.Status.READY
        return document

    return factory


def test_amir_temur_birthplace_ranks_the_temur_page_first(index):
    index(NAVOIY_PAGES, "Alisher_Navoiy.pdf")
    index(TEMUR_PAGES, "Amir_Temur.pdf")

    results = search_service.search("Amir Temur qayerda tug'ilgan?")

    assert (results[0].document_name, results[0].page_number) == ("Amir_Temur.pdf", 1)
    assert "Kesh" in results[0].snippet.match


def test_amir_temur_question_without_a_temur_document_returns_nothing(index):
    # The Navoiy page mentions Amir Temur and a birth ("tugʻildi"), which is
    # exactly what made the old dense-only search return it with ~85%.
    index(NAVOIY_PAGES, "Alisher_Navoiy.pdf")
    index(FOTOSINTEZ_PAGES, "Fotosintez.pdf")

    assert search_service.search("Amir Temur qayerda tug'ilgan?") == []


def test_paraphrased_question_finds_the_answer(index):
    index(NAVOIY_PAGES, "Alisher_Navoiy.pdf")
    index(FOTOSINTEZ_PAGES, "Fotosintez.pdf")

    results = search_service.search(
        "Oʻsimliklar yorugʻlik yordamida havoga kislorod chiqaradigan jarayon"
    )

    assert results[0].document_name == "Fotosintez.pdf"


def test_unrelated_question_returns_nothing(index):
    index(NAVOIY_PAGES, "Alisher_Navoiy.pdf")
    index(TEMUR_PAGES, "Amir_Temur.pdf")
    index(FOTOSINTEZ_PAGES, "Fotosintez.pdf")

    assert search_service.search("Bitkoin narxi qancha?") == []
