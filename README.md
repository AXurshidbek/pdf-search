# Uzbek Semantic PDF Search

A Django web application for searching Uzbek-language PDF documents by meaning,
not only by exact words. Upload PDFs, wait for them to be indexed, then ask a
question in Uzbek; the app returns the pages that answer it, highlights the
best-matching sentence and says plainly when the documents contain no answer.

The user interface is entirely in Uzbek. Everything runs locally on CPU with
open-source models; no paid API is used.

## Contents

1. [Project overview](#1-project-overview)
2. [Features](#2-features)
3. [Technology stack](#3-technology-stack)
4. [Architecture](#4-architecture)
5. [Project structure](#5-project-structure)
6. [PDF processing pipeline](#6-pdf-processing-pipeline)
7. [Chunking approach](#7-chunking-approach)
8. [Embedding model and why it was selected](#8-embedding-model-and-why-it-was-selected)
9. [E5 query and passage prefixes](#9-e5-query-and-passage-prefixes)
10. [Search algorithm: hybrid retrieval and reranking](#10-search-algorithm-hybrid-retrieval-and-reranking)
11. [Cosine similarity formula](#11-cosine-similarity-formula)
12. [Scores shown to the user](#12-scores-shown-to-the-user)
13. [Relevance threshold](#13-relevance-threshold)
14. [Evaluation](#14-evaluation)
15. [Search examples](#15-search-examples)
16. [Database design](#16-database-design)
17. [Running the application](#17-running-the-application)
18. [Environment configuration](#18-environment-configuration)
19. [Testing](#19-testing)
20. [Model download behavior](#20-model-download-behavior)
21. [Limitations and trade-offs](#21-limitations-and-trade-offs)
22. [Possible future improvements](#22-possible-future-improvements)

## 1. Project overview

Keyword search fails on Uzbek text for two reasons: the language is
agglutinative (one stem, many suffixes: *Temur, Temurning, Temurga*) and the
same idea can be phrased in many ways. Pure embedding search has the opposite
problem: it always returns the "closest" passages, even when none of them
answers the question. An early version of this app answered
*"Amir Temur qayerda tug'ilgan?"* with passages about Alisher Navoiy, poetry and
the Aral Sea, each shown with a similarity above 80%.

The current version combines three stages, each chosen and tuned on a
hand-labelled evaluation set (section 14):

- **dense retrieval** with `intfloat/multilingual-e5-small` for meaning,
- **BM25** keyword retrieval for exact names, places, dates and rare terms,
- a **cross-encoder reranker** that reads the question and the passage
  together and decides whether the passage answers it. Its score drives a
  calibrated threshold, so unanswerable questions return
  *"Ushbu soʻrov boʻyicha mos maʼlumot topilmadi."* instead of unrelated text.

## 2. Features

- Upload one or several PDFs (button or drag and drop), with an upload
  progress indicator.
- Validation: `.pdf` extension, PDF signature, readable/unencrypted file,
  size limit (30 MB by default), duplicate detection by SHA-256 content hash.
- Background indexing with Celery; statuses *Navbatda* (pending),
  *Qayta ishlanmoqda* (processing), *Tayyor* (ready), *Xatolik* (failed).
  The list refreshes itself while documents are being processed.
- Re-indexing of failed documents and of documents stuck in processing
  (e.g. after a worker was killed).
- Deleting a document removes its pages, chunks, vectors and file.
- Search returns at most 10 pages, each with document name, original PDF
  page number (linked to that page of the PDF), a short excerpt with the
  most relevant sentence highlighted, the full passage on demand and two
  clearly labelled scores. Fewer results, or none, are shown when fewer
  passages are relevant.
- Works without JavaScript too (plain HTML forms; HTMX only enhances them).

## 3. Technology stack

| Purpose | Technology |
| --- | --- |
| Web framework | Python 3.12, Django 5.2 |
| Front end | Django templates, HTMX 2 (vendored), plain CSS and a little JS |
| Database | SQLite (WAL mode) |
| PDF text extraction | PyMuPDF |
| Embeddings | sentence-transformers, `intfloat/multilingual-e5-small` (384 dimensions) |
| Reranker | sentence-transformers `CrossEncoder`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Keyword ranking | BM25, implemented in ~100 lines (`lexical_service.py`) |
| Vector math | NumPy |
| Background jobs | Celery 5 with Redis |
| Static files | WhiteNoise |
| Tests and linting | pytest, pytest-django, ruff |

## 4. Architecture

```
Browser ──HTMX──▶ Django (gunicorn) ──▶ SQLite
                     │  ▲                 ▲
          upload ────┘  │ search          │ pages, chunks, vectors
                        │                 │
                 Redis queue ──▶ Celery worker
                                   PyMuPDF → clean → chunk → embed → save
```

- **Upload** (`views.upload_documents` → `forms.DocumentUploadForm` →
  `indexing_service.create_document`): the file is validated, stored and a
  `Document` row is created with status *pending*. The Celery task is queued
  only after the transaction commits.
- **Indexing** (`tasks.index_document_task` → `indexing_service.index_document`):
  the worker atomically claims the document (*pending → processing*), does
  all slow work in memory, then writes pages, chunks, vectors and the *ready*
  status in one transaction, so a crash never leaves a half-indexed document.
- **Search** (`views.search` → `search_service.search`) runs in the web
  process; the stages are described in section 10.

The business logic lives in `documents/services/`, one module per concern;
views only translate HTTP to service calls.

## 5. Project structure

```
config/                    Django settings, URLs, Celery app, WSGI
documents/
  models.py                Document, DocumentPage, TextChunk
  forms.py                 upload validation
  views.py                 pages, upload, delete, retry, search
  tasks.py                 Celery task wrapper
  services/
    pdf_service.py         PyMuPDF: signature check, page count, text per page
    chunking_service.py    normalization, noise removal, page-aware chunking
    embedding_service.py   E5 model loading, prefixes, (de)serialization
    lexical_service.py     BM25 with Uzbek prefix stemming
    reranking_service.py   cross-encoder loading and scoring
    search_service.py      hybrid retrieval, fusion, reranking, threshold, snippets
    indexing_service.py    upload → index lifecycle
  tests/                   unit and integration tests
evaluation/
  queries.json             31 labelled Uzbek queries
  evaluate.py              runs the real pipeline and prints the metrics
templates/                 Uzbek UI (base page, partials, SVG icons)
static/                    CSS, JS, vendored HTMX
```

## 6. PDF processing pipeline

1. **Validation** (`pdf_service`): the `%PDF-` signature must appear in the
   first 1024 bytes, the file must open, must not be encrypted and must have
   at least one page.
2. **Extraction**: `page.get_text("text")` per page, in PyMuPDF's default
   reading order. (`sort=True` was tested and rejected: it interleaves the
   lines of two-column layouts.) Page numbers are 1-based, as in PDF viewers.
3. **Header/footer removal**: a short line (≤ 12 words, digits ignored so that
   "3 / 12" matches "4 / 12") that occurs on at least 60% of the pages of a
   document with three or more pages is treated as a running header or footer
   and removed.
4. **Normalization**: Unicode NFC; soft hyphens removed; a hyphenated word
   split over two lines is rejoined *keeping* the hyphen (Uzbek uses real
   hyphens: *bir-biridan*, *1960-yilga*); all whitespace collapsed.
   Uzbek letters (oʻ, gʻ, ʼ, Cyrillic ў, қ, ғ, ҳ) are never changed.
5. **Noise removal**: URLs (also when broken over lines inside parentheses)
   and numeric citation markers such as `[12]` are removed; they carry no
   meaning but matched many queries weakly.
6. A document without any extractable text (e.g. a scanned PDF) is marked
   *failed* with an explanation; OCR is not supported.

## 7. Chunking approach

- Chunks are built **per page** and never cross a page boundary, so every
  result can be attributed to exactly one PDF page.
- Target size **150 words with a 30-word overlap**. The E5 tokenizer produces
  about 2.5 tokens per Uzbek word (measured on the corpus), so a chunk is
  about 375 tokens: inside the 512-token limit of both models, with room for
  the prefix.
- Sentences are kept whole where possible; a sentence longer than a chunk is
  cut. Pages with fewer than 5 words (page numbers, lone titles) produce no
  chunk.
- **Measured alternative:** 80-word chunks with 20-word overlap were tried
  with the same reranker. Quality dropped (MRR 0.826 vs 0.907 in the lab
  setting) and, worse, short chunks lost the context that makes a passage
  irrelevant: the Navoiy sentence *"…Amir Temurning oʻgli Shohruh Mirzo
  shohligi davrida Hirotda tugʻildi"* scored +1.39 for
  *"Amir Temur qayerda tug'ilgan?"* instead of −0.71. 150 words were kept.
- For every chunk, the sentence vectors are also computed at indexing time
  (sentences capped at 35 words) and stored, so the highlighted sentence of a
  result can be picked instantly at search time.

## 8. Embedding model and why it was selected

`intfloat/multilingual-e5-small` (118M parameters, 384-dimensional vectors,
~0.5 GB RAM) was compared with `intfloat/multilingual-e5-base` (278M
parameters, 768 dimensions) on the same 31 queries, through the real
pipeline:

| Configuration | Recall@10 | MRR | Hit@1 | Indexing 11 PDFs | Peak RAM |
| --- | --- | --- | --- | --- | --- |
| e5-small, dense only | 0.870 | 0.726 | 0.609 | 198 s | 1.31 GB |
| e5-base, dense only | 0.891 | 0.841 | 0.783 | 482 s | 1.87 GB |
| e5-small, hybrid + reranker | 0.837 | 0.891 | 0.870 | 202 s | 1.84 GB |
| e5-base, hybrid + reranker | 0.826 | 0.891 | 0.870 | 484 s | 2.20 GB |

On its own, e5-base ranks clearly better. Once BM25 and the reranker are
added, the difference disappears: the reranker decides the final order and
only needs the right passage among the first 12 candidates, which e5-small
already provides. e5-base would cost 2.4× the indexing time and ~350 MB more
memory per process for no measured gain, so **e5-small was kept**.

Both models are multilingual, trained on data that includes Uzbek, small
enough for CPU, and free to use (MIT licence).

## 9. E5 query and passage prefixes

E5 models were trained with input prefixes, and using them matters:

- every chunk and sentence is embedded as `"passage: <text>"`,
- every search query is embedded as `"query: <text>"`.

Before embedding, all apostrophe look-alikes used in Uzbek Latin
(`ʻ ʼ ‘ ’ ` ´`) are mapped to `'`, because they tokenize differently and
users type them inconsistently. This is applied only to model input; the
stored and displayed text keeps the original characters.

## 10. Search algorithm: hybrid retrieval and reranking

```
query ─┬─▶ E5 query vector ─▶ cosine vs. all chunk vectors ─▶ dense ranking ─┐
       │                                                                     ├─▶ RRF ─▶ top 12 chunks
       └─▶ stems ─▶ BM25 over all chunk texts ───────────────▶ BM25 ranking ─┘           │
                                                                                         ▼
                                            cross-encoder(query, chunk) for each candidate
                                                                                         │
            drop score < 0.2 ─▶ best chunk per page ─▶ ≤ 10 results ─▶ highlight best sentence
```

1. **Dense retrieval.** The query vector is compared with every chunk vector
   (one NumPy matrix product; see section 11).
2. **Lexical retrieval (BM25).** Words are lowercased, apostrophes unified,
   Uzbek question words (*qayerda, qachon, nima, qanday…*) dropped, and every
   word is cut to its first **5 letters** as a crude stemmer, so *Temurning*,
   *Temurga* and *Temur* match. Prefix lengths 5, 6 and 7 and whole words
   were compared in the hybrid ranking (MRR 0.851, 0.849, 0.818 and 0.728 in
   the lab setting); 5 was kept. Standard BM25 parameters
   (k1 = 1.5, b = 0.75).
3. **Reciprocal Rank Fusion.** `score = 1/(60 + dense_rank) + 1/(60 + bm25_rank)`.
   RRF only uses ranks, so the incompatible scales (cosine ≈ 0.8–0.9, BM25
   0–30) need no tuning, and a chunk that contains none of the query words
   gets no BM25 contribution. Keyword matching can therefore *add* evidence
   for a passage but never replace the semantic ranking.
4. **Reranking.** The 12 best fused chunks are scored by the cross-encoder,
   which reads `(query, chunk)` together. 12 candidates were enough: 20
   candidates doubled the latency (5.6 s) without improving MRR
   (0.883 vs 0.899 in the lab setting). Several chunks of the same page may be
   candidates, because a long page can hold the answer in any of them.
5. **Threshold and de-duplication.** Chunks scoring below
   `SEARCH_MIN_RELEVANCE` (0.2) are dropped, then the best chunk per page is
   kept, up to 10 results.
6. **Snippet.** In each result the sentence whose stored vector is most similar
   to the query is highlighted, with up to 12 words of context on each side.

The in-memory index (vector matrix, texts and BM25 postings) is cached per
process and rebuilt automatically when the set of ready documents changes.

**Why a cross-encoder?** A bi-encoder (E5) embeds query and passage
separately, so it can only tell that both are "about the same topic". The
Navoiy page above contains *Amir Temur* and *tugʻildi* ("was born") and is
about a birth, so every method based on separate vectors or on keywords ranks
it high. The cross-encoder sees that the sentence is about Navoiy's birth,
not Temur's. On the evaluation set it was the only signal that separated
answerable from unanswerable queries (section 13).

**Reranker choice.** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (118M
parameters, multilingual MiniLM fine-tuned on mMARCO, Apache-2.0, no custom
code) was benchmarked. `BAAI/bge-reranker-v2-m3` (568M parameters, 2.3 GB of
float32 weights) was downloaded but not adopted: loading it next to the web
app would not fit the memory of the development machine and would take
roughly 5× the compute per pair on CPU, so it does not fit a small CPU
deployment. `jina-reranker-v2-base-multilingual` was excluded because of its
non-commercial licence. int8 dynamic quantization of the chosen reranker was
tried for speed but fails with the installed transformers version.

## 11. Cosine similarity formula

For a query vector **q** and a chunk vector **p**:

```
cos(q, p) = (q · p) / (‖q‖ · ‖p‖)
```

Both models' vectors are L2-normalized when they are created
(`normalize_embeddings=True`), so ‖q‖ = ‖p‖ = 1 and the cosine is simply the
dot product. All chunk vectors are stacked into one float32 matrix **M**
(n × 384), and `M @ q` gives the cosine of every chunk in a single operation;
for a few thousand chunks this takes milliseconds, so no vector database
is needed.

## 12. Scores shown to the user

Each result shows two separately labelled values:

- **Moslik** (relevance): *Yuqori* / *Oʻrtacha* / *Past* (high / medium /
  low), derived from the cross-encoder score (≥ 4, ≥ 1.5, otherwise). The raw
  score is shown on hover. Results are ordered by this value.
- **Kosinus oʻxshashlik** (cosine similarity) × 100, e.g. 86.5%, labelled as a
  mathematical similarity measure, with the exact value on hover.

Neither value is a probability that the answer is correct, and the page says
so. Cosine similarity is deliberately not used as "relevance": E5
similarities are compressed into a narrow, high band. In the evaluation,
passages returned for unanswerable queries had cosines of 0.80–0.85, which
is the same range as correct first answers (0.80–0.90).

## 13. Relevance threshold

The threshold was calibrated on two kinds of negative examples:

- 8 questions whose answer is in none of the 11 documents
  (football, the Tashkent metro, Python, blood pressure, Bitcoin, the Moon
  landing, brewing tea, the capital of Japan);
- the 4-document library this problem was first reported on (Alisher Navoiy,
  Fotosintez, Orol dengizi, Quyosh tizimi), where every Amir Temur, Ulugʻbek,
  Ibn Sino, Samarqand, Internet, climate and cotton question becomes
  unanswerable: 24 negatives, many of them topically close.

Measured on the real pipeline (threshold 0.0 at the time):

| Signal | Lowest correct top answer | Highest wrong result for an unanswerable query |
| --- | --- | --- |
| Cosine similarity (E5) | 0.80 | 0.85 (the Navoiy page for the Amir Temur question) |
| Reranker score | 0.37 | 0.01 |

Cosine ranges overlap, so no cosine threshold can work. The reranker scores
are separated; the threshold was set to **0.2**, between the two. It is a
setting (`SEARCH_MIN_RELEVANCE`), not a constant: with 31 queries this is a
sensible default, not a guarantee, and it should be re-checked with
`evaluation/evaluate.py` when documents of a different kind are added.

## 14. Evaluation

### Dataset

[`evaluation/queries.json`](evaluation/queries.json) contains 31 Uzbek
queries over 11 public uz.wikipedia.org articles saved as PDF (Alisher
Navoiy, Amir Temur, Fotosintez, Ibn Sino, Internet, Mirzo Ulugʻbek, Orol
dengizi, Oʻzbekiston iqlimi, Paxta, Quyosh tizimi, Samarqand; 101 pages).
The PDFs are not redistributed in this repository; save the articles as PDF
into `sample_pdfs/` to reproduce the numbers.

- 23 answerable queries: direct factual questions, paraphrases with
  different wording (*"Temurbek qaysi qishloqda dunyoga kelgan?"*,
  *"Avitsenna bolaligi…"*), exact names (*"ARPANET"*), historical and
  scientific questions;
- 8 queries with no answer in the corpus.

For every answerable query, the relevant pages were found by reading the
extracted page text, and an evidence quote is stored with the query. After
the first runs, pages that ranked high but were not labelled were read again
(pooling); two were added because they also state the answer
(Amir_Temur.pdf p9, Samarqand.pdf p16), and two others were checked and
stayed unlabelled because they do not answer the question.

### Metrics

Computed per page (the unit shown to the user), on the results actually
returned after the threshold:

- **Recall@10**: share of a query's relevant pages that are returned.
- **Precision@10**: relevant pages returned ÷ 10. Most queries have one or two
  relevant pages, so the maximum possible value is about 0.13.
- **MRR**: mean of 1 / rank of the first relevant page (0 if none returned).
- **Hit@1**: share of queries whose first result is relevant.
- **No-answer accuracy**: share of unanswerable queries that return nothing.

### Results

All numbers below come from `evaluation/evaluate.py`, which indexes the PDFs
with the application's own code into a temporary database and calls
`search_service.search()`. Hardware: AMD Ryzen 5 7520U laptop CPU (4 cores / 8 threads), 4 PyTorch
threads, no GPU, measured while a development server was also running.

**Full corpus (11 documents, 23 answerable + 8 unanswerable queries):**

| Pipeline | Recall@10 | Precision@10 | MRR | Hit@1 | No-answer accuracy | Search latency (median) |
| --- | --- | --- | --- | --- | --- | --- |
| Before: dense only, cosine ≥ 0.80 | 0.870 | 0.122 | 0.726 | 0.609 | 0.00 (0 / 8) | 47 ms |
| Dense + BM25 (RRF) | 0.935 | 0.130 | 0.811 | 0.739 | 0.00 (0 / 8) | 44 ms |
| Dense + reranker | 0.837 | 0.113 | 0.870 | 0.826 | 1.00 (8 / 8) | 2.4 s |
| **Final: dense + BM25 + reranker, threshold 0.2** | **0.837** | **0.113** | **0.891** | **0.870** | **1.00 (8 / 8)** | 2.4 s |

**The originally reported library (4 documents, 7 answerable + 24
unanswerable queries):**

| Pipeline | Recall@10 | MRR | Hit@1 | No-answer accuracy |
| --- | --- | --- | --- | --- |
| Before: dense only, cosine ≥ 0.80 | 1.000 | 0.804 | 0.714 | 0.04 (1 / 24) |
| **Final** | **0.964** | **1.000** | **1.000** | **1.00 (24 / 24)** |

What changed for *"Amir Temur qayerda tug'ilgan?"*:

- full corpus, before: Amir_Temur.pdf p1 and p2 first, then 8 more pages
  including Samarqand p9, Mirzo Ulugʻbek p2 and Alisher Navoiy p1, all between
  85% and 88% cosine;
- full corpus, now: Amir_Temur.pdf p2 (reranker 7.06, highlighting *"…Kesh shahri yaqinidagi Xoʻja ilgʻor qishlogʻida tugʻilgan"*), p1 (5.44) and p5 (0.79); no other page passes the threshold;
- 4-document library, before: Alisher_Navoiy.pdf p1 at 85% and other
  unrelated pages; now: *"Ushbu soʻrov boʻyicha mos maʼlumot topilmadi."*

### Trade-offs visible in the numbers

- **Recall@10 is lower than with plain hybrid search.** The threshold hides
  weakly related pages, and some of those were secondary relevant pages
  (e.g. the third and fourth pages explaining why the Aral Sea shrinks).
  Showing fewer, correct results was preferred over filling the list.
- **One answerable query is rejected**: *"Samarqand shahri necha yoshda?"*.
  The answer (the 2500th anniversary, Samarqand.pdf p6) is in a 20-page
  article whose many similar chunks push it out of the 12 candidates.
- **Latency**: the reranker makes a search take about 2–3 s on this CPU,
  compared with ~50 ms before. Indexing is unchanged.
- **Small dataset**: 31 queries over 11 articles is enough to compare
  configurations and to reject the cosine threshold, but each query moves
  MRR by about 0.04; differences of a few hundredths are noise.
- **Text cleanup**: removing URLs and citation markers did not measurably change the final pipeline (lab setting with the same reranker: MRR 0.906 without cleanup vs 0.899 with it, Recall@10 0.891 vs 0.902, i.e. one query either way, and the same no-answer separation). For dense-only search it was worse in the lab (MRR 0.807 vs 0.741). It is kept because it removes web addresses from displayed excerpts and from the BM25 vocabulary, not because of a measured quality gain.

Reproduce:

```bash
python evaluation/evaluate.py --pdf-dir sample_pdfs                     # final pipeline
python evaluation/evaluate.py --pdf-dir sample_pdfs --no-rerank --no-bm25
python evaluation/evaluate.py --pdf-dir sample_pdfs --verbose \
  --only Alisher_Navoiy.pdf,Fotosintez.pdf,Orol_dengizi.pdf,Quyosh_tizimi.pdf
python evaluation/evaluate.py --pdf-dir sample_pdfs \
  --model intfloat/multilingual-e5-base --dimension 768
```

## 15. Search examples

Real output of the final pipeline on the 11-document corpus (from
`evaluate.py --verbose`; scores rounded):

| # | Query | First result | Highlighted sentence | Moslik (reranker) | Cosine |
| --- | --- | --- | --- | --- | --- |
| 1 | Amir Temur qayerda tug'ilgan? | Amir_Temur.pdf, page 2 | …sichqon yilida Kesh shahri yaqinidagi Xoʻja ilgʻor qishlogʻida tugʻilgan. | Yuqori (7.06) | 87.3% |
| 2 | Ulugʻbek rasadxonasi qachon qurilgan? | Mirzo_Ulugʻbek.pdf, page 1 | U 1424—1429-yillarda Samarqandda Ulugʻbek rasadxonasini qurdirdi. | Yuqori (5.40) | 86.4% |
| 3 | Orol dengizi nima sababdan qurib bormoqda? | Orol_dengizi.pdf, page 4 | Orol dengizining qurishining asosiy sababi bu xoʻjalik ehtiyojlariga ishlatilishi yaʼni paxta, bugʻdoy sugʻorilishiga Amudaryo va Sirdaryodan foydalanganliklari uchun Orol dengiziga suv kam etib kela boshlagan. | Yuqori (8.39) | 87.1% |
| 4 | Navoiy besh dostonni necha yilda yozib tugatgan? | Alisher_Navoiy.pdf, page 3 | Navoiy besh dostonni ikki yilda tamomlaydi. | Yuqori (5.21) | 85.0% |
| 5 | ARPANET | Internet.pdf, page 4 | Bu voqealarning natijasida AQShda ARPANETning paydo boʻlishi voqealarning keyingi rivojlanishiga turtki boʻldi. | Past (0.84) | 79.8% |
| 6 | Bitkoin narxi qancha? | — | *Ushbu soʻrov boʻyicha mos maʼlumot topilmadi.* | — | — |

Example 5 is an exact-name query: dense search alone ranked a bibliography
page of the Amir Temur article first; BM25 brought the Internet page into the
candidates. Example 6 has no answer in the documents; before this change it
returned ten unrelated pages, led by Samarqand p9 (82.9%) and Alisher
Navoiy p7 (81.3%).

Not every highlight is the best sentence: the snippet is chosen by cosine
similarity between the query and each sentence, so for
*"Ibn Sino qayerda tugʻilgan?"* the correct page (Ibn_Sino.pdf p3) is ranked
first, but the highlighted sentence is about his father's move to Bukhara;
the sentence with *Afshona* is visible in the expanded passage.

### Screenshots

Taken in Chrome against the 4-document library from section 13.

| Results with labelled scores | Question without an answer | Phone width |
| --- | --- | --- |
| ![Search results](screenshots/search-results.png) | ![No answer](screenshots/no-answer.png) | ![Mobile](screenshots/search-results-mobile.png) |

## 16. Database design

```
Document 1 ── * DocumentPage 1 ── * TextChunk
```

- **Document**: `file`, `original_name`, `content_hash` (SHA-256, unique:
  duplicate uploads are rejected), `status`, `error_message`, `page_count`,
  `created_at`, `updated_at`.
- **DocumentPage**: `document`, `page_number` (1-based, unique per
  document), `text`.
- **TextChunk**: `page`, `position` (unique per page), `text`, `embedding`
  (384 float32 values as 1536 raw bytes in a `BinaryField`),
  `sentence_embeddings` (one vector per sentence, for snippets).

Deleting a document cascades to its pages and chunks, and the PDF file is
removed after the transaction commits. Vectors are stored as bytes rather
than JSON: they are 4× smaller and load directly into NumPy. The size is
validated on load, so vectors from a different model are skipped with a
warning instead of breaking search. SQLite runs in WAL mode with
`BEGIN IMMEDIATE` transactions, so the web process can read while the worker
writes.

## 17. Running the application

### Locally (without Docker)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env            # then set DJANGO_SECRET_KEY
python manage.py migrate
```

With Redis available, run the web app and a worker in two terminals:

```bash
python manage.py runserver
celery -A config worker --loglevel=info --concurrency=1
```

Without Redis, set `CELERY_TASK_ALWAYS_EAGER=true` in `.env`; uploads are
then indexed synchronously inside the upload request (slower, but no
worker or Redis needed). Open http://127.0.0.1:8000/.

### Docker

The Docker setup (`Dockerfile`, `docker-compose.yml`: web with gunicorn,
Celery worker, Redis, volumes for data and model cache) lives on the
`feat/docker` branch. It is not merged yet because `docker compose up --build`
has not been verified on a machine with Docker; it will be merged once it
has been. Usage there:

```bash
cp .env.example .env            # set DJANGO_SECRET_KEY
docker compose up --build
```

## 18. Environment configuration

All settings are read from environment variables; `.env` (git-ignored) is
loaded for local runs and never overrides variables that are already set.
See [`.env.example`](.env.example) for the full list. The most important:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DJANGO_SECRET_KEY` | — | required when `DJANGO_DEBUG` is false |
| `DJANGO_DEBUG` | `false` | development mode |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | host names served |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Redis for the task queue |
| `CELERY_TASK_ALWAYS_EAGER` | `false` | index inside the request (no Redis) |
| `MAX_UPLOAD_SIZE_MB` | `30` | upload size limit |
| `EMBEDDING_MODEL_NAME` / `EMBEDDING_DIMENSION` | e5-small / `384` | embedding model; changing it requires re-indexing |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `150` / `30` | chunking |
| `SEARCH_RESULT_LIMIT` | `10` | maximum results |
| `SEARCH_USE_BM25` | `true` | add BM25 to the dense ranking |
| `SEARCH_CANDIDATES` | `12` | candidates re-scored by the reranker |
| `SEARCH_MIN_RELEVANCE` | `0.2` | reranker score needed to show a passage |
| `RERANKER_MODEL_NAME` | mMiniLM cross-encoder | empty string disables reranking |
| `SEARCH_MIN_SIMILARITY` | `0.80` | cosine floor, used only without a reranker |

## 19. Testing

```bash
pytest                       # all tests
pytest -m "not integration"  # fast unit tests only (no models needed)
ruff check . && ruff format --check .
```

- Unit tests use a deterministic fake embedding model (bag of hashed words)
  and a fake reranker (share of query stems found in the passage), so they
  need no download and run in seconds. They cover PDF validation,
  normalization and noise removal, chunking, BM25, rank fusion, reranking
  order, the relevance threshold and the no-answer state, the top-10 limit,
  multiple documents and page attribution, the index cache, upload, delete,
  retry, views and templates.
- Integration tests (`-m integration`) use the real E5 model and the real
  reranker with excerpts of the evaluation articles; they check, for example,
  that *"Amir Temur qayerda tug'ilgan?"* finds the Temur page, and returns
  nothing when only the Navoiy and Fotosintez texts are indexed. They are
  skipped automatically when the models are not in the local cache.
- `evaluation/evaluate.py` measures retrieval quality end to end (section 14).

## 20. Model download behavior

Models are downloaded from the Hugging Face Hub on first use and cached
(`~/.cache/huggingface`, or `HF_HOME`; the Docker setup keeps it in a volume):

- the embedding model (~470 MB) when the first document is indexed or the
  first search runs;
- the reranker (~470 MB) on the first search.

The first search after a fresh install therefore takes noticeably longer.
Each process loads a model once and keeps it in memory (a lock prevents two
threads from loading it twice). With `HF_HUB_OFFLINE=1` the cache is used
without contacting the Hub.

## 21. Limitations and trade-offs

- **Search latency** of about 2–3 s on a laptop CPU, almost all of it in the
  reranker. Reranking can be disabled (`RERANKER_MODEL_NAME=`), which brings
  search back to ~50 ms but also removes the no-answer detection.
- **Memory**: the web process holds the embedding model and the reranker
  (about 1.8 GB peak in the evaluation run).
- **Calibrated on 31 queries over encyclopedia articles.** Other kinds of
  documents (laws, textbooks, scanned forms) may need a different threshold;
  re-run the evaluation with labelled queries for them.
- **Very short passages lose the context the reranker relies on.** The
  Navoiy sentence *"…Amir Temurning oʻgli Shohruh Mirzo shohligi davrida
  Hirotda tugʻildi"* scores −0.80 for *"Amir Temur qayerda tug'ilgan?"* inside
  its real 150-word chunk, but +1.56 on its own. A PDF whose page is a single
  short paragraph like that would still produce a false positive.
- **Long documents with many similar pages** can push the answer out of the
  12 reranker candidates (the Samarqand example).
- **No OCR**: scanned PDFs are rejected with an explanation.
- **Cyrillic and Latin Uzbek** are not transliterated: a Latin query matches
  Cyrillic text only as well as the multilingual models manage on their own.
- **Brute-force vector search and an in-memory BM25 index** are fine for
  thousands of chunks; hundreds of thousands would need an ANN index and a
  persistent full-text index.
- **SQLite** suits a single server with one indexing worker.

## 22. Possible future improvements

- Run the reranker as ONNX or quantized int8 to cut search latency.
- Larger, independently labelled evaluation set (several annotators),
  including Cyrillic queries and non-encyclopedic documents.
- Latin ↔ Cyrillic transliteration of queries and passages.
- A real Uzbek stemmer/lemmatizer for BM25 instead of 5-letter prefixes.
- OCR (e.g. Tesseract with the Uzbek language pack) for scanned PDFs.
- PostgreSQL with pgvector and full-text search for larger collections.
- Streaming results: show the hybrid ranking immediately, then refine it when
  the reranker finishes.
