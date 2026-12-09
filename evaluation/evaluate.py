"""Measure search quality of the real application pipeline.

Indexes the PDFs of a folder into a temporary database (your own data/ is
never touched), runs every query of evaluation/queries.json through
search_service.search() and prints page-level retrieval metrics.

    python evaluation/evaluate.py --pdf-dir sample_pdfs
    python evaluation/evaluate.py --pdf-dir sample_pdfs --no-rerank --no-bm25
    python evaluation/evaluate.py --pdf-dir sample_pdfs \\
        --only Alisher_Navoiy.pdf,Fotosintez.pdf,Orol_dengizi.pdf,Quyosh_tizimi.pdf

A query is "answerable" when at least one of its relevant pages is in the
indexed documents; otherwise the correct behaviour is to return nothing.

Metrics (pages, top 10, after the relevance threshold):
- Recall@10: share of the relevant pages that were returned.
- Precision@10: relevant pages returned / 10. Most queries have one or two
  relevant pages, so the best possible value here is far below 1.
- MRR: mean of 1 / rank of the first relevant page (0 if none returned).
- Hit@1: share of queries whose first result is a relevant page.
- No-answer accuracy: share of unanswerable queries that returned nothing.
- Rejected answerable: answerable queries that returned nothing.
"""

import argparse
import json
import os
import resource
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERIES = Path(__file__).resolve().parent / "queries.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--only", help="comma-separated PDF names to index (default: all)")
    parser.add_argument("--no-rerank", action="store_true", help="disable the cross-encoder")
    parser.add_argument("--no-bm25", action="store_true", help="dense ranking only")
    parser.add_argument("--model", help="embedding model name (default: from settings)")
    parser.add_argument("--dimension", type=int, help="embedding dimension of --model")
    parser.add_argument("--json", type=Path, help="also write the results to this file")
    parser.add_argument("--verbose", action="store_true", help="print the top results per query")
    return parser.parse_args()


def configure(args, data_dir: str) -> None:
    """Point Django at a throwaway data dir and apply the variant settings."""
    os.environ["APP_DATA_DIR"] = data_dir
    os.environ["DJANGO_DEBUG"] = "true"
    os.environ.setdefault("DJANGO_SECRET_KEY", "evaluation-only")
    os.environ["CELERY_TASK_ALWAYS_EAGER"] = "true"
    if args.no_rerank:
        os.environ["RERANKER_MODEL_NAME"] = ""
    if args.no_bm25:
        os.environ["SEARCH_USE_BM25"] = "false"
    if args.model:
        os.environ["EMBEDDING_MODEL_NAME"] = args.model
    if args.dimension:
        os.environ["EMBEDDING_DIMENSION"] = str(args.dimension)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    sys.path.insert(0, str(ROOT))

    import django

    django.setup()
    from django.core.management import call_command

    call_command("migrate", verbosity=0)


def index_pdfs(pdf_paths: list[Path]) -> float:
    from django.core.files.base import ContentFile

    from documents.models import Document
    from documents.services import indexing_service

    started = time.perf_counter()
    for path in pdf_paths:
        data = path.read_bytes()
        document = Document(
            original_name=path.name, content_hash=indexing_service.content_hash(data)
        )
        document.file.save(path.name, ContentFile(data), save=True)
        indexing_service.index_document(document.pk)
        document.refresh_from_db()
        if document.status != Document.Status.READY:
            raise SystemExit(f"{path.name} failed to index: {document.error_message}")
    return time.perf_counter() - started


def evaluate(queries: list[dict], indexed: set[str], verbose: bool) -> dict:
    from django.conf import settings

    from documents.services import search_service

    search_service.search("tayyorlash")  # load the models before timing
    answerable, unanswerable, latencies = [], [], []
    for item in queries:
        relevant = {(doc, page) for doc, page in item["relevant"] if doc in indexed}
        started = time.perf_counter()
        results = search_service.search(item["query"])
        latencies.append(time.perf_counter() - started)
        pages = [(result.document_name, result.page_number) for result in results]

        if verbose:
            marks = ["*" if page in relevant else " " for page in pages]
            shown = ", ".join(
                f"{mark}{doc} p{page} ({_score(result)})"
                for mark, (doc, page), result in zip(marks, pages, results, strict=True)
            )
            print(f"- {item['query']}\n    {shown[:400] or '(no results)'}")
            if results:
                print(f"    highlighted: {results[0].snippet.match}")

        if not relevant:
            unanswerable.append(not results)
            continue
        hits = [page in relevant for page in pages]
        first = next((rank for rank, hit in enumerate(hits, start=1) if hit), None)
        answerable.append(
            {
                "recall": sum(hits) / len(relevant),
                "precision": sum(hits) / settings.SEARCH_RESULT_LIMIT,
                "reciprocal_rank": 1 / first if first else 0.0,
                "hit1": bool(hits and hits[0]),
                "rejected": not results,
            }
        )

    def mean(key):
        return round(statistics.mean(row[key] for row in answerable), 3) if answerable else None

    return {
        "answerable_queries": len(answerable),
        "unanswerable_queries": len(unanswerable),
        "recall@10": mean("recall"),
        "precision@10": mean("precision"),
        "mrr": mean("reciprocal_rank"),
        "hit@1": mean("hit1"),
        "rejected_answerable": sum(row["rejected"] for row in answerable),
        "no_answer_accuracy": (
            round(sum(unanswerable) / len(unanswerable), 3) if unanswerable else None
        ),
        "latency_ms_median": round(1000 * statistics.median(latencies)),
        "latency_ms_max": round(1000 * max(latencies)),
    }


def _score(result) -> str:
    if result.relevance is not None:
        return f"rerank {result.relevance:.2f}, cos {result.similarity:.3f}"
    return f"cos {result.similarity:.3f}"


def main():
    args = parse_args()
    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if args.only:
        wanted = set(args.only.split(","))
        pdfs = [path for path in pdfs if path.name in wanted]
    if not pdfs:
        raise SystemExit("No PDFs to index.")

    data_dir = tempfile.mkdtemp(prefix="pdf-search-eval-")
    try:
        configure(args, data_dir)
        from django.conf import settings

        indexing_seconds = index_pdfs(pdfs)
        queries = json.loads(QUERIES.read_text(encoding="utf-8"))["queries"]
        report = {
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "reranker": settings.RERANKER_MODEL_NAME or None,
            "bm25": settings.SEARCH_USE_BM25,
            "documents": len(pdfs),
            "indexing_seconds": round(indexing_seconds, 1),
            **evaluate(queries, {path.name for path in pdfs}, args.verbose),
            "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        }
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
