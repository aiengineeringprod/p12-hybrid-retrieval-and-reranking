"""Offline evaluation: the same fixture corpus and queries, run under each retrieval mode.

Procedure (repeatable): ingest fixtures/corpus.json into an isolated tenant, run every
query in fixtures/queries.json under four modes with candidate_k=20 and top_k=10, then
score recall@3 (expected document in the top 3 hits) and MRR@10 (reciprocal rank of the
first expected hit within 10). The tenant's documents are deleted afterwards.

Usage:  DATABASE_URL=... python -m app.eval_harness [--write]
Results are written to app/fixtures/eval_results.json only with --write.
"""

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path

from sqlalchemy import text

from .contracts import Classification
from .db import create_engine_for, initialize_schema
from .ingestion.embed import FixtureEmbedder
from .ingestion.service import IngestService
from .ingestion.store import DocumentStore
from .rerankers.fixture import FixtureReranker
from .retrieval.dense import DenseRetriever
from .retrieval.sparse import SparseRetriever
from .search import HybridSearch

FIXTURES = Path(__file__).resolve().parent / "fixtures"
EVAL_TENANT = "eval-lab"
MODES: tuple[tuple[str, str, bool], ...] = (
    ("dense_only", "dense_only", False),
    ("sparse_only", "sparse_only", False),
    ("hybrid", "hybrid", False),
    ("hybrid_rerank", "hybrid", True),
)


def score(ranked_filenames: list[str], expected: str) -> tuple[int, float]:
    """Return (hit in top 3 as 0/1, reciprocal rank within top 10 or 0.0)."""
    for position, name in enumerate(ranked_filenames[:10], start=1):
        if name == expected:
            return (1 if position <= 3 else 0), 1.0 / position
    return 0, 0.0


async def run_evaluation(database_url: str) -> dict:
    corpus = json.loads((FIXTURES / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((FIXTURES / "queries.json").read_text(encoding="utf-8"))["queries"]
    engine = create_engine_for(database_url)
    embedder = FixtureEmbedder()
    store = DocumentStore(engine, embedding_model=embedder.name)
    ingest = IngestService(store=store, embedder=embedder, max_bytes=256 * 1024)
    search_by_mode = {
        "dense_only": HybridSearch(dense=DenseRetriever(engine, embedder), sparse=None, reranker=None),
        "sparse_only": HybridSearch(dense=None, sparse=SparseRetriever(engine), reranker=None),
        "hybrid": HybridSearch(dense=DenseRetriever(engine, embedder), sparse=SparseRetriever(engine), reranker=None),
        "hybrid_rerank": HybridSearch(
            dense=DenseRetriever(engine, embedder), sparse=SparseRetriever(engine), reranker=FixtureReranker()
        ),
    }
    try:
        await initialize_schema(engine)
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM documents_v1 WHERE tenant_id = :t"), {"t": EVAL_TENANT})
        for document in corpus["documents"]:
            await ingest.run(
                tenant_id=EVAL_TENANT,
                caller_id="eval",
                filename=document["filename"],
                text=document["text"],
                classification=Classification(document["classification"]),
                deadline_seconds=30,
            )
        results: dict[str, dict] = {}
        classes = [c.value for c in Classification]
        for label, mode, rerank in MODES:
            per_query: list[dict] = []
            by_kind: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for item in queries:
                outcome = await search_by_mode[mode].run(
                    tenant_id=EVAL_TENANT,
                    classes=classes,
                    query=item["query"],
                    mode=mode,
                    top_k=10,
                    candidate_k=20,
                    rerank=rerank,
                    deadline_seconds=30,
                )
                names = [hit.fused.candidate.filename for hit in outcome.hits]
                hit3, rr = score(names, item["expected"])
                per_query.append(
                    {
                        "id": item["id"],
                        "kind": item["kind"],
                        "top_filename": names[0] if names else None,
                        "hit_at_3": hit3,
                        "reciprocal_rank": round(rr, 4),
                    }
                )
                by_kind[item["kind"]].append((hit3, rr))
            results[label] = {
                "recall_at_3": round(sum(r["hit_at_3"] for r in per_query) / len(per_query), 4),
                "mrr_at_10": round(sum(r["reciprocal_rank"] for r in per_query) / len(per_query), 4),
                "by_kind": {
                    kind: {
                        "recall_at_3": round(sum(h for h, _ in pairs) / len(pairs), 4),
                        "mrr_at_10": round(sum(r for _, r in pairs) / len(pairs), 4),
                    }
                    for kind, pairs in sorted(by_kind.items())
                },
                "queries": per_query,
            }
        return {
            "dataset": {
                "corpus": corpus["version"],
                "queries": "1.0.0",
                "documents": len(corpus["documents"]),
                "queries_count": len(queries),
            },
            "environment": {
                "embedder": embedder.name,
                "reranker": FixtureReranker.name,
                "candidate_k": 20,
                "top_k": 10,
                "rrf_k": 60,
            },
            "modes": results,
            "limitations": "Fixture embedder and reranker, 8 documents, 12 queries. Small sample: "
            "differences of one query are not statistically meaningful.",
        }
    finally:
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM documents_v1 WHERE tenant_id = :t"), {"t": EVAL_TENANT})
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write app/fixtures/eval_results.json")
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", ""))
    args = parser.parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL or pass --database-url")
    report = asyncio.run(run_evaluation(args.database_url))
    summary = {
        mode: {"recall_at_3": v["recall_at_3"], "mrr_at_10": v["mrr_at_10"]} for mode, v in report["modes"].items()
    }
    print(json.dumps(summary, indent=2))
    if args.write:
        (FIXTURES / "eval_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
