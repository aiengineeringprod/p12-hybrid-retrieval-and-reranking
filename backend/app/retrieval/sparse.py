"""Sparse retriever: PostgreSQL full-text search over the stored tsvector (GIN index).

Query terms are combined with OR and ranked with ts_rank_cd, so a chunk that matches
more of the query's terms ranks higher. Stopwords are removed by the english
configuration. Synonyms are not expanded here: this is the lexical baseline.
"""

import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..lexicon import STOPWORDS
from .types import Candidate

MAX_QUERY_TERMS = 16


def build_tsquery(query: str) -> str | None:
    """Quoted alphanumeric terms joined with OR. Returns None when nothing searchable remains."""
    seen: list[str] = []
    for token in re.findall(r"[a-z0-9]+", query.lower()):
        if token in STOPWORDS or token in seen:
            continue
        seen.append(token)
        if len(seen) == MAX_QUERY_TERMS:
            break
    if not seen:
        return None
    return " | ".join(f"'{term}'" for term in seen)


class SparseRetriever:
    name = "sparse"

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def search(self, tenant_id: str, query: str, classes: list[str], k: int) -> list[Candidate]:
        tsquery = build_tsquery(query)
        if tsquery is None:
            return []
        async with self.engine.connect() as connection:
            rows = (
                (
                    await connection.execute(
                        text(
                            "SELECT c.document_id, d.filename, c.chunk_index, c.classification, c.content, "
                            "ts_rank_cd(c.tsv, to_tsquery('english', :q)) AS score "
                            "FROM chunks_v1 c JOIN documents_v1 d ON d.id = c.document_id "
                            "WHERE c.tenant_id = :tenant AND c.classification = ANY(:classes) "
                            "AND c.tsv @@ to_tsquery('english', :q) "
                            "ORDER BY score DESC, d.filename, c.chunk_index LIMIT :k"
                        ),
                        {"q": tsquery, "tenant": tenant_id, "classes": classes, "k": k},
                    )
                )
                .mappings()
                .all()
            )
        return [
            Candidate(
                document_id=str(row["document_id"]),
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                classification=row["classification"],
                content=row["content"],
                score=float(row["score"]),
            )
            for row in rows
        ]
