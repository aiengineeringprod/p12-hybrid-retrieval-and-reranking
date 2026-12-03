"""Dense retriever: embed the query, then ORDER BY cosine distance on the HNSW index.

The tenant and clearance filters are part of the SQL, so the index search never
returns a row the caller may not read.
"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..ingestion.embed import Embedder
from ..ingestion.store import vector_literal
from .types import Candidate


class DenseRetriever:
    name = "dense"

    def __init__(self, engine: AsyncEngine, embedder: Embedder) -> None:
        self.engine = engine
        self.embedder = embedder

    async def search(self, tenant_id: str, query: str, classes: list[str], k: int) -> list[Candidate]:
        vector = (await self.embedder.embed([query]))[0]
        literal = vector_literal(vector)
        async with self.engine.connect() as connection:
            rows = (
                (
                    await connection.execute(
                        text(
                            "SELECT c.document_id, d.filename, c.chunk_index, c.classification, c.content, "
                            "1 - (c.embedding <=> CAST(:query AS vector)) AS score "
                            "FROM chunks_v1 c JOIN documents_v1 d ON d.id = c.document_id "
                            "WHERE c.tenant_id = :tenant AND c.classification = ANY(:classes) "
                            "ORDER BY c.embedding <=> CAST(:query AS vector), d.filename, c.chunk_index "
                            "LIMIT :k"
                        ),
                        {"query": literal, "tenant": tenant_id, "classes": classes, "k": k},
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
