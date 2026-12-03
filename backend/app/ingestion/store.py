"""Stage 4 - store: one transaction per document. Chunks, vectors and tsvectors commit together.

Idempotency: documents are unique on (tenant_id, content_hash). ON CONFLICT DO NOTHING
means a racing duplicate writes nothing and reports created=False. A failed run never
leaves a document with partial chunks.

Every read is filtered by tenant AND by the caller's clearance.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine


class CommitOutcomeUnknown(Exception):
    """The COMMIT statement was sent but its result was not received."""


class DatabaseUnavailable(Exception):
    """Failed before commit; nothing was stored."""


@dataclass(frozen=True)
class ChunkRecord:
    index: int
    text: str
    content_hash: str
    vector: list[float]


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


def _uuid(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError:
        return UUID(int=0)  # matches no row; does not reveal whether the ID format was wrong


class DocumentStore:
    def __init__(self, engine: AsyncEngine, embedding_model: str) -> None:
        self.engine = engine
        self.embedding_model = embedding_model

    async def find_ready(self, tenant_id: str, content_hash: str) -> dict | None:
        async with self.engine.connect() as connection:
            row = (
                (
                    await connection.execute(
                        text(
                            "SELECT id, classification, chunk_count FROM documents_v1 "
                            "WHERE tenant_id = :tenant AND content_hash = :hash"
                        ),
                        {"tenant": tenant_id, "hash": content_hash},
                    )
                )
                .mappings()
                .first()
            )
        return None if row is None else {**row, "id": str(row["id"])}

    async def commit(
        self,
        *,
        tenant_id: str,
        caller_id: str,
        filename: str,
        content_hash: str,
        classification: str,
        chunks: list[ChunkRecord],
    ) -> tuple[str, bool]:
        document_id = uuid4()
        now = datetime.now(UTC)
        async with self.engine.connect() as connection:
            transaction = await connection.begin()
            try:
                inserted = await connection.scalar(
                    text(
                        "INSERT INTO documents_v1 (id, tenant_id, caller_id, filename, content_hash, "
                        "classification, chunk_count, embedding_model, created_at) "
                        "VALUES (:id, :tenant, :caller, :filename, :hash, :classification, :count, "
                        ":model, :now) ON CONFLICT (tenant_id, content_hash) DO NOTHING RETURNING id"
                    ),
                    {
                        "id": document_id,
                        "tenant": tenant_id,
                        "caller": caller_id,
                        "filename": filename,
                        "hash": content_hash,
                        "classification": classification,
                        "count": len(chunks),
                        "model": self.embedding_model,
                        "now": now,
                    },
                )
                if inserted is None:
                    await transaction.rollback()
                    existing = await self.find_ready(tenant_id, content_hash)
                    if existing is None:
                        raise DatabaseUnavailable("Conflicting document vanished during commit")
                    return existing["id"], False
                if chunks:
                    await connection.execute(
                        text(
                            "INSERT INTO chunks_v1 (document_id, tenant_id, chunk_index, classification, "
                            "content, content_hash, embedding, embedding_model) VALUES (:doc, :tenant, "
                            ":index, :classification, :content, :hash, CAST(:embedding AS vector), :model)"
                        ),
                        [
                            {
                                "doc": document_id,
                                "tenant": tenant_id,
                                "index": chunk.index,
                                "classification": classification,
                                "content": chunk.text,
                                "hash": chunk.content_hash,
                                "embedding": vector_literal(chunk.vector),
                                "model": self.embedding_model,
                            }
                            for chunk in chunks
                        ],
                    )
            except SQLAlchemyError as exc:
                await transaction.rollback()
                raise DatabaseUnavailable("Database write failed before commit") from exc
            try:
                await transaction.commit()
            except SQLAlchemyError as exc:
                raise CommitOutcomeUnknown("COMMIT result not received") from exc
        return str(document_id), True

    async def list_documents(self, tenant_id: str, classes: list[str]) -> list[dict]:
        async with self.engine.connect() as connection:
            rows = (
                (
                    await connection.execute(
                        text(
                            "SELECT id, filename, classification, content_hash, chunk_count, "
                            "embedding_model, created_at FROM documents_v1 "
                            "WHERE tenant_id = :tenant AND classification = ANY(:classes) "
                            "ORDER BY created_at DESC LIMIT 100"
                        ),
                        {"tenant": tenant_id, "classes": classes},
                    )
                )
                .mappings()
                .all()
            )
        return [{**row, "id": str(row["id"])} for row in rows]

    async def get_document(self, tenant_id: str, document_id: str, classes: list[str]) -> dict | None:
        async with self.engine.connect() as connection:
            row = (
                (
                    await connection.execute(
                        text(
                            "SELECT id, filename, classification, content_hash, chunk_count, "
                            "embedding_model, created_at FROM documents_v1 "
                            "WHERE tenant_id = :tenant AND id = :id AND classification = ANY(:classes)"
                        ),
                        {"tenant": tenant_id, "id": _uuid(document_id), "classes": classes},
                    )
                )
                .mappings()
                .first()
            )
            if row is None:
                return None
            chunks = (
                (
                    await connection.execute(
                        text(
                            "SELECT chunk_index, content, length(content) AS char_count FROM chunks_v1 "
                            "WHERE document_id = :id ORDER BY chunk_index"
                        ),
                        {"id": _uuid(document_id)},
                    )
                )
                .mappings()
                .all()
            )
        return {**row, "id": str(row["id"]), "chunks": [dict(c) for c in chunks]}

    async def delete_document(self, tenant_id: str, document_id: str, classes: list[str]) -> bool:
        async with self.engine.begin() as connection:
            result = await connection.execute(
                text(
                    "DELETE FROM documents_v1 WHERE tenant_id = :tenant AND id = :id AND classification = ANY(:classes)"
                ),
                {"tenant": tenant_id, "id": _uuid(document_id), "classes": classes},
            )
        return result.rowcount == 1
