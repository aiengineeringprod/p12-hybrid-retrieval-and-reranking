"""Integration tests on PostgreSQL 16+ with pgvector: schema, indexes, atomic store, dense and sparse retrieval.

Requires TEST_DATABASE_URL (an isolated p12_test* database). Skipped with a failure if missing.
"""

import pytest
from sqlalchemy import text
from support import ALL_CLASSES, corpus, ingest, ingest_corpus, reset

from app.db import create_engine_for
from app.ingestion.embed import FixtureEmbedder
from app.ingestion.service import IngestService
from app.ingestion.store import ChunkRecord, DatabaseUnavailable, DocumentStore
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def stack(database_url):
    engine = create_engine_for(database_url)
    await reset(engine)
    embedder = FixtureEmbedder()
    documents = DocumentStore(engine, embedding_model=embedder.name)
    service = IngestService(store=documents, embedder=embedder, max_bytes=256 * 1024)
    yield engine, documents, service, DenseRetriever(engine, embedder), SparseRetriever(engine)
    await engine.dispose()


async def test_schema_declares_vector_384_hnsw_cosine_and_gin_tsvector(stack):
    engine, *_ = stack
    async with engine.connect() as connection:
        type_name = await connection.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks_v1'::regclass AND attname = 'embedding'"
            )
        )
        indexes = dict(
            (
                await connection.execute(
                    text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks_v1'")
                )
            ).all()
        )
        generated = await connection.scalar(
            text(
                "SELECT generation_expression FROM information_schema.columns "
                "WHERE table_name = 'chunks_v1' AND column_name = 'tsv'"
            )
        )
    assert type_name == "vector(384)"
    assert "USING hnsw" in indexes["chunks_embedding_hnsw"] and "vector_cosine_ops" in indexes["chunks_embedding_hnsw"]
    assert "USING gin" in indexes["chunks_tsv_gin"] and "tsv" in indexes["chunks_tsv_gin"]
    assert "to_tsvector" in generated


async def test_generated_tsvector_is_filled_for_every_chunk_in_the_same_transaction(stack):
    engine, _, service, _, _ = stack
    await ingest_corpus(service, "tenant-a")
    async with engine.connect() as connection:
        total, indexed = (await connection.execute(text("SELECT count(*), count(tsv) FROM chunks_v1"))).one()
    assert total > 0 and total == indexed


async def test_dense_query_plan_uses_the_hnsw_index_when_scans_are_disabled(stack):
    engine, _, service, _, _ = stack
    await ingest_corpus(service, "tenant-a")
    async with engine.connect() as connection:
        transaction = await connection.begin()
        await connection.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(
            row[0]
            for row in await connection.execute(
                text("EXPLAIN SELECT id FROM chunks_v1 ORDER BY embedding <=> CAST(:q AS vector) LIMIT 3"),
                {"q": "[" + ",".join(["0.0"] * 383 + ["1.0"]) + "]"},
            )
        )
        await transaction.rollback()
    assert "chunks_embedding_hnsw" in plan


async def test_commit_is_idempotent_on_tenant_and_content_hash(stack):
    _, documents, service, _, _ = stack
    first = await ingest(service, "tenant-a", corpus()[0])
    second = await ingest(service, "tenant-a", corpus()[0])
    assert first.status == "created" and second.status == "unchanged"
    assert first.document_id == second.document_id
    stages = {stage.name: stage.status for stage in second.stages}
    assert stages["chunk"] == "skipped" and stages["embed"] == "skipped"


async def test_same_content_in_another_tenant_is_stored_separately(stack):
    _, _, service, _, _ = stack
    a = await ingest(service, "tenant-a", corpus()[0])
    b = await ingest(service, "tenant-b", corpus()[0])
    assert a.status == "created" and b.status == "created" and a.document_id != b.document_id


async def test_failed_write_leaves_no_partial_document(stack):
    engine, documents, _, _, _ = stack
    bad = ChunkRecord(index=0, text="one chunk", content_hash="0" * 64, vector=[0.1, 0.2])  # not 384-d
    with pytest.raises(DatabaseUnavailable):
        await documents.commit(
            tenant_id="tenant-a",
            caller_id="e",
            filename="x.md",
            content_hash="f" * 64,
            classification="internal",
            chunks=[bad],
        )
    async with engine.connect() as connection:
        documents_count = await connection.scalar(text("SELECT count(*) FROM documents_v1"))
        chunks_count = await connection.scalar(text("SELECT count(*) FROM chunks_v1"))
    assert (documents_count, chunks_count) == (0, 0)


async def test_dense_finds_a_synonym_and_sparse_finds_an_exact_code(stack):
    _, _, service, dense, sparse = stack
    await ingest_corpus(service, "tenant-a")
    # "vacation" never appears in the corpus, so full-text search cannot match it at all.
    assert await sparse.search("tenant-a", "vacation", ALL_CLASSES, 5) == []
    synonym = await dense.search("tenant-a", "vacation accumulates monthly", ALL_CLASSES, 3)
    assert "leave-policy.md" in {hit.filename for hit in synonym}
    assert (await dense.search("tenant-a", "vacation", ALL_CLASSES, 1))[0].filename.endswith("leave.md")
    code = await sparse.search("tenant-a", "What does reference code EXP-4417 apply to?", ALL_CLASSES, 3)
    assert code[0].filename == "expense-policy.md"
    assert code == sorted(code, key=lambda c: -c.score)


async def test_retrieval_is_scoped_to_tenant_and_to_clearance(stack):
    _, _, service, dense, sparse = stack
    await ingest_corpus(service, "tenant-a")  # password-policy.md is confidential
    internal = ["public", "internal"]
    for retriever in (dense, sparse):
        query = "passphrase length multi-factor" if retriever is sparse else "minimum passphrase length"
        hits = await retriever.search("tenant-a", query, internal, 10)
        assert all(hit.classification in internal for hit in hits)
        assert "password-policy.md" not in {hit.filename for hit in hits}
        cleared = await retriever.search("tenant-a", query, ALL_CLASSES, 10)
        assert "password-policy.md" in {hit.filename for hit in cleared}
        assert await retriever.search("tenant-b", query, ALL_CLASSES, 10) == []


async def test_sparse_returns_nothing_for_stopword_only_queries(stack):
    _, _, service, _, sparse = stack
    await ingest_corpus(service, "tenant-a")
    assert await sparse.search("tenant-a", "what is the", ALL_CLASSES, 5) == []
