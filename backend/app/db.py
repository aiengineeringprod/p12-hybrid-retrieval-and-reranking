"""Engine construction and schema. Vector and full-text DDL is explicit SQL, not generated ORM metadata.

One chunks table serves both retrievers: `embedding` (pgvector, HNSW cosine) and
`tsv` (a stored generated tsvector with a GIN index). Both are populated in the same
transaction as the chunk, so the two indexes can never disagree about what exists.
"""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

# Each statement runs separately (asyncpg rejects multi-statement prepared SQL).
SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    """
    CREATE TABLE IF NOT EXISTS documents_v1 (
      id uuid PRIMARY KEY,
      tenant_id varchar(80) NOT NULL,
      caller_id varchar(80) NOT NULL,
      filename varchar(255) NOT NULL,
      content_hash char(64) NOT NULL,
      classification varchar(16) NOT NULL
        CHECK (classification IN ('public','internal','confidential','restricted')),
      chunk_count integer NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
      embedding_model varchar(80) NOT NULL,
      created_at timestamptz NOT NULL,
      CONSTRAINT uq_document_tenant_hash UNIQUE (tenant_id, content_hash)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks_v1 (
      id bigserial PRIMARY KEY,
      document_id uuid NOT NULL REFERENCES documents_v1(id) ON DELETE CASCADE,
      tenant_id varchar(80) NOT NULL,
      chunk_index integer NOT NULL CHECK (chunk_index >= 0),
      classification varchar(16) NOT NULL
        CHECK (classification IN ('public','internal','confidential','restricted')),
      content text NOT NULL,
      content_hash char(64) NOT NULL,
      embedding vector(384) NOT NULL,
      embedding_model varchar(80) NOT NULL,
      tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
      CONSTRAINT uq_chunk_position UNIQUE (document_id, chunk_index)
    )
    """,
    "CREATE INDEX IF NOT EXISTS chunks_tenant_class_idx ON chunks_v1 (tenant_id, classification)",
    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks_v1 "
    "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)",
    "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks_v1 USING gin (tsv)",
    """
    CREATE TABLE IF NOT EXISTS idempotency_v1 (
      tenant_id varchar(80) NOT NULL,
      idem_key varchar(128) NOT NULL,
      operation varchar(16) NOT NULL CHECK (operation IN ('ingest','search')),
      fingerprint char(64) NOT NULL,
      status varchar(24) NOT NULL
        CHECK (status IN ('in_progress','completed','unknown_outcome')),
      response jsonb,
      created_at timestamptz NOT NULL,
      updated_at timestamptz NOT NULL,
      PRIMARY KEY (tenant_id, idem_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS search_runs_v1 (
      id uuid PRIMARY KEY,
      tenant_id varchar(80) NOT NULL,
      caller_id varchar(80) NOT NULL,
      status varchar(24) NOT NULL,
      error_code varchar(64),
      mode varchar(16) NOT NULL,
      reranker varchar(80) NOT NULL,
      query_hash char(64) NOT NULL,
      top_k integer NOT NULL,
      candidate_k integer NOT NULL,
      clearance varchar(16) NOT NULL,
      policy_version varchar(40) NOT NULL,
      trace_id char(32) NOT NULL,
      request_id varchar(64) NOT NULL,
      stages jsonb NOT NULL,
      hits jsonb NOT NULL,
      created_at timestamptz NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS search_runs_owner_idx ON search_runs_v1 (tenant_id, caller_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS audit_events_v1 (
      id bigserial PRIMARY KEY,
      tenant_id varchar(80) NOT NULL,
      caller_id varchar(80) NOT NULL,
      role varchar(16) NOT NULL,
      action varchar(32) NOT NULL,
      resource varchar(120) NOT NULL,
      policy_version varchar(40) NOT NULL,
      outcome varchar(32) NOT NULL,
      request_id varchar(64) NOT NULL,
      detail jsonb NOT NULL DEFAULT '{}'::jsonb,
      created_at timestamptz NOT NULL
    )
    """,
)


def create_engine_for(database_url: str) -> AsyncEngine:
    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        pool_timeout=5,
        connect_args={"timeout": 5, "command_timeout": 10},
    )


async def initialize_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        for statement in SCHEMA_STATEMENTS:
            await connection.execute(text(statement))


async def vector_extension_ready(engine: AsyncEngine) -> bool:
    async with engine.connect() as connection:
        found = await connection.scalar(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'"))
    return found is not None
