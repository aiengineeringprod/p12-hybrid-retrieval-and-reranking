"""Helpers shared by integration tests. Imported directly because tests/ is on sys.path."""

import json
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.contracts import Classification
from app.db import initialize_schema

FIXTURES = Path(__file__).resolve().parents[1] / "app" / "fixtures"
TABLES = "chunks_v1, documents_v1, idempotency_v1, search_runs_v1, audit_events_v1"


def corpus() -> list[dict]:
    return json.loads((FIXTURES / "corpus.json").read_text(encoding="utf-8"))["documents"]


async def reset(engine: AsyncEngine) -> None:
    await initialize_schema(engine)
    async with engine.begin() as connection:
        await connection.execute(text(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE"))


async def ingest(service, tenant: str, document: dict, classification: str | None = None):
    return await service.run(
        tenant_id=tenant,
        caller_id="engineer",
        filename=document["filename"],
        text=document["text"],
        classification=Classification(classification or document["classification"]),
        deadline_seconds=30,
    )


async def ingest_corpus(service, tenant: str) -> None:
    for document in corpus():
        await ingest(service, tenant, document)


ALL_CLASSES = [c.value for c in Classification]
