"""Ingestion orchestration: load -> normalize -> chunk -> embed -> store, with stage evidence.

Re-ingesting identical normalized text for a tenant is a no-op (chunk and embed are
skipped), so it costs no embedding calls. An embedding deadline is enforced here; a
commit whose result is lost is reported as unknown_outcome, never as success.
"""

import asyncio
from dataclasses import dataclass
from time import perf_counter

from ..contracts import Classification, DomainError, StageView
from ..telemetry import stage_seconds, tracer
from .chunk import chunk_text
from .embed import Embedder
from .load import load_document
from .normalize import content_hash, normalize
from .store import ChunkRecord, CommitOutcomeUnknown, DatabaseUnavailable, DocumentStore

STAGE_NAMES = ("load", "normalize", "chunk", "embed", "store")


class IngestTimeout(Exception):
    pass


@dataclass(frozen=True)
class IngestOutcome:
    status: str  # created | unchanged | unknown_outcome
    filename: str  # the sanitised name, never the raw client value
    error_code: str | None
    document_id: str | None
    content_hash: str | None
    chunk_count: int
    classification: Classification
    stages: list[StageView]


class IngestService:
    def __init__(
        self,
        *,
        store: DocumentStore,
        embedder: Embedder,
        max_bytes: int,
        chunk_max_chars: int = 800,
        chunk_overlap_chars: int = 120,
        embed_batch_size: int = 16,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.max_bytes = max_bytes
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.embed_batch_size = embed_batch_size

    async def run(
        self,
        *,
        tenant_id: str,
        caller_id: str,
        filename: str,
        text: str,
        classification: Classification,
        deadline_seconds: float,
    ) -> IngestOutcome:
        stages = {name: StageView(name=name, status="pending") for name in STAGE_NAMES}

        def begin(name: str) -> float:
            stages[name].status = "running"
            return perf_counter()

        def finish(name: str, started: float, detail: str, count: int | None = None) -> None:
            duration = int((perf_counter() - started) * 1000)
            stages[name] = StageView(name=name, status="completed", duration_ms=duration, count=count, detail=detail)
            stage_seconds.labels(stage=name).observe(duration / 1000)

        started = begin("load")
        loaded = load_document(filename, text, self.max_bytes)
        finish("load", started, f"{len(text.encode('utf-8'))} bytes, UTF-8, {loaded.filename}")

        started = begin("normalize")
        normalized = normalize(loaded.text)
        if not normalized:
            raise DomainError(422, "EMPTY_DOCUMENT", "No text remained after normalization")
        digest = content_hash(normalized)
        finish("normalize", started, f"{len(normalized)} normalized characters")

        existing = await self.store.find_ready(tenant_id, digest)
        if existing is not None:
            if existing["classification"] != classification.value:
                raise DomainError(
                    409, "CLASSIFICATION_CONFLICT", "Identical content exists with a different classification"
                )
            stages["chunk"] = StageView(name="chunk", status="skipped", detail="already stored")
            stages["embed"] = StageView(name="embed", status="skipped", detail="no embedding calls")
            started = begin("store")
            finish("store", started, "content hash matched; nothing written", count=0)
            return IngestOutcome(
                "unchanged",
                loaded.filename,
                None,
                existing["id"],
                digest,
                int(existing["chunk_count"]),
                classification,
                list(stages.values()),
            )

        started = begin("chunk")
        chunks = chunk_text(normalized, self.chunk_max_chars, self.chunk_overlap_chars)
        finish("chunk", started, f"{len(chunks)} chunks, at most {self.chunk_max_chars} characters", len(chunks))

        started = begin("embed")
        vectors: list[list[float]] = []
        try:
            async with asyncio.timeout(deadline_seconds):
                with tracer.start_as_current_span("ingest.embed"):
                    for start in range(0, len(chunks), self.embed_batch_size):
                        batch = chunks[start : start + self.embed_batch_size]
                        vectors.extend(await self.embedder.embed([chunk.text for chunk in batch]))
        except TimeoutError as exc:
            stages["embed"] = StageView(name="embed", status="failed", detail="deadline exceeded")
            raise IngestTimeout("embed") from exc
        if len(vectors) != len(chunks):
            raise DomainError(502, "EMBEDDING_CONTRACT_VIOLATION", "Vector count does not match chunks")
        finish("embed", started, f"{len(vectors)} x {self.embedder.dimension}-d via {self.embedder.name}", len(vectors))

        started = begin("store")
        records = [
            ChunkRecord(index=chunk.index, text=chunk.text, content_hash=chunk.content_hash, vector=vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with tracer.start_as_current_span("ingest.store"):
            try:
                document_id, created = await self.store.commit(
                    tenant_id=tenant_id,
                    caller_id=caller_id,
                    filename=loaded.filename,
                    content_hash=digest,
                    classification=classification.value,
                    chunks=records,
                )
            except CommitOutcomeUnknown:
                stages["store"] = StageView(name="store", status="failed", detail="commit result not received")
                return IngestOutcome(
                    "unknown_outcome",
                    loaded.filename,
                    "UNKNOWN_REMOTE_OUTCOME",
                    None,
                    digest,
                    len(chunks),
                    classification,
                    list(stages.values()),
                )
            except DatabaseUnavailable as exc:
                raise DomainError(503, "DATABASE_UNAVAILABLE", "Database unavailable; nothing stored") from exc
        detail = (
            f"committed 1 document and {len(chunks)} chunks in one transaction"
            if created
            else "concurrent duplicate committed first; nothing written"
        )
        finish("store", started, detail, count=len(chunks))
        return IngestOutcome(
            "created" if created else "unchanged",
            loaded.filename,
            None,
            document_id,
            digest,
            len(chunks),
            classification,
            list(stages.values()),
        )
