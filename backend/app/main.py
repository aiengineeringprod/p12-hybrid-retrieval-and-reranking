"""FastAPI entry point: authentication, roles, clearance, budgets, routes and OpenAPI metadata."""

import hashlib
import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.exc import SQLAlchemyError

from .audit import EvidenceStore
from .config import Settings
from .contracts import (
    CONTRACT_VERSION,
    ROLE_CLEARANCE,
    WRITE_ROLES,
    ChunkPreview,
    Classification,
    DocumentDetail,
    DocumentSummary,
    DomainError,
    ErrorResponse,
    IngestRequest,
    IngestResponse,
    Principal,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SearchRunView,
    StageView,
    at_most,
    within_clearance,
)
from .db import create_engine_for, initialize_schema, vector_extension_ready
from .idempotency import IdempotencyStore, fingerprint
from .ingestion.embed import EMBEDDING_DIMENSION, Embedder
from .ingestion.service import IngestService, IngestTimeout
from .ingestion.store import DocumentStore
from .providers import build_embedder, build_reranker
from .retrieval.dense import DenseRetriever
from .retrieval.sparse import SparseRetriever
from .search import HybridSearch, SearchTimeout
from .telemetry import configure_tracing, idempotent_replays_total, ingestions_total, searches_total

logger = logging.getLogger("p12")
api_key = APIKeyHeader(name="X-API-Key", auto_error=False)
APP_ROOT = Path(__file__).resolve().parent
FIXTURES = APP_ROOT / "fixtures"
# Allowlist for the Code Explained page. Nothing outside this map is readable.
CODE_MODULES: dict[str, str] = {
    "search": "search.py",
    "fusion": "retrieval/fusion.py",
    "dense": "retrieval/dense.py",
    "sparse": "retrieval/sparse.py",
    "reranker-contract": "rerankers/base.py",
    "reranker-fixture": "rerankers/fixture.py",
    "reranker-azure": "rerankers/azure_llm.py",
    "ingest": "ingestion/service.py",
    "store": "ingestion/store.py",
    "idempotency": "idempotency.py",
    "api": "main.py",
}


def preview(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


async def authenticate(request: Request, key: Annotated[str | None, Depends(api_key)]) -> Principal:
    if key:
        for configured, principal in request.app.state.settings.auth_keys.items():
            if hmac.compare_digest(key, configured):
                return principal
    raise DomainError(401, "AUTHENTICATION_REQUIRED", "Provide a valid X-API-Key")


Identity = Annotated[Principal, Depends(authenticate)]
OptionalIdempotencyKey = Annotated[
    str | None,
    Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[\w.-]+$"),
]


def check_identity(tenant_id: str, caller_id: str, principal: Principal) -> None:
    """Tenant and caller in a body are claims. They must equal the credential, never override it."""
    if tenant_id != principal.tenant_id or caller_id != principal.caller_id:
        raise DomainError(403, "IDENTITY_MISMATCH", "Tenant and caller must match the credential")


def require_writer(principal: Principal) -> None:
    if principal.role not in WRITE_ROLES:
        raise DomainError(403, "ROLE_REQUIRED", "This action requires contributor or steward role")


def classes_for(principal: Principal) -> list[str]:
    return at_most(ROLE_CLEARANCE[principal.role])


def trace_id_hex() -> str:
    context = trace.get_current_span().get_span_context()
    return f"{context.trace_id:032x}" if context.trace_id else uuid4().hex


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def create_app(
    settings: Settings | None = None, embedder: Embedder | None = None, *, reranker=None, reranker_given: bool = False
) -> FastAPI:
    """Build the app. Tests inject embedder and reranker; production reads them from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configured = settings or Settings.from_env()
        engine = create_engine_for(configured.database_url)
        active_embedder = embedder or build_embedder(configured)
        active_reranker = reranker if reranker_given else build_reranker(configured)
        documents = DocumentStore(engine, embedding_model=active_embedder.name)
        app.state.settings = configured
        app.state.engine = engine
        app.state.embedder = active_embedder
        app.state.reranker = active_reranker
        app.state.documents = documents
        app.state.idempotency = IdempotencyStore(engine)
        app.state.evidence = EvidenceStore(engine)
        app.state.ingest = IngestService(
            store=documents,
            embedder=active_embedder,
            max_bytes=configured.max_document_bytes,
            chunk_max_chars=configured.chunk_max_chars,
            chunk_overlap_chars=configured.chunk_overlap_chars,
        )
        app.state.search = HybridSearch(
            dense=DenseRetriever(engine, active_embedder),
            sparse=SparseRetriever(engine),
            reranker=active_reranker,
            rrf_k=configured.rrf_k,
            rerank_timeout_seconds=configured.rerank_timeout_seconds,
        )
        app.state.inflight_searches = 0
        tracing = configure_tracing()
        try:
            await initialize_schema(engine)
            yield
        finally:
            await engine.dispose()
            if hasattr(active_embedder, "aclose"):
                await active_embedder.aclose()
            if active_reranker is not None and hasattr(active_reranker, "aclose"):
                await active_reranker.aclose()
            if tracing:
                tracing.shutdown()

    app = FastAPI(
        title="P12 | Hybrid Retrieval and Reranking",
        version=CONTRACT_VERSION,
        description=(
            "Dense (pgvector HNSW cosine) and sparse (PostgreSQL tsvector) retrieval run in parallel "
            "under one deadline, are fused with reciprocal rank fusion, then reranked. A rerank that "
            "fails validation or times out returns fusion order and is marked degraded. Every request "
            "requires X-API-Key; tenant and caller must match the credential, and clearance limits every "
            "read. Search writes a retrievable run record and an audit event; the query text is not kept. "
            "POST endpoints accept Idempotency-Key. Errors use one shape with a stable code."
        ),
        lifespan=lifespan,
        responses={code: {"model": ErrorResponse} for code in (401, 403, 404, 409, 413, 422, 429, 502, 503, 504)},
        swagger_ui_parameters={"persistAuthorization": False},
    )

    @app.middleware("http")
    async def correlation(request: Request, call_next):
        request.state.request_id = str(uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    def error_response(request: Request, status: int, code: str, message: str):
        return JSONResponse(
            status_code=status,
            content={
                "error": {"code": code, "message": message},
                "request_id": getattr(request.state, "request_id", str(uuid4())),
            },
        )

    @app.exception_handler(DomainError)
    async def domain_error(request: Request, exc: DomainError):
        logger.warning("request_rejected code=%s request_id=%s", exc.code, request.state.request_id)
        return error_response(request, exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Never echo request values: they can contain personal data or query text.
        fields = ", ".join(".".join(map(str, error["loc"])) for error in exc.errors())
        logger.warning("validation_rejected request_id=%s", request.state.request_id)
        return error_response(request, 422, "VALIDATION_FAILED", f"Invalid fields: {fields}")

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        logger.error("request_failed type=%s request_id=%s", type(exc).__name__, request.state.request_id)
        return error_response(request, 500, "INTERNAL_FAILURE", "See server logs using request_id")

    @app.get("/health/live", tags=["Operations"], summary="Process liveness")
    async def live() -> dict[str, str]:
        return {"status": "alive", "contract_version": CONTRACT_VERSION}

    @app.get("/health/ready", tags=["Operations"], summary="Database and pgvector readiness")
    async def ready(request: Request) -> dict[str, str]:
        try:
            if not await vector_extension_ready(request.app.state.engine):
                raise DomainError(503, "VECTOR_EXTENSION_MISSING", "pgvector extension is not installed")
        except (SQLAlchemyError, OSError, TimeoutError) as exc:
            logger.error("readiness_failed type=%s", type(exc).__name__)
            raise DomainError(503, "DATABASE_UNAVAILABLE", "Database is not ready") from exc
        return {"status": "ready"}

    @app.get(
        "/api/v1/session",
        tags=["Session"],
        summary="Authenticated identity, clearance, models and policy version",
    )
    async def session(request: Request, principal: Identity) -> dict:
        state = request.app.state
        return {
            **principal.model_dump(),
            "clearance": ROLE_CLEARANCE[principal.role].value,
            "contract_version": CONTRACT_VERSION,
            "policy_version": state.settings.policy_version,
            "provider": state.settings.provider,
            "embedding_model": state.embedder.name,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "reranker": state.reranker.name if state.reranker is not None else "none",
        }

    @app.get("/metrics", tags=["Operations"], summary="Steward-only Prometheus metrics")
    async def metrics(principal: Identity) -> Response:
        if principal.role != "steward":
            raise DomainError(403, "STEWARD_REQUIRED", "Metrics require a steward identity")
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.get("/api/v1/code/{module}", tags=["Learning"], summary="Allowlisted source for Code Explained")
    async def code(module: str, principal: Identity) -> dict[str, str]:
        relative = CODE_MODULES.get(module)
        if relative is None:
            raise DomainError(404, "MODULE_NOT_ALLOWED", "Module is not on the learning allowlist")
        return {
            "module": module,
            "path": f"backend/app/{relative}",
            "source": (APP_ROOT / relative).read_text(encoding="utf-8"),
        }

    @app.get(
        "/api/v1/fixtures/corpus",
        tags=["Learning"],
        summary="Versioned sample corpus for replayable demos and evaluation",
    )
    async def fixture_corpus(principal: Identity) -> dict:
        return load_fixture("corpus.json")

    @app.get(
        "/api/v1/evaluation",
        tags=["Learning"],
        summary="Latest recorded offline evaluation (recall@3 and MRR per retrieval mode)",
    )
    async def evaluation(principal: Identity) -> dict:
        path = FIXTURES / "eval_results.json"
        if not path.exists():
            raise DomainError(404, "EVALUATION_NOT_RUN", "Run app.eval_harness to record results")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post(
        "/api/v1/documents",
        response_model=IngestResponse,
        status_code=201,
        tags=["Documents"],
        summary="Ingest one text document: load, normalize, chunk, embed, store",
        response_description="201 created, 200 unchanged (identical content), or 202 unknown_outcome.",
        responses={
            200: {"model": IngestResponse, "description": "Unchanged: identical content already stored"},
            202: {"model": IngestResponse, "description": "Unknown outcome: retry with the same Idempotency-Key"},
        },
    )
    async def ingest(
        body: IngestRequest,
        request: Request,
        response: Response,
        principal: Identity,
        idempotency_key: OptionalIdempotencyKey = None,
    ) -> IngestResponse:
        check_identity(body.tenant_id, body.caller_id, principal)
        require_writer(principal)
        if not within_clearance(body.classification, ROLE_CLEARANCE[principal.role]):
            raise DomainError(
                403, "CLASSIFICATION_NOT_PERMITTED", f"Role {principal.role} cannot ingest {body.classification.value}"
            )
        state = request.app.state
        request_id = body.request_id or request.state.request_id
        digest = fingerprint(
            {
                "tenant": body.tenant_id,
                "filename": body.filename,
                "classification": body.classification.value,
                "text": hashlib.sha256(body.text.encode("utf-8")).hexdigest(),
            }
        )
        idem = state.idempotency
        if idempotency_key:
            mode, stored = await idem.begin(principal.tenant_id, idempotency_key, "ingest", digest)
            if mode == "replay":
                idempotent_replays_total.labels(operation="ingest").inc()
                response.status_code = 200
                return IngestResponse(**stored)
        try:
            deadline = min(body.deadline_ms / 1000, state.settings.ingest_deadline_seconds)
            try:
                outcome = await state.ingest.run(
                    tenant_id=principal.tenant_id,
                    caller_id=principal.caller_id,
                    filename=body.filename,
                    text=body.text,
                    classification=body.classification,
                    deadline_seconds=deadline,
                )
            except IngestTimeout as exc:
                raise DomainError(
                    504, "DEPENDENCY_TIMEOUT", "Ingestion exceeded its deadline during embedding"
                ) from exc
            payload = IngestResponse(
                status=outcome.status,
                error_code=outcome.error_code,
                document_id=outcome.document_id,
                filename=outcome.filename,
                classification=outcome.classification,
                content_hash=outcome.content_hash,
                chunk_count=outcome.chunk_count,
                stages=outcome.stages,
                policy_version=state.settings.policy_version,
                request_id=request_id,
            )
            await state.evidence.record_event(
                tenant_id=principal.tenant_id,
                caller_id=principal.caller_id,
                role=principal.role,
                action="ingest",
                resource=f"document:{outcome.document_id or 'pending'}",
                policy_version=state.settings.policy_version,
                outcome=outcome.status,
                request_id=request_id,
                detail={"chunk_count": outcome.chunk_count, "classification": outcome.classification.value},
            )
            ingestions_total.labels(outcome=outcome.status).inc()
            response.status_code = {"created": 201, "unchanged": 200}.get(outcome.status, 202)
            if idempotency_key:
                await idem.finish(
                    principal.tenant_id,
                    idempotency_key,
                    "unknown_outcome" if outcome.status == "unknown_outcome" else "completed",
                    payload.model_dump(mode="json"),
                )
            return payload
        except BaseException:
            if idempotency_key:
                await idem.release(principal.tenant_id, idempotency_key)
            raise

    @app.get(
        "/api/v1/documents",
        response_model=list[DocumentSummary],
        tags=["Documents"],
        summary="Ingested documents within the caller's clearance",
    )
    async def list_documents(request: Request, principal: Identity):
        rows = await request.app.state.documents.list_documents(principal.tenant_id, classes_for(principal))
        return [DocumentSummary(**{**row, "classification": Classification(row["classification"])}) for row in rows]

    @app.get(
        "/api/v1/documents/{document_id}",
        response_model=DocumentDetail,
        tags=["Documents"],
        summary="Document metadata and chunk previews",
    )
    async def get_document(document_id: str, request: Request, principal: Identity):
        row = await request.app.state.documents.get_document(principal.tenant_id, document_id, classes_for(principal))
        if row is None:
            raise DomainError(404, "DOCUMENT_NOT_FOUND", "No readable document with that ID")
        chunks = [
            ChunkPreview(chunk_index=c["chunk_index"], char_count=c["char_count"], preview=preview(c["content"]))
            for c in row["chunks"]
        ]
        return DocumentDetail(**{**row, "classification": Classification(row["classification"]), "chunks": chunks})

    @app.delete(
        "/api/v1/documents/{document_id}",
        status_code=204,
        tags=["Documents"],
        summary="Delete a document and its chunks (retention and deletion control)",
    )
    async def delete_document(document_id: str, request: Request, principal: Identity):
        require_writer(principal)
        state = request.app.state
        deleted = await state.documents.delete_document(principal.tenant_id, document_id, classes_for(principal))
        if not deleted:
            raise DomainError(404, "DOCUMENT_NOT_FOUND", "No deletable document with that ID")
        await state.evidence.record_event(
            tenant_id=principal.tenant_id,
            caller_id=principal.caller_id,
            role=principal.role,
            action="delete",
            resource=f"document:{document_id}",
            policy_version=state.settings.policy_version,
            outcome="deleted",
            request_id=request.state.request_id,
        )
        return Response(status_code=204)

    @app.post(
        "/api/v1/search",
        response_model=SearchResponse,
        tags=["Retrieval"],
        summary="Hybrid search: dense + sparse, reciprocal rank fusion, then reranking",
        responses={
            200: {"description": "ok, or degraded with a reranker error_code and fusion-order hits"},
            504: {"model": ErrorResponse, "description": "Retrieval exceeded the deadline"},
        },
    )
    async def search(
        body: SearchRequest,
        request: Request,
        response: Response,
        principal: Identity,
        idempotency_key: OptionalIdempotencyKey = None,
    ) -> SearchResponse:
        check_identity(body.tenant_id, body.caller_id, principal)
        state = request.app.state
        settings = state.settings
        request_id = body.request_id or request.state.request_id
        digest = fingerprint(body.model_dump(exclude={"request_id"}, mode="json"))
        idem = state.idempotency
        if idempotency_key:
            mode, stored = await idem.begin(principal.tenant_id, idempotency_key, "search", digest)
            if mode == "replay":
                idempotent_replays_total.labels(operation="search").inc()
                return SearchResponse(**stored)
        try:
            if state.inflight_searches >= settings.max_concurrent_searches:
                raise DomainError(429, "CAPACITY_EXHAUSTED", "Search capacity is full; retry later")
            state.inflight_searches += 1
            deadline = min(body.deadline_ms / 1000, settings.search_deadline_seconds)
            try:
                with trace.get_tracer("p12-hybrid-retrieval").start_as_current_span("search.request"):
                    outcome = await state.search.run(
                        tenant_id=principal.tenant_id,
                        classes=classes_for(principal),
                        query=body.query,
                        mode=body.mode,
                        top_k=body.top_k,
                        candidate_k=body.candidate_k,
                        rerank=body.rerank,
                        deadline_seconds=deadline,
                    )
            except SearchTimeout as exc:
                await _record_run(state, principal, body, request_id, "timed_out", "DEPENDENCY_TIMEOUT", [], [])
                raise DomainError(
                    504, "DEPENDENCY_TIMEOUT", f"Search exceeded its deadline during {exc.stage}"
                ) from exc
            except (SQLAlchemyError, OSError) as exc:
                raise DomainError(503, "DEPENDENCY_UNAVAILABLE", "Search store is unavailable") from exc
            finally:
                state.inflight_searches -= 1

            hits = [
                SearchHit(
                    chunk_ref=ranked.fused.key,
                    document_id=ranked.fused.candidate.document_id,
                    filename=ranked.fused.candidate.filename,
                    chunk_index=ranked.fused.candidate.chunk_index,
                    classification=Classification(ranked.fused.candidate.classification),
                    preview=preview(ranked.fused.candidate.content),
                    dense_rank=ranked.fused.ranks.get("dense"),
                    dense_score=_round(ranked.fused.scores.get("dense")),
                    sparse_rank=ranked.fused.ranks.get("sparse"),
                    sparse_score=_round(ranked.fused.scores.get("sparse"), 6),
                    rrf_score=round(ranked.fused.rrf_score, 6),
                    rerank_score=_round(ranked.rerank_score),
                    final_score=round(ranked.final_score, 6),
                )
                for ranked in outcome.hits
            ]
            stage_views = [StageView(**s.model_dump()) for s in outcome.stages]
            run_id = await _record_run(
                state,
                principal,
                body,
                request_id,
                outcome.status,
                outcome.error_code,
                [s.model_dump() for s in stage_views],
                [h.model_dump(mode="json") for h in hits],
                reranker=outcome.reranker,
            )
            payload = SearchResponse(
                run_id=run_id,
                request_id=request_id,
                status=outcome.status,
                error_code=outcome.error_code,
                mode=body.mode,
                reranker=outcome.reranker,
                clearance=ROLE_CLEARANCE[principal.role],
                policy_version=settings.policy_version,
                stages=stage_views,
                hits=hits,
                evidence_reference=f"/api/v1/search-runs/{run_id}",
            )
            searches_total.labels(status=outcome.status, mode=body.mode).inc()
            if idempotency_key:
                await idem.finish(principal.tenant_id, idempotency_key, "completed", payload.model_dump(mode="json"))
            return payload
        except BaseException:
            if idempotency_key:
                await idem.release(principal.tenant_id, idempotency_key)
            raise

    @app.get(
        "/api/v1/search-runs/{run_id}",
        response_model=SearchRunView,
        tags=["Retrieval"],
        summary="Evidence for one search: stage timings, candidate ranks and scores",
    )
    async def get_search_run(run_id: str, request: Request, principal: Identity):
        row = await request.app.state.evidence.get_search_run(principal.tenant_id, principal.caller_id, run_id)
        if row is None:
            raise DomainError(404, "SEARCH_RUN_NOT_FOUND", "No search run with that ID for this caller")
        stages = row["stages"] if isinstance(row["stages"], list) else json.loads(row["stages"])
        hits = row["hits"] if isinstance(row["hits"], list) else json.loads(row["hits"])
        return SearchRunView(
            run_id=row["id"],
            status=row["status"],
            error_code=row["error_code"],
            mode=row["mode"],
            reranker=row["reranker"],
            query_hash=row["query_hash"],
            top_k=row["top_k"],
            candidate_k=row["candidate_k"],
            clearance=Classification(row["clearance"]),
            policy_version=row["policy_version"],
            trace_id=row["trace_id"],
            created_at=row["created_at"],
            stages=[StageView(**s) for s in stages],
            hits=[SearchHit(**h) for h in hits],
        )

    return app


def _round(value: float | None, places: int = 4) -> float | None:
    return None if value is None else round(float(value), places)


async def _record_run(state, principal, body, request_id, status, error_code, stages, hits, reranker="none") -> str:
    """Persist evidence before a result is returned. If this write fails, the request fails (fail closed)."""
    try:
        run_id = await state.evidence.save_search_run(
            {
                "tenant_id": principal.tenant_id,
                "caller_id": principal.caller_id,
                "status": status,
                "error": error_code,
                "mode": body.mode,
                "reranker": reranker,
                "qhash": hashlib.sha256(body.query.encode("utf-8")).hexdigest(),
                "top_k": body.top_k,
                "candidate_k": body.candidate_k,
                "clearance": ROLE_CLEARANCE[principal.role].value,
                "policy": state.settings.policy_version,
                "trace": trace_id_hex(),
                "request": request_id,
                "stages": stages,
                "hits": hits,
            }
        )
        await state.evidence.record_event(
            tenant_id=principal.tenant_id,
            caller_id=principal.caller_id,
            role=principal.role,
            action="search",
            resource=f"search_run:{run_id}",
            policy_version=state.settings.policy_version,
            outcome=status,
            request_id=request_id,
            detail={"mode": body.mode, "hits": len(hits), "error_code": error_code},
        )
    except (SQLAlchemyError, OSError) as exc:
        raise DomainError(503, "AUDIT_UNAVAILABLE", "Evidence could not be recorded; no result returned") from exc
    return run_id


app = create_app()
