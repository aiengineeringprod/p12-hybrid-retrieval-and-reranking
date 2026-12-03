"""API contract, authorization, tenant isolation, budgets, timeouts, degradation, idempotency and evidence.

Requires TEST_DATABASE_URL pointing at an isolated database named p12_test*.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from support import corpus

from app.config import Settings
from app.contracts import CONTRACT_VERSION, POLICY_VERSION, Principal
from app.ingestion.embed import FixtureEmbedder
from app.ingestion.store import CommitOutcomeUnknown, DocumentStore
from app.main import create_app
from app.rerankers.base import RerankUnavailable

pytestmark = pytest.mark.asyncio

STEWARD = "test-steward-" + "a" * 40
CONTRIB = "test-contrib-" + "b" * 40
READER = "test-reader-" + "c" * 40
OTHER = "test-other-" + "d" * 40
VIEWER2 = "test-viewer2-" + "e" * 40


class SlowEmbedder(FixtureEmbedder):
    def __init__(self, delay: float):
        self.delay = delay

    async def embed(self, texts):
        await asyncio.sleep(self.delay)
        return await super().embed(texts)


class ScriptedReranker:
    name = "scripted-test"

    def __init__(self, behaviour):
        self.behaviour = behaviour

    async def score(self, query, passages):
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        if callable(self.behaviour):
            return await self.behaviour(passages)
        return self.behaviour


@asynccontextmanager
async def running_app(database_url, embedder=None, reranker=None, reranker_given=False, **overrides):
    tenant = f"test-{uuid4()}"
    keys = {
        STEWARD: Principal(tenant_id=tenant, caller_id="engineer", role="steward"),
        CONTRIB: Principal(tenant_id=tenant, caller_id="contrib", role="contributor"),
        READER: Principal(tenant_id=tenant, caller_id="viewer", role="reader"),
        VIEWER2: Principal(tenant_id=tenant, caller_id="viewer2", role="reader"),
        OTHER: Principal(tenant_id=f"other-{tenant}", caller_id="other", role="steward"),
    }
    settings = Settings(database_url, keys, **overrides)
    app = create_app(settings, embedder or FixtureEmbedder(), reranker=reranker, reranker_given=reranker_given)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            yield http, app, tenant


def hdr(key=STEWARD, idem=None):
    result = {"X-API-Key": key}
    if idem:
        result["Idempotency-Key"] = idem
    return result


def body(tenant, text_body="Annual leave accrues 1.5 days per month of service.", **changes):
    return {
        "tenant_id": tenant,
        "caller_id": "engineer" if "engineer" else "",
        "purpose": "Load a test policy",
        "filename": "leave-policy.md",
        "classification": "internal",
        "text": text_body,
        **changes,
    }


def for_key(tenant, key=STEWARD, **changes):
    caller = {STEWARD: "engineer", CONTRIB: "contrib", READER: "viewer", VIEWER2: "viewer2", OTHER: "other"}[key]
    tenant_id = f"other-{tenant}" if key == OTHER else tenant
    return {"tenant_id": tenant_id, "caller_id": caller, "purpose": "Load a test policy", **changes}


def ingest_body(tenant, key=STEWARD, **changes):
    return {
        **for_key(tenant, key),
        "filename": "leave-policy.md",
        "classification": "internal",
        "text": "Annual leave accrues 1.5 days per month of service.",
        **changes,
    }


def search_body(tenant, key=STEWARD, **changes):
    return {**for_key(tenant, key), "query": "How is annual leave accrued?", "top_k": 3, "candidate_k": 10, **changes}


async def load_corpus(http, tenant):
    for document in corpus():
        response = await http.post(
            "/api/v1/documents",
            headers=hdr(),
            json={
                **for_key(tenant),
                "filename": document["filename"],
                "classification": document["classification"],
                "text": document["text"],
            },
        )
        assert response.status_code in (200, 201), response.text


# ---------- health, identity and contract -------------------------------------------------


async def test_health_and_session_report_versioned_contract_and_policy(database_url):
    async with running_app(database_url) as (http, _, tenant):
        assert (await http.get("/health/live")).json()["contract_version"] == CONTRACT_VERSION
        assert (await http.get("/health/ready")).json() == {"status": "ready"}
        session = (await http.get("/api/v1/session", headers=hdr(READER))).json()
        assert session["clearance"] == "internal" and session["policy_version"] == POLICY_VERSION
        assert session["reranker"] == "fixture-coverage-v1" and session["tenant_id"] == tenant


async def test_authentication_is_required_and_wrong_keys_are_refused(database_url):
    async with running_app(database_url) as (http, _, tenant):
        response = await http.post("/api/v1/search", json=search_body(tenant))
        assert response.status_code == 401 and response.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"
        response = await http.post("/api/v1/search", headers=hdr("wrong-" + "x" * 40), json=search_body(tenant))
        assert response.status_code == 401


async def test_error_shape_is_stable_and_carries_request_id(database_url):
    async with running_app(database_url) as (http, _, tenant):
        response = await http.get("/api/v1/documents/not-a-uuid", headers=hdr())
        assert response.status_code == 404
        assert set(response.json()) == {"error", "request_id"}
        assert response.headers["X-Request-ID"] == response.json()["request_id"]


# ---------- ingestion: validation, roles, idempotency ------------------------------------


async def test_ingest_creates_then_reports_identical_content_as_unchanged(database_url):
    async with running_app(database_url) as (http, _, tenant):
        first = await http.post("/api/v1/documents", headers=hdr(), json=ingest_body(tenant))
        assert first.status_code == 201
        created = first.json()
        assert created["status"] == "created" and created["chunk_count"] >= 1
        assert [s["name"] for s in created["stages"]] == ["load", "normalize", "chunk", "embed", "store"]
        second = await http.post("/api/v1/documents", headers=hdr(), json=ingest_body(tenant))
        assert second.status_code == 200 and second.json()["status"] == "unchanged"
        assert second.json()["document_id"] == created["document_id"]


async def test_reader_cannot_ingest_and_contributor_cannot_exceed_clearance(database_url):
    async with running_app(database_url) as (http, _, tenant):
        denied = await http.post("/api/v1/documents", headers=hdr(READER), json=ingest_body(tenant, READER))
        assert denied.status_code == 403 and denied.json()["error"]["code"] == "ROLE_REQUIRED"
        above = await http.post(
            "/api/v1/documents", headers=hdr(CONTRIB), json=ingest_body(tenant, CONTRIB, classification="restricted")
        )
        assert above.status_code == 403 and above.json()["error"]["code"] == "CLASSIFICATION_NOT_PERMITTED"


async def test_body_identity_must_match_the_credential(database_url):
    async with running_app(database_url) as (http, _, tenant):
        response = await http.post("/api/v1/documents", headers=hdr(), json=ingest_body(f"{tenant}-x"))
        assert response.status_code == 403 and response.json()["error"]["code"] == "IDENTITY_MISMATCH"


@pytest.mark.parametrize(
    ("changes", "status", "code"),
    [
        ({"filename": "malware.exe"}, 422, "UNSUPPORTED_FILE_TYPE"),
        ({"filename": "../../etc/passwd"}, 422, "UNSUPPORTED_FILE_TYPE"),
        ({"text": "   \n  "}, 422, "EMPTY_DOCUMENT"),
        ({"text": "ok\x00bad"}, 422, "VALIDATION_FAILED"),
        ({"text": "x" * (256 * 1024 + 1)}, 422, "VALIDATION_FAILED"),
        ({"text": "€" * 90000}, 413, "DOCUMENT_TOO_LARGE"),  # 90k characters but 270k UTF-8 bytes
        ({"purpose": "tiny"}, 422, "VALIDATION_FAILED"),
        ({"unexpected": True}, 422, "VALIDATION_FAILED"),
    ],
)
async def test_ingest_boundaries_and_malformed_input_return_actionable_codes(database_url, changes, status, code):
    async with running_app(database_url) as (http, _, tenant):
        response = await http.post("/api/v1/documents", headers=hdr(), json=ingest_body(tenant, **changes))
        assert response.status_code == status, response.text
        assert response.json()["error"]["code"] == code


async def test_idempotency_key_replays_the_stored_response_and_rejects_changed_payloads(database_url):
    async with running_app(database_url) as (http, _, tenant):
        key = f"ingest-{uuid4().hex[:12]}"
        first = await http.post("/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant))
        replay = await http.post("/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant))
        assert first.status_code == 201 and replay.status_code == 200
        assert replay.json()["document_id"] == first.json()["document_id"]
        changed = await http.post(
            "/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant, text="Different text entirely here.")
        )
        assert changed.status_code == 409 and changed.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


async def test_a_key_is_released_when_the_request_failed_before_any_side_effect(database_url):
    async with running_app(database_url) as (http, _, tenant):
        key = f"release-{uuid4().hex[:12]}"
        failed = await http.post("/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant, text="   "))
        assert failed.status_code == 422
        retry = await http.post("/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant))
        assert retry.status_code == 201


async def test_unknown_commit_outcome_is_reported_and_a_retry_reconciles_without_duplicates(database_url, monkeypatch):
    original = DocumentStore.commit
    calls = {"count": 0}

    async def lost_acknowledgement(self, **kwargs):
        calls["count"] += 1
        await original(self, **kwargs)  # the write really happens...
        if calls["count"] == 1:
            raise CommitOutcomeUnknown("COMMIT result not received")  # ...but the caller never learns it

    monkeypatch.setattr(DocumentStore, "commit", lost_acknowledgement)
    async with running_app(database_url) as (http, app, tenant):
        key = f"unknown-{uuid4().hex[:12]}"
        first = await http.post("/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant))
        assert first.status_code == 202
        assert first.json()["status"] == "unknown_outcome"
        assert first.json()["error_code"] == "UNKNOWN_REMOTE_OUTCOME"
        retry = await http.post("/api/v1/documents", headers=hdr(idem=key), json=ingest_body(tenant))
        assert retry.status_code == 200 and retry.json()["status"] == "unchanged"
        async with app.state.engine.connect() as connection:
            count = await connection.scalar(
                text("SELECT count(*) FROM documents_v1 WHERE tenant_id = :t"), {"t": tenant}
            )
        assert count == 1


async def test_ingest_past_the_embedding_deadline_returns_504_and_stores_nothing(database_url):
    async with running_app(database_url, embedder=SlowEmbedder(1.0), ingest_deadline_seconds=0.1) as (
        http,
        app,
        tenant,
    ):
        response = await http.post("/api/v1/documents", headers=hdr(), json=ingest_body(tenant, deadline_ms=100))
        assert response.status_code == 504 and response.json()["error"]["code"] == "DEPENDENCY_TIMEOUT"
        async with app.state.engine.connect() as connection:
            assert (
                await connection.scalar(text("SELECT count(*) FROM documents_v1 WHERE tenant_id = :t"), {"t": tenant})
                == 0
            )


# ---------- retrieval ----------------------------------------------------------------------


async def test_hybrid_search_returns_per_retriever_ranks_scores_and_evidence(database_url):
    async with running_app(database_url) as (http, _, tenant):
        await load_corpus(http, tenant)
        response = await http.post(
            "/api/v1/search",
            headers=hdr(),
            json=search_body(tenant, query="How many days of annual leave accrue each month?", top_k=3),
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok" and payload["error_code"] is None
        assert [s["name"] for s in payload["stages"]] == ["dense", "sparse", "fusion", "rerank"]
        assert all(s["status"] == "completed" for s in payload["stages"][:3])
        hits = payload["hits"]
        assert hits[0]["filename"] == "leave-policy.md"
        assert hits[0]["dense_rank"] is not None and hits[0]["sparse_rank"] is not None
        assert hits[0]["rerank_score"] is not None and hits[0]["final_score"] == hits[0]["rerank_score"]
        assert [h["final_score"] for h in hits] == sorted((h["final_score"] for h in hits), reverse=True)
        assert payload["evidence_reference"] == f"/api/v1/search-runs/{payload['run_id']}"


async def test_dense_only_and_no_rerank_modes_report_skipped_stages(database_url):
    async with running_app(database_url) as (http, _, tenant):
        await load_corpus(http, tenant)
        dense = (await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant, mode="dense_only"))).json()
        stages = {s["name"]: s["status"] for s in dense["stages"]}
        assert stages["sparse"] == "skipped" and all(h["sparse_rank"] is None for h in dense["hits"])
        plain = (await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant, rerank=False))).json()
        assert plain["reranker"] == "none" and {s["name"]: s["status"] for s in plain["stages"]}["rerank"] == "skipped"
        assert all(h["rerank_score"] is None for h in plain["hits"])


async def test_search_budget_violations_are_422_not_silent_truncation(database_url):
    async with running_app(database_url) as (http, _, tenant):
        response = await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant, top_k=8, candidate_k=5))
        assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_FAILED"


async def test_search_past_the_deadline_returns_504_and_releases_the_key(database_url):
    async with running_app(database_url, embedder=SlowEmbedder(1.0), search_deadline_seconds=0.2) as (http, _, tenant):
        key = f"deadline-{uuid4().hex[:10]}"
        for _ in range(2):  # the second attempt is allowed because the key was released
            response = await http.post(
                "/api/v1/search", headers=hdr(idem=key), json=search_body(tenant, deadline_ms=200)
            )
            assert response.status_code == 504, response.text
            assert response.json()["error"]["code"] == "DEPENDENCY_TIMEOUT"


async def test_slow_reranker_degrades_to_fusion_order_and_still_answers(database_url):
    async def slow(passages):
        await asyncio.sleep(1)
        return {key: 0.5 for key, _ in passages}

    async with running_app(
        database_url, reranker=ScriptedReranker(slow), reranker_given=True, rerank_timeout_seconds=0.05
    ) as (http, _, tenant):
        await load_corpus(http, tenant)
        payload = (await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant))).json()
        assert payload["status"] == "degraded" and payload["error_code"] == "RERANK_TIMEOUT"
        assert payload["hits"] and all(h["rerank_score"] is None for h in payload["hits"])
        assert {s["name"]: s["status"] for s in payload["stages"]}["rerank"] == "degraded"


async def test_rejected_reranker_output_is_never_used_for_ordering(database_url):
    async with running_app(
        database_url, reranker=ScriptedReranker({"not-a-candidate:0": 0.99}), reranker_given=True
    ) as (http, _, tenant):
        await load_corpus(http, tenant)
        payload = (await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant))).json()
        assert payload["status"] == "degraded" and payload["error_code"] == "RERANK_REJECTED"
        assert all(h["rerank_score"] is None for h in payload["hits"])


async def test_unreachable_reranker_is_reported_as_unavailable(database_url):
    async with running_app(database_url, reranker=ScriptedReranker(RerankUnavailable("down")), reranker_given=True) as (
        http,
        _,
        tenant,
    ):
        await load_corpus(http, tenant)
        payload = (await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant))).json()
        assert payload["error_code"] == "RERANK_UNAVAILABLE"


async def test_search_capacity_limit_returns_429(database_url):
    async with running_app(database_url, max_concurrent_searches=0) as (http, _, tenant):
        response = await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant))
        assert response.status_code == 429 and response.json()["error"]["code"] == "CAPACITY_EXHAUSTED"


async def test_search_idempotency_key_replays_the_same_run(database_url):
    async with running_app(database_url) as (http, app, tenant):
        await load_corpus(http, tenant)
        key = f"search-{uuid4().hex[:10]}"
        first = (await http.post("/api/v1/search", headers=hdr(idem=key), json=search_body(tenant))).json()
        replay = (await http.post("/api/v1/search", headers=hdr(idem=key), json=search_body(tenant))).json()
        assert replay["run_id"] == first["run_id"]
        async with app.state.engine.connect() as connection:
            runs = await connection.scalar(
                text("SELECT count(*) FROM search_runs_v1 WHERE tenant_id = :t"), {"t": tenant}
            )
        assert runs == 1


async def test_search_evidence_is_retrievable_by_its_caller_only_and_stores_no_query_text(database_url):
    query = "Which reference code applies to travel claims?"
    async with running_app(database_url) as (http, app, tenant):
        await load_corpus(http, tenant)
        payload = (await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant, query=query))).json()
        run = (await http.get(f"/api/v1/search-runs/{payload['run_id']}", headers=hdr())).json()
        assert run["query_hash"] and run["status"] == "ok" and run["hits"]
        assert [s["name"] for s in run["stages"]][:2] == ["dense", "sparse"]
        other_caller = await http.get(f"/api/v1/search-runs/{payload['run_id']}", headers=hdr(VIEWER2))
        assert other_caller.status_code == 404
        assert (await http.get("/api/v1/search-runs/not-a-uuid", headers=hdr())).status_code == 404
        async with app.state.engine.connect() as connection:
            stored = await connection.execute(text("SELECT stages::text, hits::text FROM search_runs_v1"))
            audit = await connection.execute(text("SELECT detail::text FROM audit_events_v1"))
            everything = " ".join(str(v) for row in [*stored.all(), *audit.all()] for v in row)
        assert "travel claims" not in everything and "reference code" not in everything


# ---------- tenant isolation and clearance ----------------------------------------------------


async def test_tenant_isolation_covers_search_documents_reads_and_deletes(database_url):
    async with running_app(database_url) as (http, _, tenant):
        await load_corpus(http, tenant)
        docs = (await http.get("/api/v1/documents", headers=hdr())).json()
        assert docs
        foreign = (await http.get("/api/v1/documents", headers=hdr(OTHER))).json()
        assert foreign == []
        claim = search_body(tenant, OTHER, tenant_id=tenant)  # foreign credential claiming the victim tenant
        refused = await http.post("/api/v1/search", headers=hdr(OTHER), json=claim)
        assert refused.status_code == 403 and refused.json()["error"]["code"] == "IDENTITY_MISMATCH"
        other_tenant_search = (
            await http.post(
                "/api/v1/search", headers=hdr(OTHER), json=search_body(tenant, OTHER, query="annual leave accrues")
            )
        ).json()  # for_key maps to other-tenant
        assert all(hit["document_id"] not in {d["id"] for d in docs} for hit in other_tenant_search["hits"])
        document_id = docs[0]["id"]
        assert (await http.get(f"/api/v1/documents/{document_id}", headers=hdr(OTHER))).status_code == 404
        assert (await http.delete(f"/api/v1/documents/{document_id}", headers=hdr(OTHER))).status_code == 404


async def test_reader_clearance_hides_confidential_documents_from_list_detail_and_search(database_url):
    async with running_app(database_url) as (http, _, tenant):
        await load_corpus(http, tenant)  # password-policy.md is confidential
        reader_docs = {d["filename"] for d in (await http.get("/api/v1/documents", headers=hdr(READER))).json()}
        steward_docs = {d["filename"] for d in (await http.get("/api/v1/documents", headers=hdr(STEWARD))).json()}
        assert "password-policy.md" not in reader_docs and "password-policy.md" in steward_docs
        confidential = next(
            d
            for d in (await http.get("/api/v1/documents", headers=hdr(STEWARD))).json()
            if d["filename"] == "password-policy.md"
        )
        assert (await http.get(f"/api/v1/documents/{confidential['id']}", headers=hdr(READER))).status_code == 404
        hits = (
            await http.post(
                "/api/v1/search",
                headers=hdr(READER),
                json=search_body(tenant, READER, query="minimum passphrase length"),
            )
        ).json()["hits"]
        assert "password-policy.md" not in {h["filename"] for h in hits}


async def test_delete_requires_writer_and_removes_the_document(database_url):
    async with running_app(database_url) as (http, _, tenant):
        created = (await http.post("/api/v1/documents", headers=hdr(), json=ingest_body(tenant))).json()
        assert (
            await http.delete(f"/api/v1/documents/{created['document_id']}", headers=hdr(READER))
        ).status_code == 403
        assert (
            await http.delete(f"/api/v1/documents/{created['document_id']}", headers=hdr(CONTRIB))
        ).status_code == 204
        assert (await http.get(f"/api/v1/documents/{created['document_id']}", headers=hdr())).status_code == 404


# ---------- operations, learning endpoints and contract surface ---------------------------


async def test_metrics_are_steward_only_and_exported(database_url):
    async with running_app(database_url) as (http, _, tenant):
        await load_corpus(http, tenant)
        await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant))
        assert (await http.get("/metrics", headers=hdr(READER))).status_code == 403
        metrics = await http.get("/metrics", headers=hdr())
        assert metrics.status_code == 200
        assert "p12_search_total" in metrics.text and "p12_stage_seconds" in metrics.text


async def test_search_emits_spans_for_each_retrieval_and_fusion_stage(database_url, spans):
    async with running_app(database_url) as (http, _, tenant):
        await load_corpus(http, tenant)
        spans.clear()
        await http.post("/api/v1/search", headers=hdr(), json=search_body(tenant))
        names = {span.name for span in spans.get_finished_spans()}
        assert {"search.request", "retrieve.dense", "retrieve.sparse", "fuse.rrf", "rerank"} <= names


async def test_openapi_documents_every_operation_with_summaries_and_tags(database_url):
    async with running_app(database_url) as (http, _, _):
        schema = (await http.get("/openapi.json")).json()
        assert schema["info"]["version"] == CONTRACT_VERSION
        for path, methods in schema["paths"].items():
            for method, operation in methods.items():
                assert operation.get("summary"), f"{method} {path} has no summary"
                assert operation.get("tags"), f"{method} {path} has no tags"
        assert "/api/v1/search" in schema["paths"] and "/api/v1/search-runs/{run_id}" in schema["paths"]
        assert schema["components"]["schemas"]["SearchRequest"].get("examples")


async def test_code_explained_reads_only_the_allowlist(database_url):
    async with running_app(database_url) as (http, _, _):
        assert (await http.get("/api/v1/code/config", headers=hdr())).status_code == 404
        assert (await http.get("/api/v1/code/..%2Fconfig", headers=hdr())).status_code == 404
        source = (await http.get("/api/v1/code/search", headers=hdr())).json()["source"]
        assert "class HybridSearch" in source


async def test_evaluation_endpoint_serves_the_recorded_offline_results(database_url):
    async with running_app(database_url) as (http, _, _):
        response = await http.get("/api/v1/evaluation", headers=hdr())
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert set(response.json()["modes"]) == {"dense_only", "sparse_only", "hybrid", "hybrid_rerank"}


async def test_fixture_corpus_endpoint_returns_the_versioned_dataset(database_url):
    async with running_app(database_url) as (http, _, _):
        data = (await http.get("/api/v1/fixtures/corpus", headers=hdr())).json()
        assert data["version"] == "1.0.0" and len(data["documents"]) == 8
        assert json.dumps(data)  # serialisable
