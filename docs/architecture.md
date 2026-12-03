# Architecture

## Components

| Component | Where | Responsibility |
|---|---|---|
| API | `backend/app/main.py` | Authentication, identity and clearance checks, budgets, routes, evidence and audit writes |
| Ingestion | `ingestion/` (`load`, `normalize`, `chunk`, `embed`, `store`, `service`) | Validate, normalise, chunk, embed, and store one transaction per document |
| Dense retriever | `retrieval/dense.py` | Embed the query, `ORDER BY embedding <=> query` on the HNSW index |
| Sparse retriever | `retrieval/sparse.py` | `to_tsquery` of OR-combined terms, `ts_rank_cd` over the GIN index |
| Fusion | `retrieval/fusion.py` | Reciprocal rank fusion, pure function, keeps per-retriever ranks and native scores |
| Rerankers | `rerankers/` (`base`, `fixture`, `azure_llm`) | Contract, validation gate, offline fixture scorer, Azure JSON-mode LLM scorer |
| Orchestrator | `search.py` | Runs retrieval under one deadline, fuses, reranks with its own budget, degrades visibly |
| Evidence | `audit.py`, `idempotency.py` | Search runs, audit events, Idempotency-Key states |
| Observability | `telemetry.py` | Spans per stage, Prometheus counters and histograms |
| UI | `frontend/` | Corpus, Hybrid Search with animated lanes, Evaluation, Knowledge Base, quiz |

## Search request flow

1. **Ingress.** `X-API-Key` resolves to a principal. Tenant and caller in the body must match it.
2. **Budget.** The effective deadline is `min(request.deadline_ms, SEARCH_DEADLINE_SECONDS)`.
   `top_k <= candidate_k` is validated. In-flight searches are capped (`CAPACITY_EXHAUSTED` when full).
3. **Retrieval.** Dense and sparse run concurrently. Each returns up to `candidate_k` rows
   filtered by tenant and clearance. A timeout here fails the request with `DEPENDENCY_TIMEOUT`.
4. **Fusion.** RRF with `k = 60` over 1-based ranks. Ties break by filename and chunk index, so output is reproducible.
5. **Rerank.** The top `candidate_k` fused candidates are sent. The budget is
   `min(RERANK_TIMEOUT_SECONDS, time left)`. The output is validated (see ADR 0002).
   Failure yields `status: "degraded"` with `RERANK_TIMEOUT`, `RERANK_REJECTED` or `RERANK_UNAVAILABLE`,
   and fusion-order hits.
6. **Evidence.** The run and an audit event are written **before** the response. If either write fails,
   the caller receives `AUDIT_UNAVAILABLE` and no results (fail closed).
7. **Response.** Hits carry every score that contributed to them.

## Ingest request flow

Load (size, UTF-8, NUL, filename extension, traversal stripped) → normalise (NFC, line endings) →
hash (`sha256` of normalised text; unique per tenant) → if the hash exists, return `unchanged` with no
embedding calls → chunk (paragraph-first, character overlap) → embed under the ingestion deadline →
commit documents and chunks, with tsvector generated in the same transaction.

A lost commit acknowledgement is reported as `unknown_outcome` (HTTP 202). Retrying with the same
Idempotency-Key reconciles: the content hash makes the re-run a no-op if the first commit landed.

## Data model

| Table | Key columns | Notes |
|---|---|---|
| `documents_v1` | `id`, `tenant_id`, `content_hash`, `classification`, `chunk_count` | `UNIQUE (tenant_id, content_hash)` |
| `chunks_v1` | `document_id`, `chunk_index`, `content`, `embedding vector(384)`, `tsv tsvector GENERATED` | HNSW `vector_cosine_ops`; GIN on `tsv`; `UNIQUE (document_id, chunk_index)` |
| `idempotency_v1` | `(tenant_id, idem_key)`, `fingerprint`, `status`, `response` | States: `in_progress`, `completed`, `unknown_outcome` |
| `search_runs_v1` | `id`, `caller_id`, `query_hash`, `stages`, `hits`, `status`, `error_code` | No query text; readable only by its caller in its tenant |
| `audit_events_v1` | `tenant_id`, `caller_id`, `role`, `action`, `resource`, `policy_version`, `outcome` | Identifiers and counts only |

Schema is created at startup by `app/db.py`. `deploy/init.sql` only creates the extension.

## Budgets and timeouts

| Control | Default | Bound in request | Behaviour on expiry |
|---|---|---|---|
| Search deadline | 2.0 s | `deadline_ms` 100–5000 | 504 `DEPENDENCY_TIMEOUT`, key released |
| Rerank timeout | 1.5 s | capped by time left | 200 `degraded`, `RERANK_TIMEOUT` |
| Ingest embedding deadline | 5.0 s | same | 504 `DEPENDENCY_TIMEOUT`, nothing stored |
| Candidates per retriever | 20 | `candidate_k` 5–50 | Also the reranker's pool size |
| Results | 3 | `top_k` 1–10 | Must not exceed `candidate_k` |
| Concurrent searches | 8 | n/a | 429 `CAPACITY_EXHAUSTED` |
| Embedding retries (Azure) | 2 | n/a | Transient statuses only, then 503 |
| Reranker retries (Azure) | 1 | n/a | Transient statuses only, then `RERANK_UNAVAILABLE` |

## Error codes

| HTTP | Codes |
|---|---|
| 401 | `AUTHENTICATION_REQUIRED` |
| 403 | `ROLE_REQUIRED`, `CLASSIFICATION_NOT_PERMITTED`, `IDENTITY_MISMATCH`, `STEWARD_REQUIRED` |
| 404 | `DOCUMENT_NOT_FOUND`, `SEARCH_RUN_NOT_FOUND`, `MODULE_NOT_ALLOWED`, `EVALUATION_NOT_RUN` |
| 409 | `IDEMPOTENCY_CONFLICT`, `IDEMPOTENCY_IN_PROGRESS`, `CLASSIFICATION_CONFLICT` |
| 413 | `DOCUMENT_TOO_LARGE` |
| 422 | `VALIDATION_FAILED`, `UNSUPPORTED_FILE_TYPE`, `FILENAME_INVALID`, `EMPTY_DOCUMENT`, `BINARY_CONTENT_REJECTED` |
| 429 | `CAPACITY_EXHAUSTED` |
| 502 | `EMBEDDING_REJECTED`, `EMBEDDING_CONTRACT_VIOLATION` |
| 503 | `DEPENDENCY_UNAVAILABLE`, `DATABASE_UNAVAILABLE`, `AUDIT_UNAVAILABLE`, `VECTOR_EXTENSION_MISSING` |
| 504 | `DEPENDENCY_TIMEOUT` |
| 202 | `UNKNOWN_REMOTE_OUTCOME` (ingest) |
| 200 | `status: "degraded"` with `RERANK_*` (search) |

## Observability

- Spans: `search.request`, `retrieve.dense`, `retrieve.sparse`, `fuse.rrf`, `rerank`, `ingest.embed`, `ingest.store`.
  Spans carry counts and stage names, never query or document text.
- Metrics (steward `/metrics`): `p12_search_total{status,mode}`, `p12_stage_seconds{stage}`,
  `p12_ingest_total{outcome}`, `p12_rerank_total{outcome}`, `p12_idempotent_replays_total{operation}`.
- Export: OTLP/HTTP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set (Jaeger in Compose).
- Per-request evidence: `GET /api/v1/search-runs/{run_id}`.

## Diagram

See the picture in [README.md](../README.md#architecture-in-one-picture). The UI's
Knowledge Base page renders the same flow as inline SVG with an animated dot.

## Deferred

PII redaction (see P11), cancellation endpoint, upload of binary formats, cross-region
replication, and any multi-replica coordination of the in-flight limiter (it is per process).
