# Verification evidence

## Current isolated fixture Compose release

The 2026-12-06 working-tree campaign passed **137 backend, 15 frontend and 1
browser test**, with zero skipped tests. Images, readiness, 11-path OpenAPI,
Swagger and owned-stack cleanup passed. The browser loaded all eight fixture
documents, checked dense/sparse/fusion/rerank lanes, sparse-only degradation,
stored evidence, duplicate ingestion, evaluation, learning/API pages, seven-answer
grading in each of four tracks and phone overflow. Seven current README-linked
captures are persisted.

The menu/icon crash is fixed with one typed label/icon configuration and a
component regression test.
[Final report and redacted sibling logs](../../../quality/ci-checks/p12-browser-release/results.json).
Source SHA-256: `4afed0bd9d628ff3bc529a43254c680f7b5d0df68ecd97ac190b2a8634625f06`.
Owned namespace: `ci-p12-5eaaa22d3b47`.
Repeat using the README's portable Compose CI command. Credentials are temporary
and example-based; the real `.env` and existing databases/volumes were not changed.
Live Azure, hosted CI, clean-checkout reproduction, collector query, broader
model-quality/load evaluation and independent acceptance remain unverified.

## Historical native verification

The remaining sections describe the original native run, not this campaign.

Recorded on 2026-12-03 (macOS, Apple Silicon). **Read "Not verified" first.**

## What was run

| Check | How | Result |
|---|---|---|
| Backend tests (unit, contract, pgvector and full-text integration, API, adversarial, evaluation reproducibility) | `pytest -q` in `backend/` with `TEST_DATABASE_URL` set to `p12_test` on native PostgreSQL 18.7 with pgvector 0.8.7. Python 3.14 locally; the image targets 3.11. | **137 passed**, 0 failed, 0 skipped. Counts per file: adversarial 9, api 37, contracts 19, embed/load/chunk 13, eval harness 2, fusion and retrievers 10, pgvector/FTS integration 9, rerank 26, search orchestration 12. |
| Backend lint | `ruff check app tests` and `ruff format` | passed |
| Frontend type check | `node node_modules/typescript/bin/tsc --noEmit` | passed (direct node call; `npx` is avoided) |
| Frontend unit tests | `node node_modules/vitest/vitest.mjs run` from a **colon-free copy** of `frontend/` in the scratchpad, because Vitest finds no suites when the path contains `:` | **14 passed**, 0 failed (pipeline and score logic 11, quiz state 3) |
| Frontend production build | `tsc` then `vite build` in the workspace | passed |
| Browser end-to-end and screenshots | Playwright 1.65 (Chromium), `node node_modules/@playwright/test/cli.js test`, UI on 127.0.0.1:5212 proxied to the native API on 127.0.0.1:8212 | **1 passed**, **7 screenshots** in `docs/screenshots/` |
| OpenAPI export | `GET /openapi.json` from the running API | `api/openapi.json`: version 1.0.0, 11 paths, 13 operations |
| Evaluation | `python -m app.eval_harness --write` | `backend/app/fixtures/eval_results.json` recorded; reproducible in a test |
| Packaging | `pip wheel` of `backend/` | fixture JSON and eval module included |
| Docker engine | `timeout 15 docker info` (once) | **no response**. Per instruction, the engine was not restarted. |

Vite and the API run natively. The API uses `DATABASE_URL` pointed at a native database; the
Vite preview proxies `/api`, `/health`, `/openapi.json` and `/docs` to it through `P12_API_UPSTREAM`.

## Acceptance criteria (PRD section 12)

| Criterion | Evidence | Status |
|---|---|---|
| Setup and execution from a clean checkout with documented commands | README Compose path (written); native commands run in this session with the same environment variables | **Partly verified.** Compose not run. Native run verified; no clean-checkout reproduction. |
| API contracts and configuration are versioned | `CONTRACT_VERSION = 1.0.0` in every response and in `info.version`; `POLICY_VERSION` in responses and evidence; `test_api::test_health_and_session_report_versioned_contract_and_policy`; `test_contracts::test_contract_version_is_declared`; `test_api::test_openapi_documents_every_operation_with_summaries_and_tags` | verified (native) |
| At least 10 positive, negative and boundary tests | 137 backend tests. Boundaries: `test_contracts` (top_k 1/10 and 0/11, candidate_k 4/51, deadline 99/100/5001, purpose 4/5 characters); `test_embed_load_chunk::test_size_limit_boundary_...` (exact limit accepted, +1 rejected); `test_api::test_ingest_boundaries_and_malformed_input_...` (8 cases) | verified (native) |
| Authorization and tenant isolation tests pass | `test_api::test_tenant_isolation_covers_search_documents_reads_and_deletes`; `test_api::test_reader_clearance_hides_confidential_documents_from_list_detail_and_search`; `test_api::test_delete_requires_writer_and_removes_the_document`; `test_api::test_search_evidence_is_retrievable_by_its_caller_only...`; `test_adversarial::test_reader_cannot_escalate_by_writing_or_deleting`; `test_pgvector_fts_integration::test_retrieval_is_scoped_to_tenant_and_to_clearance` | verified (native) |
| Timeout, retry and unknown-outcome behaviour is demonstrated | Timeout: `test_api::test_search_past_the_deadline_returns_504_and_releases_the_key`, `test_api::test_ingest_past_the_embedding_deadline_...`, `test_search_orchestration::test_retrieval_past_the_deadline_...`. Degradation after timeout: `test_api::test_slow_reranker_degrades_to_fusion_order_and_still_answers`. Bounded retry: `test_embed_load_chunk::test_azure_embedder_retries_transient_status_then_succeeds`, `..._bounds_retries_and_reports_unavailable`, `test_rerank::test_azure_reranker_retries_transient_status_once_then_succeeds`. Unknown outcome and reconciliation: `test_api::test_unknown_commit_outcome_is_reported_and_a_retry_reconciles_without_duplicates`. | verified (native, injected slow and failing dependencies) |
| Traces and operational metrics are queryable | `test_api::test_search_emits_spans_for_each_retrieval_and_fusion_stage` (in-process exporter); `test_api::test_metrics_are_steward_only_and_exported`; `GET /api/v1/search-runs/{run_id}` returns stage timings | **Partly verified.** Spans and metrics verified in-process. Jaeger and Prometheus scraping not run (no Compose). |
| README includes architecture, local run, test, security and troubleshooting | `README.md` sections; `docs/architecture.md`; `docs/threat-model.md` | verified by inspection |
| Known limitations and deferred production controls are documented | `README.md` "Limitations and deferred controls"; `docs/evaluation.md`; ADRs 0001 and 0002 | verified by inspection |

## Functional requirements (PRD section 5)

| Requirement | Evidence |
|---|---|
| 1. Validated request with tenant, caller, purpose and correlation | `contracts._Scoped` (extra fields rejected, purpose 5–200 characters, `request_id`); identity checks in `main.py` |
| 2. Execute through explicit, versioned contracts | Pydantic models with `CONTRACT_VERSION`; OpenAPI export |
| 3. Validate model or external proposals before use | `rerankers/base.validate_proposal`, `rerankers/azure_llm.parse_scores`; `test_rerank.py` (26 tests); `test_adversarial.py` |
| 4. Deadlines, budgets, retry limits, cancellation | Deadlines and budgets: see the timeout row above. Retry limits: `test_embed_load_chunk`, `test_rerank`. In-flight cap: `test_api::test_search_capacity_limit_returns_429`. **Cancellation is not implemented.** Requests are bounded by deadlines; there is no cancel endpoint. |
| 5. Persist state for idempotency, recovery and audit | `idempotency_v1`, `search_runs_v1`, `audit_events_v1`; `test_api::test_idempotency_key_replays_the_stored_response...`, `test_a_key_is_released_...`, `test_search_idempotency_key_replays_the_same_run` |
| 6. Structured result with status, evidence and actionable errors | `SearchResponse` (`status`, `error_code`, `stages`, `evidence_reference`); error table in `docs/architecture.md`; `test_api` error-code assertions |
| 7. Health, readiness and operational metrics | `/health/live`, `/health/ready`, `/metrics`; `test_api::test_health_and_session_...`, `test_metrics_are_steward_only...` |
| 8. Deterministic fixtures and replayable scenarios | `app/fixtures/corpus.json` and `queries.json`; fixture corpus loads with deterministic keys; `test_eval_harness.py` |

## Not verified

- **Docker Compose stack.** `docker compose config`, `docker compose up --build -d`, the health check
  on 127.0.0.1:5212, the `tests` and `ui-tests` profiles, the Jaeger container and the nginx proxy were
  **not run**. The Docker engine did not respond to `docker info` within the 15-second timeout.
- **Live Azure OpenAI.** No embedding or chat request was sent. Fixture mode throughout. Azure retry,
  timeout and parsing behaviour is tested with a mocked HTTP transport only.
- **Azure deployment.** `deploy/azure/main.bicep` was not compiled and no image was built or pushed.
- **Performance.** No p50, p95 or p99 latency, no throughput, and no load test. The PRD requires these
  under a declared workload; none was run.
- **Cancellation.** Not implemented (see FR 4).
- **Recall under filters.** HNSW recall with tenant and clearance filters was not measured.
- **Retrieval quality claims.** The offline evaluation is on a fixture of 8 documents and 12 queries with
  fixture models. Results are in `docs/evaluation.md`; they are not benchmark claims.
- **Python 3.11.** Tests ran on Python 3.14 locally, not the image's 3.11.
- **PostgreSQL 16.** Tests ran on PostgreSQL 18.7 natively; the compose image is `pgvector/pgvector:pg16`.
- **Clean-checkout reproduction.** Not performed.
- **Traces in Jaeger and metrics in Prometheus.** Verified in-process only.
- **Security testing.** No penetration test. The threat model is limited to the tests listed above.
- **Accessibility audit.** Not run. The UI respects `prefers-reduced-motion`, but no axe or manual audit was done.
