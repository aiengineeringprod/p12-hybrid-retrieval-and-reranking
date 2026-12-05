# P12 / Hybrid Retrieval and Reranking

A standalone learning project. Dense retrieval (pgvector, HNSW cosine) and sparse
retrieval (PostgreSQL full-text, tsvector with GIN) run in parallel under one
deadline. Reciprocal rank fusion combines their ranks, a reranker orders the
candidate pool, and every stage is recorded as evidence. Python 3.11 / FastAPI,
React 19 / TypeScript, PostgreSQL 16 with pgvector. Fixture models are the default:
no network, no paid calls.

**Status:** backend tests (137) and frontend tests (14) pass natively, the type
check and production build pass, and the browser flow passes with seven
screenshots. **Docker Compose was not run.** The Docker Desktop engine did not
respond in this session, so the path below is written but unverified here. Live
Azure was not called. See [verification](docs/verification.md) for exact evidence.

## Run with Docker Compose

Docker Desktop or Docker Engine with Compose v2 is required. From this directory:

```sh
# Generate local-only configuration. Never commit .env; do not overwrite an existing one.
umask 077
test ! -e .env && printf 'P12_API_KEY=%s\nPOSTGRES_PASSWORD=%s\nMODEL_PROVIDER=fixture\nRERANKER_PROVIDER=fixture\n' \
  "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > .env

docker compose up --build -d
docker compose ps
curl --fail http://127.0.0.1:5212/health/ready
```

Open **http://127.0.0.1:5212**, paste `P12_API_KEY` from `.env`, then choose
**Corpus → Load fixture corpus** and try **Hybrid Search**.

- **UI:** http://127.0.0.1:5212
- **Swagger:** the UI's API Explorer embeds it; the API itself is internal to Compose.
- **Traces:** http://127.0.0.1:16712 (Jaeger, service `p12-hybrid-retrieval`)
- **Stop:** `docker compose stop`. Data persists in the `postgres-data` volume.

Only the UI and the trace viewer publish loopback ports. The API and PostgreSQL stay
internal to Compose.

Tests inside containers: `docker compose --profile test run --rm tests` (backend)
and `docker compose --profile test run --rm ui-tests` (frontend).

## Screenshots

| Corpus | Hybrid Search |
|---|---|
| [![Corpus with eight fixture documents](docs/screenshots/corpus.png)](docs/screenshots/corpus.png) | [![Hybrid search with lanes and scores](docs/screenshots/hybrid-search.png)](docs/screenshots/hybrid-search.png) |
| Evaluation | Knowledge Base |
| [![Recorded recall and MRR per mode](docs/screenshots/evaluation.png)](docs/screenshots/evaluation.png) | [![About this project](docs/screenshots/knowledge-base.png)](docs/screenshots/knowledge-base.png) |
| API Explorer | Check My Understanding |
| [![API Explorer with Swagger](docs/screenshots/api-explorer.png)](docs/screenshots/api-explorer.png) | [![Quiz tracks](docs/screenshots/understanding.png)](docs/screenshots/understanding.png) |

Mobile layout: [docs/screenshots/mobile.png](docs/screenshots/mobile.png). All
screenshots were captured by the Playwright test against the running application
with fixture models.

## Architecture in one picture

```
 query ──► authenticate (X-API-Key) ──► budget (deadline, candidate_k, capacity)
              │
              ├─► dense:  embed query ─► pgvector HNSW cosine  (tenant + clearance in SQL)
              ├─► sparse: to_tsquery(OR of terms) ─► GIN ts_rank_cd (tenant + clearance in SQL)
              │      (run concurrently under one deadline)
              ▼
         fusion: reciprocal rank fusion, sum of 1 / (60 + rank)
              ▼
         rerank: reranker proposes scores ─► validated (exactly the candidates sent, each in [0, 1])
              │     invalid, late or unreachable ─► fusion order, status "degraded", error_code
              ▼
         evidence: run record (stage timings, ranks, scores; query stored as hash) + audit event
              ▼
         response: hits with dense rank/score, sparse rank/score, RRF, rerank, final
```

Details, data model and budgets: [docs/architecture.md](docs/architecture.md).

## Local run without Docker

Use a virtual environment **outside** any path that contains a colon (Python venvs
refuse such paths on macOS). Requires PostgreSQL 16+ with the `vector` extension.

```sh
# Backend
cd backend
python3 -m venv /path/without/colon/venv && /path/without/colon/venv/bin/pip install -e '.[test]'
export DATABASE_URL='postgresql+asyncpg://p12:CHANGE_ME@127.0.0.1:5432/p12'
export AUTH_KEYS='{"REPLACE_WITH_32_PLUS_RANDOM_CHARS":{"tenant_id":"learning-lab","caller_id":"local-engineer","role":"steward"}}'
/path/without/colon/venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8212

# Frontend (second terminal)
cd frontend && npm ci
P12_API_UPSTREAM=http://127.0.0.1:8212 node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5212
```

Environment variables that matter: `MODEL_PROVIDER` (`fixture` or `azure`),
`RERANKER_PROVIDER` (`fixture`, `azure-llm`, `none`), `SEARCH_DEADLINE_SECONDS`,
`RERANK_TIMEOUT_SECONDS`, and the `AZURE_OPENAI_*` set. `.env.example` lists all of them.

## Tests and evaluation

```sh
# Backend: unit, contract, integration (pgvector, full-text) and API tests.
# TEST_DATABASE_URL must name an isolated database whose name starts with p12_test.
cd backend && TEST_DATABASE_URL='postgresql+asyncpg://p12:CHANGE_ME@127.0.0.1:5432/p12_test' pytest -q

# Offline evaluation: recall@3 and MRR@10 per mode on the fixture corpus.
DATABASE_URL='postgresql+asyncpg://p12:CHANGE_ME@127.0.0.1:5432/p12' python -m app.eval_harness --write

# Frontend: type check, unit tests, production build, browser flow.
cd frontend && node node_modules/typescript/bin/tsc --noEmit
node node_modules/vitest/vitest.mjs run          # run from a colon-free copy if the path has a colon
node node_modules/vite/bin/vite.js build
P12_API_KEY=... node node_modules/@playwright/test/cli.js test
```

Recorded evaluation (fixture data, 8 documents, 12 queries): see
[docs/evaluation.md](docs/evaluation.md). On this small set, dense-only had the best
recall@3, and hybrid improved MRR over sparse-only without improving recall.

## API

- OpenAPI: `/openapi.json`; Swagger: `/docs`; committed copy: [api/openapi.json](api/openapi.json).
- Contract version `1.0.0` appears in every body and in `info.version`.
- Main routes: `POST /api/v1/documents` (ingest), `GET|DELETE /api/v1/documents/{id}`,
  `POST /api/v1/search`, `GET /api/v1/search-runs/{run_id}`, `GET /api/v1/evaluation`,
  `GET /api/v1/fixtures/corpus`, `GET /metrics` (steward).
- Errors: `{"error": {"code", "message"}, "request_id"}`. Codes are listed in the API Explorer.
- `POST` endpoints accept `Idempotency-Key`. A replayed key returns the stored result;
  a reused key for a different request returns 409.

## Security

- **Authentication:** `X-API-Key` maps to tenant, caller and role. Keys are compared in
  constant time. Only `.env.example` is committed; `.env` is git-ignored.
- **Tenant and caller:** taken from the credential. A body claim that differs is refused
  with `IDENTITY_MISMATCH`. Model output never selects a tenant.
- **Clearance:** readers see `public` and `internal`, contributors `confidential`, stewards
  `restricted`. The filter is in the SQL of both retrievers, so hidden rows are never ranked.
- **Untrusted content:** documents, queries and reranker output are data. Reranker output
  must score exactly the candidates sent; anything else is discarded and reported.
- **Minimisation:** search runs store a SHA-256 of the query, not its text. Audit events
  carry identifiers and counts only.
- **Egress:** Azure endpoints must be `https` (or loopback for tests). Anything else
  fails at startup.
- **Threat model:** [docs/threat-model.md](docs/threat-model.md). Residual risks are listed there.

## Troubleshooting

| Symptom | Cause and action |
|---|---|
| `401 AUTHENTICATION_REQUIRED` | The key is missing or wrong. Check `.env` and paste `P12_API_KEY` exactly. |
| `403 ROLE_REQUIRED` | The key is a reader. Use a contributor or steward key to ingest or delete. |
| `403 IDENTITY_MISMATCH` | The body `tenant_id` or `caller_id` differs from the key. Remove the override. |
| `200` with `status: "degraded"` | The reranker timed out, was rejected or was unreachable. Results are in fusion order; read `error_code`. Raise `RERANK_TIMEOUT_SECONDS` if the timeout is expected. |
| `504 DEPENDENCY_TIMEOUT` on search | Retrieval exceeded the deadline. Check the database and the embedding deployment; raise `SEARCH_DEADLINE_SECONDS` only with a reason. |
| `202 UNKNOWN_REMOTE_OUTCOME` | The commit result was lost. Re-send the **same** content with the **same** `Idempotency-Key`; the retry reconciles. |
| `429 CAPACITY_EXHAUSTED` | Too many searches are in flight. Retry with backoff. |
| `503 VECTOR_EXTENSION_MISSING` on `/health/ready` | The database has no `vector` extension. Run `CREATE EXTENSION IF NOT EXISTS vector;` as a superuser. |
| Vitest finds no tests | The repository path contains a colon. Run the frontend tests from a copy in a path without `:`. |
| `ValueError: Azure endpoint must be an https URL` at startup | `AZURE_OPENAI_ENDPOINT` is not `https`. Fix the endpoint; plain HTTP is refused by design. |

## Limitations and deferred controls

- The fixture embedder and fixture reranker are deterministic teaching stand-ins with a
  hand-written synonym table. They are **not** semantic models, and their results should not
  be read as Azure results.
- Live Azure embeddings and the LLM reranker were **not** called. Their retry and parsing
  behaviour is tested with a mocked transport only.
- No cancellation endpoint: requests are bounded by deadlines, not cancelled by the caller.
- No PII redaction stage (the P11 pattern), no document upload, no ACL sync, no approximate-search recall measurement under filters.
- Latency percentiles (p50/p95/p99), throughput and load tests were **not** run.
- One replica; no rate limiting beyond the in-flight search limit.

Full list: [docs/verification.md](docs/verification.md#not-verified).

<!-- COMPOSE_CI:START -->
## Portable Compose CI

The [Compose CI workflow](.github/workflows/compose-ci.yml) runs on pull requests,
pushes to `main`/`master`, and manual dispatch. It builds images, executes backend
and frontend tests, starts a fresh fixture stack, and checks readiness, OpenAPI
and Swagger through the UI proxy.
Browser scenarios are not part of this project's baseline CI gate.

Run the same checks from this project directory:

```bash
python3 .github/scripts/compose_ci.py --project-id p12
```

CI generates temporary credentials from `.env.example`; it does not read or
overwrite your `.env`. It removes only its own temporary Compose stack and volumes.
Safe summaries, redacted logs and available browser screenshots are written to
`ci-artifacts/` (git-ignored). No Azure credentials or paid model calls are required.

Workflow presence/configuration validation is not a hosted CI success claim,
live Azure verification or production certification.
<!-- COMPOSE_CI:END -->
