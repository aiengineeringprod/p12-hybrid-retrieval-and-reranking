# Azure deployment (not executed)

`main.bicep` deploys the API and UI images to an **existing** Container Apps environment and grants
the API's user-assigned identity AcrPull and Cognitive Services OpenAI User. It is a template only.
No subscription was touched, and the template was **not compiled** in this workspace because the Azure
CLI and Bicep tooling are not installed here.

## Prerequisites (operator-owned)

- A resource group, a VNet-integrated Container Apps environment with private connectivity to PostgreSQL,
  and an Azure Container Registry.
- Azure Database for PostgreSQL Flexible Server 16 with a dedicated application database and `vector`
  enabled: `CREATE EXTENSION IF NOT EXISTS vector;`. `pg_trgm` is not needed; full-text search uses the
  built-in `english` configuration.
- An Azure OpenAI account with an **embedding** deployment (for example `text-embedding-3-small`). The API
  requests 384 dimensions to match `vector(384)`. A different dimension needs a schema migration.
- Optionally, a **chat** deployment for `RERANKER_PROVIDER=azure-llm`. The default is the fixture reranker.
- Rights to create role assignments. Database credentials stay in Container Apps secrets; inference uses
  managed identity.

## Parameters to supply

`openAiDeployment` (embedding), `openAiChatDeployment` (optional), `rerankerProvider` (`fixture` by default),
the registry and images, `databaseUrl` and `authKeys` as secrets. Do not commit values.

## Smoke checks after deployment

1. `GET https://<api-fqdn>/health/ready` returns `ready`.
2. `GET /api/v1/session` with a key reports `provider: azure` and `embedding_dimension: 384`.
3. Ingest one document, then search. Confirm `embedding_model` in the response is the Azure deployment.
4. Confirm `GET /api/v1/search-runs/{run_id}` returns stage timings.

Live Azure calls were not made while building this project.
