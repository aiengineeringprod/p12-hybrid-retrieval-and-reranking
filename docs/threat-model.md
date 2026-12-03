# Threat model (STRIDE)

Scope: the HTTP API, the PostgreSQL store, the optional Azure calls, and the UI served by nginx.
Assets: documents and chunks by tenant and classification; search evidence; API keys; the
audit trail.

| Threat | Example in this system | Control | Test |
|---|---|---|---|
| **Spoofing** | Request claims another tenant in the body | Tenant and caller come from the key; mismatch refused | `test_api::test_tenant_isolation_covers_search_documents_reads_and_deletes` |
| **Spoofing** | Key guessing | 32+ character keys (startup check); constant-time comparison | `test_api::test_authentication_is_required_and_wrong_keys_are_refused` |
| **Tampering** | Document text tries to change scores | Documents are data; reranker output is validated against the sent set | `test_adversarial::test_a_model_that_names_a_foreign_passage...` |
| **Tampering** | Filename traversal into storage | Path segments stripped; extension allowlist | `test_embed_load_chunk::test_filename_traversal...` |
| **Tampering** | SQL or tsquery metacharacters in a query | Bound parameters; terms reduced to `[a-z0-9]+` | `test_adversarial::test_sql_and_tsquery_metacharacters...`, `test_fusion_and_retrievers::test_tsquery_neutralises_operator_injection` |
| **Repudiation** | "Who searched what, and what did it return?" | Run record with stages, ranks and scores; audit event per search and ingest | `test_api::test_search_evidence_is_retrievable...` |
| **Information disclosure** | Reader sees confidential text | Clearance filter in both retrievers' SQL; 404 hides existence | `test_api::test_reader_clearance_hides_confidential...`, `test_pgvector_fts_integration::test_retrieval_is_scoped...` |
| **Information disclosure** | Query text retained in evidence | Only SHA-256 of the query is stored | `test_api::test_search_evidence_...stores_no_query_text` |
| **Information disclosure** | Azure endpoint redirected to an attacker | Egress limited to `https` (or loopback in tests) | `test_embed_load_chunk::test_egress_allows_https_and_loopback_only` |
| **Denial of service** | Expensive searches | Candidate and result budgets; deadlines; in-flight cap (429) | `test_api::test_search_capacity_limit_returns_429`, `test_contracts::test_candidate_budget_boundaries...` |
| **Denial of service** | Slow reranker stalls the request | Separate rerank budget; degraded fallback | `test_api::test_slow_reranker_degrades_to_fusion_order...` |
| **Elevation of privilege** | Reader ingests or deletes | Role checks at the enforcement point | `test_api::test_reader_cannot_ingest...`, `test_adversarial::test_reader_cannot_escalate...` |
| **Elevation of privilege** | Body sets role or policy version | `extra="forbid"` on every request model | `test_adversarial::test_unknown_fields_that_try_to_set_roles...` |

## Residual risks

- **Keys in environment variables.** Compromise of the container environment exposes every key.
  Mitigation: Azure managed identity for inference; Compose keys stay in a local `.env`.
- **Fixture embedder is not semantic.** Retrieval quality is not representative of a real model.
- **Prompt injection in the LLM reranker** is mitigated by data framing and output validation,
  not eliminated. A model can still rank a malicious passage highly if its text looks relevant.
- **No rate limiting per caller.** Only the global in-flight cap exists.
- **Per-process limiter.** Multiple replicas each allow up to the cap.
- **Ingestion content is not scanned** for malware or policy violations beyond encoding and size.

## Human intervention

- A steward reviews `unknown_outcome` ingestions (202) that do not reconcile after one retry.
- A steward reviews repeated `RERANK_REJECTED` degradations, which may indicate prompt injection or a model regression.
- Key rotation is a deployment action: update `AUTH_KEYS` and restart.
