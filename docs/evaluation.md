# Evaluation report

## Procedure (repeatable)

- **Dataset:** `backend/app/fixtures/corpus.json` (version 1.0.0): eight synthetic policy notes,
  four classifications represented, one confidential note.
- **Queries:** `backend/app/fixtures/queries.json` (version 1.0.0): twelve queries, each with one expected
  document. Kinds: `lexical` (shares words with the text), `synonym` (needs a concept mapping such as
  "vacation" → "leave"), `code` (an exact identifier).
- **Modes:** `dense_only`, `sparse_only`, `hybrid` (RRF), `hybrid_rerank` (RRF then the fixture reranker).
  `candidate_k = 20`, `top_k = 10`, `rrf_k = 60`.
- **Metrics:** recall@3 (expected document in the top three), MRR@10 (mean of 1/rank of the first
  expected hit within ten).
- **Environment:** fixture embedder `fixture-concept-hash-384`, fixture reranker `fixture-coverage-v1`,
  PostgreSQL 18.7 with pgvector 0.8.7 on macOS (Apple Silicon). The compose image (`pgvector/pgvector:pg16`) was not run.
- **Run:** `DATABASE_URL=... python -m app.eval_harness --write`. The harness uses an isolated tenant
  (`eval-lab`) and deletes its documents afterwards. Results are reproducible: a test runs it twice
  and checks the recorded file against a fresh run.

## Results (recorded in `backend/app/fixtures/eval_results.json`)

| Mode | Recall@3 | MRR@10 | Synonym MRR | Code MRR |
|---|---|---|---|---|
| Dense only | 1.000 | 0.833 | 0.700 | 1.000 |
| Sparse only | 0.917 | 0.833 | 0.600 | 1.000 |
| Hybrid (RRF) | 0.917 | 0.854 | 0.650 | 1.000 |
| Hybrid + rerank | 0.917 | 0.854 | 0.650 | 1.000 |

## What this shows, and what it does not

- On this set, **dense-only had the best recall@3**. Hybrid improved MRR over sparse-only
  (0.854 vs 0.833) and matched sparse on recall, so the fusion did not recover the one query that
  dense found and the fused list missed. This is a real result of the configuration, not a tuned one.
- The fixture reranker did not change any ordering here. It scores the same concept-mapped terms
  as the fixture embedder, so it adds little information. A learned cross-encoder would be needed
  to test the reranking value honestly.
- Synonym queries favour dense retrieval, as expected. Full-text search cannot match "vacation"
  when the text only says "leave".
- **Sample size.** Twelve queries and eight documents. One query moves recall@3 by 0.083. None of these
  differences is statistically meaningful, and nothing here is a benchmark claim.
- **Not measured:** Azure embeddings, Azure LLM reranking, latency percentiles, throughput, recall
  under tenant and clearance filters at scale, and the HNSW recall at `ef_search` settings.
