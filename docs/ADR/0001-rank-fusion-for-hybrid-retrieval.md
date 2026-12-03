# ADR 0001: Reciprocal rank fusion for hybrid retrieval

- **Status:** Accepted (this slice)
- **Date:** 2026-12-03

## Context

Dense (cosine similarity from pgvector) and sparse (`ts_rank_cd` from PostgreSQL full-text) scores live on
incompatible scales. Each retriever is strong on different query types: dense on paraphrase, sparse on
exact identifiers. The system needs one ordering over both, without per-corpus weight tuning.

## Decision

Combine the two ranked lists with reciprocal rank fusion, `score(d) = Σ 1 / (k + rank_r(d))`, with
`k = 60` and 1-based ranks. Keep each retriever's rank and native score on every hit for evidence.

## Alternatives considered

| Option | Why not (for now) |
|---|---|
| Weighted sum of normalised scores | Needs a normalisation choice per corpus and a tuned weight; the scales drift as data changes |
| Min-max normalisation then sum | Sensitive to outliers in a candidate list of 20 |
| Learned fusion model | Needs labelled relevance data this project does not have |
| Dense only | Misses exact codes such as reference identifiers; the fixture shows sparse wins some queries |

## Consequences

- Positive: no weights to tune; the ordering is explainable from the ranks shown in the UI.
- Positive: deterministic ties (filename, chunk index), so the evaluation is reproducible.
- Negative: rank fusion discards magnitude. A document with a very strong dense score at rank 2 can
  lose to a weaker document ranked 1 in both lists. The offline evaluation shows this effect:
  hybrid did not beat dense-only on recall@3 for this corpus.
- Revisit when a labelled relevance set exists; a weighted or learned fusion can then be measured against RRF.
