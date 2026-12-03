# ADR 0002: Reranker output is a validated proposal, with visible fallback

- **Status:** Accepted (this slice)
- **Date:** 2026-12-03

## Context

A reranker, especially an LLM, reads retrieved passages. Those passages are untrusted: a document can
contain instructions aimed at the model. The model's answer is also untrusted output. Failing the whole
search whenever the reranker misbehaves would make the system fragile; silently using a bad ranking would
make it wrong.

## Decision

1. The reranker receives a fixed candidate pool and must return **exactly one finite score in [0, 1] for
   each candidate key that was sent**. Missing, extra, duplicate, out-of-range, boolean or non-numeric values
   are rejected (`validate_proposal`).
2. The Azure LLM reranker sends passages as JSON data, states in the system prompt that they are not
   instructions, asks for JSON mode at temperature 0, and maps model ids (`c1`…`cN`) back to keys.
   Unknown, repeated or extra fields are rejected before validation.
3. A rejected, late or unreachable reranker does **not** fail the request. The response keeps fusion
   order, sets `status: "degraded"`, and names the reason (`RERANK_REJECTED`, `RERANK_TIMEOUT`,
   `RERANK_UNAVAILABLE`). The UI says so.
4. Retries are bounded: one retry for transient statuses on the LLM reranker.

## Alternatives considered

| Option | Why not |
|---|---|
| Fail the request when the reranker fails | Turns an enhancement into a hard dependency |
| Trust the model's ordering and ids | A passage could inject ids or scores for candidates the caller should not see |
| Rely on the prompt alone | Prompt framing reduces injection, it does not enforce anything |
| Constrain output with a grammar only | Useful, but it still needs the semantic checks above (ids, coverage) |

## Consequences

- Positive: a hostile or broken model can only change ordering within the candidate set it was given,
  which the caller's tenant and clearance already allowed.
- Positive: degradation is visible in the response and in `p12_rerank_total{outcome}`.
- Negative: a reranker that is consistently rejected silently costs quality; stewards should watch the metric.
- Negative: the validation is strict, so a model that returns scores as strings is rejected even when
  the meaning is clear. This is intentional.
