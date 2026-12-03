"""Deterministic offline reranker. It scores query coverage, not meaning.

For each passage: the share of distinct query content terms it contains (0.8 weight)
and the share of adjacent query term pairs it contains (0.2 weight). Terms go through
the shared concept map, so it is as synonym-aware as the fixture embedder. Use it for
tests and offline demonstrations; it is not a learned cross-encoder.
"""

from ..lexicon import content_tokens


def coverage_score(query: str, passage: str) -> float:
    query_terms = content_tokens(query)
    if not query_terms:
        return 0.0
    distinct = list(dict.fromkeys(query_terms))
    passage_terms = set(content_tokens(passage))
    term_share = sum(1 for term in distinct if term in passage_terms) / len(distinct)
    pairs = list(dict.fromkeys(zip(query_terms, query_terms[1:], strict=False)))
    passage_list = content_tokens(passage)
    passage_pairs = set(zip(passage_list, passage_list[1:], strict=False))
    pair_share = (sum(1 for pair in pairs if pair in passage_pairs) / len(pairs)) if pairs else term_share
    return round(min(1.0, max(0.0, 0.8 * term_share + 0.2 * pair_share)), 6)


class FixtureReranker:
    name = "fixture-coverage-v1"

    async def score(self, query: str, passages: list[tuple[str, str]]) -> dict[str, float]:
        return {key: coverage_score(query, text) for key, text in passages}
