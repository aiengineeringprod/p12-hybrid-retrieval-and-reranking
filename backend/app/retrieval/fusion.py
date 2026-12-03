"""Reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009).

score(d) = sum over retrievers r of 1 / (k + rank_r(d)), with 1-based ranks and k = 60
by default. Only ranks are used, so the incompatible scales of cosine similarity and
ts_rank_cd never have to be normalised against each other. The per-retriever native
scores are kept for evidence. Ties are broken by the best single rank, then by filename and chunk index (never by
random IDs), so the output is reproducible.
"""

from dataclasses import dataclass, field

from .types import Candidate


@dataclass(frozen=True)
class Fused:
    candidate: Candidate
    rrf_score: float
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.candidate.key


def reciprocal_rank_fusion(rankings: dict[str, list[Candidate]], k: int = 60) -> list[Fused]:
    if k < 1:
        raise ValueError("RRF constant k must be at least 1")
    totals: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    native: dict[str, dict[str, float]] = {}
    sample: dict[str, Candidate] = {}
    for name, candidates in rankings.items():
        for position, candidate in enumerate(candidates, start=1):
            key = candidate.key
            totals[key] = totals.get(key, 0.0) + 1.0 / (k + position)
            ranks.setdefault(key, {})[name] = position
            native.setdefault(key, {})[name] = candidate.score
            sample.setdefault(key, candidate)
    ordered = sorted(
        totals,
        key=lambda key: (-totals[key], min(ranks[key].values()), sample[key].filename, sample[key].chunk_index),
    )
    return [Fused(sample[key], round(totals[key], 10), dict(ranks[key]), dict(native[key])) for key in ordered]
