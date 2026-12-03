"""Unit tests for the hybrid search orchestrator with fake retrievers: budgets, timeouts and degradation."""

import asyncio
import inspect

import pytest

from app.rerankers.base import RerankRejected, RerankUnavailable
from app.rerankers.fixture import FixtureReranker
from app.retrieval.types import Candidate
from app.search import HybridSearch, SearchTimeout


def cand(doc: str, text: str, score: float = 0.5) -> Candidate:
    return Candidate(
        document_id=doc, filename=f"{doc}.md", chunk_index=0, classification="internal", content=text, score=score
    )


class FakeDense:
    def __init__(self, items, delay=0.0, error=None):
        self.items, self.delay, self.error = items, delay, error

    async def search(self, tenant_id, query, classes, k):
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.items[:k]


class FakeSparse(FakeDense):
    pass


class ScriptedReranker:
    name = "scripted"

    def __init__(self, behaviour):
        self.behaviour = behaviour

    async def score(self, query, passages):
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        if inspect.iscoroutinefunction(self.behaviour):
            return await self.behaviour(passages)
        if callable(self.behaviour):
            return self.behaviour(passages)
        return self.behaviour


DENSE = [cand("alpha", "annual leave accrues monthly"), cand("beta", "remote work days"), cand("gamma", "receipts")]
SPARSE = [cand("gamma", "receipts over 25 dollars"), cand("alpha", "annual leave accrues monthly")]


def run(search, **changes):
    options = dict(
        tenant_id="t",
        classes=["public", "internal"],
        query="annual leave accrual",
        mode="hybrid",
        top_k=2,
        candidate_k=10,
        rerank=False,
        deadline_seconds=2.0,
    )
    return search.run(**{**options, **changes})


async def test_hybrid_fuses_both_retrievers_and_reports_every_stage():
    search = HybridSearch(dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=None)
    outcome = await run(search)
    stages = {s.name: s for s in outcome.stages}
    assert (stages["dense"].status, stages["dense"].count) == ("completed", 3)
    assert (stages["sparse"].status, stages["sparse"].count) == ("completed", 2)
    assert stages["fusion"].status == "completed" and stages["fusion"].count == 3  # alpha, beta, gamma
    assert stages["rerank"].status == "skipped"
    assert outcome.status == "ok" and outcome.error_code is None
    assert outcome.hits[0].fused.key == "alpha:0"  # in both lists at ranks 1 and 2


async def test_dense_only_and_sparse_only_skip_the_other_retriever():
    dense_only = await run(
        HybridSearch(dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=None), mode="dense_only"
    )
    assert {s.name: s.status for s in dense_only.stages}["sparse"] == "skipped"
    assert all("sparse" not in hit.fused.ranks for hit in dense_only.hits)
    sparse_only = await run(
        HybridSearch(dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=None), mode="sparse_only"
    )
    assert {s.name: s.status for s in sparse_only.stages}["dense"] == "skipped"


async def test_reranker_reorders_the_candidate_pool_and_sets_final_score_to_rerank_score():
    scores = {"gamma:0": 0.95, "alpha:0": 0.4, "beta:0": 0.1}
    search = HybridSearch(
        dense=FakeDense(DENSE),
        sparse=FakeSparse(SPARSE),
        reranker=ScriptedReranker(lambda passages: {k: scores[k] for k, _ in passages}),
    )
    outcome = await run(search, rerank=True, top_k=2)
    assert [hit.fused.key for hit in outcome.hits] == ["gamma:0", "alpha:0"]
    assert outcome.hits[0].final_score == outcome.hits[0].rerank_score == 0.95
    assert outcome.status == "ok"


@pytest.mark.parametrize(
    ("behaviour", "code"),
    [
        (RerankRejected("bad"), "RERANK_REJECTED"),
        (RerankUnavailable("down"), "RERANK_UNAVAILABLE"),
        ({"alpha:0": 9.0}, "RERANK_REJECTED"),  # out of range and incomplete
        ({"alpha:0": 0.5, "beta:0": 0.5, "gamma:0": 0.5, "x:0": 1.0}, "RERANK_REJECTED"),  # foreign key
    ],
)
async def test_invalid_or_unreachable_reranker_degrades_to_fusion_order(behaviour, code):
    search = HybridSearch(dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=ScriptedReranker(behaviour))
    outcome = await run(search, rerank=True, top_k=2)
    assert outcome.status == "degraded" and outcome.error_code == code
    assert [hit.fused.key for hit in outcome.hits] == ["alpha:0", "gamma:0"]  # fusion order kept
    assert all(hit.rerank_score is None for hit in outcome.hits)
    assert {s.name: s.status for s in outcome.stages}["rerank"] == "degraded"


async def test_slow_reranker_times_out_within_its_budget_and_keeps_results():
    async def slow(passages):
        await asyncio.sleep(1)
        return {k: 0.5 for k, _ in passages}

    search = HybridSearch(
        dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=ScriptedReranker(slow), rerank_timeout_seconds=0.05
    )
    outcome = await run(search, rerank=True)
    assert outcome.status == "degraded" and outcome.error_code == "RERANK_TIMEOUT"
    assert len(outcome.hits) == 2


async def test_retrieval_past_the_deadline_fails_the_request_with_stage_evidence():
    search = HybridSearch(dense=FakeDense(DENSE, delay=5), sparse=FakeSparse(SPARSE), reranker=None)
    with pytest.raises(SearchTimeout) as caught:
        await run(search, deadline_seconds=0.05)
    assert caught.value.stage == "retrieval"


async def test_a_retriever_error_propagates_instead_of_returning_partial_results():
    search = HybridSearch(dense=FakeDense(DENSE, error=RuntimeError("boom")), sparse=FakeSparse(SPARSE), reranker=None)
    with pytest.raises(RuntimeError):
        await run(search)


async def test_rerank_is_skipped_without_a_reranker_and_reports_none():
    search = HybridSearch(dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=None)
    outcome = await run(search, rerank=True)
    assert outcome.reranker == "none"
    assert {s.name: s.status for s in outcome.stages}["rerank"] == "skipped"


async def test_fixture_reranker_end_to_end_on_candidates():
    search = HybridSearch(dense=FakeDense(DENSE), sparse=FakeSparse(SPARSE), reranker=FixtureReranker())
    outcome = await run(search, query="receipts over 25 dollars", rerank=True, top_k=1)
    assert outcome.status == "ok" and outcome.hits[0].fused.key == "gamma:0"
