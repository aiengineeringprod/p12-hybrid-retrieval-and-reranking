"""Hybrid retrieval orchestrator: dense and sparse in parallel, RRF fusion, then reranking.

Budgets: the whole retrieval runs under one deadline (SearchTimeout on expiry). The
rerank stage has its own timeout, capped by the time left. A rerank that times out,
is unreachable or fails validation does not fail the request: the hits keep fusion
order and the response is marked degraded with the reason. A retrieval that times
out fails the request, because there is no evidence to return.
"""

import asyncio
from dataclasses import dataclass
from time import perf_counter

from opentelemetry.trace import Status, StatusCode

from .contracts import StageView
from .rerankers.base import Reranker, RerankRejected, RerankUnavailable, validate_proposal
from .retrieval.dense import DenseRetriever
from .retrieval.fusion import Fused, reciprocal_rank_fusion
from .retrieval.sparse import SparseRetriever
from .telemetry import rerank_total, stage_seconds, tracer


class SearchTimeout(Exception):
    def __init__(self, stage: str):
        super().__init__(f"Deadline exceeded during {stage}")
        self.stage = stage


@dataclass(frozen=True)
class RankedHit:
    fused: Fused
    rerank_score: float | None
    final_score: float


@dataclass(frozen=True)
class SearchOutcome:
    status: str  # ok | degraded
    error_code: str | None
    reranker: str
    stages: list[StageView]
    hits: list[RankedHit]


class HybridSearch:
    def __init__(
        self,
        *,
        dense: DenseRetriever | None,
        sparse: SparseRetriever | None,
        reranker: Reranker | None,
        rrf_k: int = 60,
        rerank_timeout_seconds: float = 1.5,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.rerank_timeout_seconds = rerank_timeout_seconds

    async def run(
        self,
        *,
        tenant_id: str,
        classes: list[str],
        query: str,
        mode: str,
        top_k: int,
        candidate_k: int,
        rerank: bool,
        deadline_seconds: float,
    ) -> SearchOutcome:
        loop = asyncio.get_running_loop()
        deadline_at = loop.time() + deadline_seconds
        stages = {name: StageView(name=name, status="pending") for name in ("dense", "sparse", "fusion", "rerank")}
        if mode == "dense_only":
            stages["sparse"].status, stages["sparse"].detail = "skipped", "mode dense_only"
        if mode == "sparse_only":
            stages["dense"].status, stages["dense"].detail = "skipped", "mode sparse_only"

        try:
            async with asyncio.timeout(deadline_seconds):
                retrieved = await self._retrieve(stages, tenant_id, classes, query, mode, candidate_k)
        except TimeoutError as exc:
            for name in ("dense", "sparse"):
                if stages[name].status in ("pending", "running"):
                    stages[name].status, stages[name].detail = "failed", "deadline exceeded"
            raise SearchTimeout("retrieval") from exc

        started = perf_counter()
        with tracer.start_as_current_span("fuse.rrf") as span:
            fused = reciprocal_rank_fusion(retrieved, k=self.rrf_k)
            span.set_attribute("candidates.fused", len(fused))
        stages["fusion"] = StageView(
            name="fusion",
            status="completed",
            count=len(fused),
            duration_ms=int((perf_counter() - started) * 1000),
            detail=f"reciprocal rank fusion, k={self.rrf_k}",
        )
        stage_seconds.labels(stage="fusion").observe(stages["fusion"].duration_ms / 1000)

        if not rerank or self.reranker is None:
            stages["rerank"] = StageView(
                name="rerank",
                status="skipped",
                detail="rerank disabled by request" if not rerank else "no reranker configured",
            )
            hits = [RankedHit(f, None, f.rrf_score) for f in fused[:top_k]]
            return SearchOutcome("ok", None, "none", list(stages.values()), hits)

        pool = fused[:candidate_k]
        budget = min(self.rerank_timeout_seconds, max(0.0, deadline_at - loop.time()))
        return await self._rerank(stages, query, pool, top_k, budget)

    async def _retrieve(self, stages, tenant_id, classes, query, mode, candidate_k) -> dict[str, list]:
        names: list[str] = []
        coroutines = []
        if mode in ("hybrid", "dense_only") and self.dense is not None:
            names.append("dense")
            coroutines.append(
                self._timed(stages["dense"], "dense", self.dense.search(tenant_id, query, classes, candidate_k))
            )
        if mode in ("hybrid", "sparse_only") and self.sparse is not None:
            names.append("sparse")
            coroutines.append(
                self._timed(stages["sparse"], "sparse", self.sparse.search(tenant_id, query, classes, candidate_k))
            )
        results = await asyncio.gather(*coroutines, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return dict(zip(names, results, strict=True))

    async def _timed(self, stage: StageView, name: str, awaitable):
        stage.status = "running"
        started = perf_counter()
        with tracer.start_as_current_span(f"retrieve.{name}") as span:
            try:
                candidates = await awaitable
            except Exception as exc:
                stage.status, stage.detail = "failed", type(exc).__name__
                span.set_status(Status(StatusCode.ERROR))
                raise
            span.set_attribute("candidates.count", len(candidates))
        stage.status = "completed"
        stage.count = len(candidates)
        stage.duration_ms = int((perf_counter() - started) * 1000)
        stage.detail = "pgvector HNSW cosine" if name == "dense" else "tsvector GIN, ts_rank_cd"
        stage_seconds.labels(stage=name).observe(stage.duration_ms / 1000)
        return candidates

    async def _rerank(self, stages, query, pool: list[Fused], top_k: int, budget: float) -> SearchOutcome:
        reranker_name = self.reranker.name
        keys = [f.key for f in pool]
        started = perf_counter()
        degraded_code: str | None = None
        with tracer.start_as_current_span("rerank") as span:
            span.set_attribute("candidates.count", len(pool))
            try:
                if budget <= 0:
                    raise TimeoutError
                async with asyncio.timeout(budget):
                    proposal = await self.reranker.score(query, [(f.key, f.candidate.content) for f in pool])
                scores = validate_proposal(keys, proposal)
            except TimeoutError:
                degraded_code, detail = "RERANK_TIMEOUT", "reranker exceeded its budget; fusion order kept"
            except RerankRejected:
                degraded_code, detail = "RERANK_REJECTED", "reranker output failed validation; fusion order kept"
            except RerankUnavailable:
                degraded_code, detail = "RERANK_UNAVAILABLE", "reranker unreachable; fusion order kept"
        duration = int((perf_counter() - started) * 1000)
        stage_seconds.labels(stage="rerank").observe(duration / 1000)
        rerank_total.labels(outcome=degraded_code or "completed").inc()
        if degraded_code is not None:
            stages["rerank"] = StageView(
                name="rerank", status="degraded", duration_ms=duration, count=len(pool), detail=detail
            )
            hits = [RankedHit(f, None, f.rrf_score) for f in pool[:top_k]]
            return SearchOutcome("degraded", degraded_code, reranker_name, list(stages.values()), hits)
        ordered = sorted(
            pool, key=lambda f: (-scores[f.key], -f.rrf_score, f.candidate.filename, f.candidate.chunk_index)
        )
        stages["rerank"] = StageView(
            name="rerank",
            status="completed",
            duration_ms=duration,
            count=len(pool),
            detail=f"{reranker_name} scored {len(pool)} candidates",
        )
        hits = [RankedHit(f, scores[f.key], scores[f.key]) for f in ordered[:top_k]]
        return SearchOutcome("ok", None, reranker_name, list(stages.values()), hits)
