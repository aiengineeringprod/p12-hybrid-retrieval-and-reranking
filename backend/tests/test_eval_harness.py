"""The offline evaluation is reproducible: the same data gives the same numbers, and the recorded file matches."""

import json

import pytest

from app.eval_harness import FIXTURES, run_evaluation

pytestmark = pytest.mark.asyncio


async def test_evaluation_is_deterministic_and_covers_every_mode(database_url):
    first = await run_evaluation(database_url)
    second = await run_evaluation(database_url)
    assert first == second
    assert set(first["modes"]) == {"dense_only", "sparse_only", "hybrid", "hybrid_rerank"}
    assert first["dataset"]["documents"] == 8 and first["dataset"]["queries_count"] == 12
    for mode in first["modes"].values():
        assert 0.0 <= mode["recall_at_3"] <= 1.0 and 0.0 <= mode["mrr_at_10"] <= 1.0
        assert len(mode["queries"]) == 12


async def test_recorded_results_match_a_fresh_run(database_url):
    recorded = FIXTURES / "eval_results.json"
    if not recorded.exists():
        pytest.skip("eval_results.json not recorded yet; run python -m app.eval_harness --write")
    fresh = await run_evaluation(database_url)
    assert json.loads(recorded.read_text(encoding="utf-8")) == fresh
