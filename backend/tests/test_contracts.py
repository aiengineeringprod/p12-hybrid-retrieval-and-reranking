"""Unit tests: request contracts, boundaries and the role/clearance model."""

import pytest
from pydantic import ValidationError

from app.contracts import (
    CONTRACT_VERSION,
    Classification,
    IngestRequest,
    Principal,
    SearchRequest,
    at_most,
    within_clearance,
)

BASE = {"tenant_id": "learning-lab", "caller_id": "engineer", "purpose": "Answer a policy question"}


def search(**changes):
    return SearchRequest(**{**BASE, "query": "annual leave accrual", **changes})


def test_search_defaults_are_hybrid_with_rerank_and_documented_budgets():
    request = search()
    assert (request.mode, request.rerank, request.top_k, request.candidate_k, request.deadline_ms) == (
        "hybrid",
        True,
        3,
        20,
        2000,
    )


@pytest.mark.parametrize("top_k", [1, 10])
def test_top_k_accepts_inclusive_boundaries(top_k):
    assert search(top_k=top_k, candidate_k=10).top_k == top_k


@pytest.mark.parametrize("top_k", [0, 11])
def test_top_k_rejects_values_outside_the_boundary(top_k):
    with pytest.raises(ValidationError):
        search(top_k=top_k, candidate_k=20)


def test_top_k_may_not_exceed_candidate_budget():
    with pytest.raises(ValidationError, match="top_k must not exceed candidate_k"):
        search(top_k=8, candidate_k=5)


@pytest.mark.parametrize("candidate_k", [4, 51])
def test_candidate_budget_boundaries_are_enforced(candidate_k):
    with pytest.raises(ValidationError):
        search(candidate_k=candidate_k, top_k=1)


@pytest.mark.parametrize("deadline", [99, 5001])
def test_deadline_outside_policy_range_is_rejected(deadline):
    with pytest.raises(ValidationError):
        search(deadline_ms=deadline)


def test_deadline_at_policy_minimum_is_accepted():
    assert search(deadline_ms=100).deadline_ms == 100


def test_unknown_mode_is_rejected_deny_by_default():
    with pytest.raises(ValidationError):
        search(mode="graph")


def test_query_nul_and_short_query_are_rejected():
    with pytest.raises(ValidationError):
        search(query="ab")
    with pytest.raises(ValidationError):
        search(query="leave\x00policy")


def test_extra_fields_are_rejected_on_every_request():
    with pytest.raises(ValidationError):
        search(tenant_override="other-tenant")
    with pytest.raises(ValidationError):
        IngestRequest(**BASE, text="ok text", role="steward")


def test_ingest_rejects_nul_and_accepts_documented_default_filename():
    with pytest.raises(ValidationError):
        IngestRequest(**BASE, text="bad\x00text")
    assert IngestRequest(**BASE, text="ok").filename == "note.md"


def test_purpose_minimum_is_five_characters():
    assert IngestRequest(**{**BASE, "purpose": "abcde"}, text="ok").purpose == "abcde"
    with pytest.raises(ValidationError):
        IngestRequest(**{**BASE, "purpose": "abcd"}, text="ok")


def test_principal_rejects_unknown_role_and_extra_fields():
    with pytest.raises(ValidationError):
        Principal(tenant_id="t", caller_id="c", role="admin")
    with pytest.raises(ValidationError):
        Principal(tenant_id="t", caller_id="c", role="reader", scope="all")


def test_clearance_is_a_total_order_and_reader_cannot_see_confidential():
    assert at_most(Classification.INTERNAL) == ["public", "internal"]
    assert within_clearance("confidential", Classification.CONFIDENTIAL)
    assert not within_clearance("restricted", Classification.CONFIDENTIAL)


def test_contract_version_is_declared():
    assert CONTRACT_VERSION == "1.0.0"
