"""Versioned API and domain contracts. Extra fields are rejected everywhere.

CONTRACT_VERSION is part of every response body and of the OpenAPI info block.
A breaking change to a field or error code requires a new major version.
"""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION = "1.0.0"
POLICY_VERSION = "p12-policy-2026-12-01"
TENANT_PATTERN = r"^[A-Za-z0-9._-]+$"
MAX_TEXT_CHARS = 256 * 1024


class Classification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


# Ordered from least to most sensitive. Index comparison is the access rule.
CLASS_ORDER: tuple[Classification, ...] = tuple(Classification)
Role = Literal["reader", "contributor", "steward"]
ROLE_CLEARANCE: dict[str, Classification] = {
    "reader": Classification.INTERNAL,
    "contributor": Classification.CONFIDENTIAL,
    "steward": Classification.RESTRICTED,
}
WRITE_ROLES = frozenset({"contributor", "steward"})


def at_most(clearance: Classification) -> list[str]:
    """Classification values a clearance may read (least sensitive first)."""
    return [c.value for c in CLASS_ORDER[: CLASS_ORDER.index(clearance) + 1]]


def within_clearance(value: str | Classification, clearance: Classification) -> bool:
    return CLASS_ORDER.index(Classification(value)) <= CLASS_ORDER.index(clearance)


class DomainError(Exception):
    """An expected, client-actionable failure. The code is stable; the message is not."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Principal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenant_id: str = Field(min_length=1, max_length=80, pattern=TENANT_PATTERN)
    caller_id: str = Field(min_length=1, max_length=80, pattern=TENANT_PATTERN)
    role: Role


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str


class StageView(BaseModel):
    name: str
    status: Literal["pending", "running", "completed", "skipped", "failed", "degraded"]
    duration_ms: int | None = None
    count: int | None = Field(default=None, description="Candidates or chunks produced by the stage.")
    detail: str = ""


class _Scoped(BaseModel):
    """Fields every request carries: identity claims that must match the credential, plus purpose."""

    model_config = ConfigDict(extra="forbid")
    tenant_id: str = Field(min_length=1, max_length=80, pattern=TENANT_PATTERN)
    caller_id: str = Field(min_length=1, max_length=80, pattern=TENANT_PATTERN)
    purpose: str = Field(min_length=5, max_length=200, description="Why this request is made.")
    request_id: str | None = Field(default=None, max_length=64)
    deadline_ms: int = Field(
        default=2000, ge=100, le=5000, description="Requested deadline. The policy maximum still applies."
    )


class IngestRequest(_Scoped):
    """Paste-in document. Only .txt and .md filenames are accepted."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tenant_id": "learning-lab",
                    "caller_id": "local-engineer",
                    "purpose": "Load the leave policy for hybrid retrieval",
                    "classification": "internal",
                    "filename": "leave-policy.md",
                    "text": "Employees accrue 1.5 days of annual leave per month of service.",
                    "deadline_ms": 2000,
                }
            ]
        },
    )
    classification: Classification = Classification.INTERNAL
    filename: str = Field(default="note.md", min_length=1, max_length=255)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL characters are not accepted")
        return value


class SearchRequest(_Scoped):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tenant_id": "learning-lab",
                    "caller_id": "local-engineer",
                    "purpose": "Answer a policy question for an employee",
                    "query": "How many vacation days do I earn each month?",
                    "top_k": 3,
                    "candidate_k": 20,
                    "mode": "hybrid",
                    "rerank": True,
                    "deadline_ms": 2000,
                }
            ]
        },
    )
    query: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10, description="Results returned.")
    candidate_k: int = Field(default=20, ge=5, le=50, description="Candidates taken from each retriever before fusion.")
    mode: Literal["hybrid", "dense_only", "sparse_only"] = "hybrid"
    rerank: bool = True

    @field_validator("query")
    @classmethod
    def no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL characters are not accepted")
        return value

    @model_validator(mode="after")
    def budget(self) -> "SearchRequest":
        if self.top_k > self.candidate_k:
            raise ValueError("top_k must not exceed candidate_k")
        return self


class IngestResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    status: Literal["created", "unchanged", "unknown_outcome"]
    error_code: str | None = None
    document_id: str | None = None
    filename: str
    classification: Classification
    content_hash: str | None = None
    chunk_count: int = 0
    stages: list[StageView]
    policy_version: str
    request_id: str


class SearchHit(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "chunk_ref": "3f1c9a2e-8d4b-4e5f-9a7b-1c2d3e4f5a6b:0",
                    "document_id": "3f1c9a2e-8d4b-4e5f-9a7b-1c2d3e4f5a6b",
                    "filename": "leave-policy.md",
                    "chunk_index": 0,
                    "classification": "internal",
                    "preview": "Employees accrue 1.5 days of annual leave per month of service.",
                    "dense_rank": 1,
                    "dense_score": 0.8123,
                    "sparse_rank": 2,
                    "sparse_score": 0.0607,
                    "rrf_score": 0.0325,
                    "rerank_score": 0.9,
                    "final_score": 0.9,
                }
            ]
        }
    )
    chunk_ref: str = Field(description="Stable reference: document ID and chunk index.")
    document_id: str
    filename: str
    chunk_index: int
    classification: Classification
    preview: str = Field(description="First 160 characters of the stored chunk.")
    dense_rank: int | None = Field(default=None, description="1-based rank from pgvector, if retrieved.")
    dense_score: float | None = Field(default=None, description="Cosine similarity from pgvector.")
    sparse_rank: int | None = Field(default=None, description="1-based rank from tsvector search.")
    sparse_score: float | None = Field(default=None, description="ts_rank_cd relevance.")
    rrf_score: float = Field(description="Reciprocal rank fusion: sum of 1/(k + rank).")
    rerank_score: float | None = Field(default=None, description="Reranker score in [0, 1].")
    final_score: float = Field(description="rerank_score when reranked, otherwise rrf_score.")


class SearchResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    run_id: str
    request_id: str
    status: Literal["ok", "degraded"]
    error_code: str | None = Field(
        default=None, description="Set when status is degraded: RERANK_TIMEOUT, RERANK_REJECTED or RERANK_UNAVAILABLE."
    )
    mode: str
    reranker: str
    clearance: Classification
    policy_version: str
    stages: list[StageView]
    hits: list[SearchHit]
    evidence_reference: str


class SearchRunView(BaseModel):
    run_id: str
    status: Literal["ok", "degraded", "timed_out", "failed"]
    error_code: str | None
    mode: str
    reranker: str
    query_hash: str = Field(description="SHA-256 of the query. The query text is not retained.")
    top_k: int
    candidate_k: int
    clearance: Classification
    policy_version: str
    trace_id: str
    created_at: datetime
    stages: list[StageView]
    hits: list[SearchHit]


class DocumentSummary(BaseModel):
    id: str
    filename: str
    classification: Classification
    content_hash: str
    chunk_count: int
    embedding_model: str
    created_at: datetime


class ChunkPreview(BaseModel):
    chunk_index: int
    char_count: int
    preview: str = Field(description="First 160 characters of the stored chunk.")


class DocumentDetail(DocumentSummary):
    chunks: list[ChunkPreview]
