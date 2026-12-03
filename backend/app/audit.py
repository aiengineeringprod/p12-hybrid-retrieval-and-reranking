"""Evidence store: structured audit events and search-run records. No document text, no raw query.

Search runs are readable only by the caller that created them, inside the same tenant.
"""

import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine


class EvidenceStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def record_event(
        self,
        *,
        tenant_id: str,
        caller_id: str,
        role: str,
        action: str,
        resource: str,
        policy_version: str,
        outcome: str,
        request_id: str,
        detail: dict | None = None,
    ) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO audit_events_v1 (tenant_id, caller_id, role, action, resource, policy_version, "
                    "outcome, request_id, detail, created_at) VALUES (:tenant, :caller, :role, :action, "
                    ":resource, :policy, :outcome, :request, CAST(:detail AS jsonb), :now)"
                ),
                {
                    "tenant": tenant_id,
                    "caller": caller_id,
                    "role": role,
                    "action": action,
                    "resource": resource,
                    "policy": policy_version,
                    "outcome": outcome,
                    "request": request_id,
                    "detail": json.dumps(detail or {}, default=str),
                    "now": datetime.now(UTC),
                },
            )

    async def save_search_run(self, run: dict) -> str:
        run_id = uuid4()
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO search_runs_v1 (id, tenant_id, caller_id, status, error_code, mode, reranker, "
                    "query_hash, top_k, candidate_k, clearance, policy_version, trace_id, request_id, stages, "
                    "hits, created_at) VALUES (:id, :tenant_id, :caller_id, :status, :error, :mode, :reranker, :qhash, "
                    ":top_k, :candidate_k, :clearance, :policy, :trace, :request, CAST(:stages AS jsonb), "
                    "CAST(:hits AS jsonb), :now)"
                ),
                {
                    **run,
                    "id": run_id,
                    "stages": json.dumps(run["stages"], default=str),
                    "hits": json.dumps(run["hits"], default=str),
                    "now": datetime.now(UTC),
                },
            )
        return str(run_id)

    async def get_search_run(self, tenant_id: str, caller_id: str, run_id: str) -> dict | None:
        try:
            parsed = UUID(run_id)
        except ValueError:
            return None
        async with self.engine.connect() as connection:
            row = (
                (
                    await connection.execute(
                        text(
                            "SELECT id, status, error_code, mode, reranker, query_hash, top_k, candidate_k, "
                            "clearance, policy_version, trace_id, created_at, stages, hits FROM search_runs_v1 "
                            "WHERE id = :id AND tenant_id = :tenant AND caller_id = :caller"
                        ),
                        {"id": parsed, "tenant": tenant_id, "caller": caller_id},
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            return None
        return {**row, "id": str(row["id"])}

    async def count_events(self, tenant_id: str, action: str) -> int:
        async with self.engine.connect() as connection:
            return int(
                await connection.scalar(
                    text("SELECT count(*) FROM audit_events_v1 WHERE tenant_id = :tenant AND action = :action"),
                    {"tenant": tenant_id, "action": action},
                )
            )
