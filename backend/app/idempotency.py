"""Idempotency-Key handling persisted in PostgreSQL.

States: in_progress -> completed (replay the stored response) or unknown_outcome
(a retry reconciles by running again; storage is idempotent by content hash, so the
re-run cannot duplicate data). A key reused for a different request is a 409 conflict.
A request that failed before any side effect releases its key so the client may retry.
"""

import hashlib
import json
from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from .contracts import DomainError


def fingerprint(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class IdempotencyStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def begin(self, tenant_id: str, key: str, operation: str, digest: str) -> tuple[str, dict | None]:
        """Returns ("new", None), ("replay", response) or ("reconcile", None). Raises 409 otherwise."""
        now = datetime.now(UTC)
        async with self.engine.begin() as connection:
            inserted = await connection.scalar(
                text(
                    "INSERT INTO idempotency_v1 (tenant_id, idem_key, operation, fingerprint, status, "
                    "created_at, updated_at) VALUES (:tenant, :key, :op, :fp, 'in_progress', :now, :now) "
                    "ON CONFLICT (tenant_id, idem_key) DO NOTHING RETURNING 1"
                ),
                {"tenant": tenant_id, "key": key, "op": operation, "fp": digest, "now": now},
            )
            if inserted:
                return "new", None
            row = (
                (
                    await connection.execute(
                        text(
                            "SELECT operation, fingerprint, status, response FROM idempotency_v1 "
                            "WHERE tenant_id = :tenant AND idem_key = :key"
                        ),
                        {"tenant": tenant_id, "key": key},
                    )
                )
                .mappings()
                .first()
            )
            if row is None or row["fingerprint"] != digest or row["operation"] != operation:
                raise DomainError(409, "IDEMPOTENCY_CONFLICT", "Key was used for a different request")
            if row["status"] == "completed":
                response = row["response"]
                return "replay", json.loads(response) if isinstance(response, str) else response
            if row["status"] == "unknown_outcome":
                took = await connection.scalar(
                    text(
                        "UPDATE idempotency_v1 SET status = 'in_progress', updated_at = :now "
                        "WHERE tenant_id = :tenant AND idem_key = :key AND status = 'unknown_outcome' RETURNING 1"
                    ),
                    {"tenant": tenant_id, "key": key, "now": now},
                )
                if took:
                    return "reconcile", None
            raise DomainError(409, "IDEMPOTENCY_IN_PROGRESS", "A request with this key is still running")

    async def finish(self, tenant_id: str, key: str, status: str, response: dict) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "UPDATE idempotency_v1 SET status = :status, response = CAST(:response AS jsonb), "
                    "updated_at = :now WHERE tenant_id = :tenant AND idem_key = :key"
                ),
                {
                    "status": status,
                    "response": json.dumps(response, default=str),
                    "now": datetime.now(UTC),
                    "tenant": tenant_id,
                    "key": key,
                },
            )

    async def release(self, tenant_id: str, key: str) -> None:
        """Free a key whose request failed before any side effect, so the client can retry."""
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "DELETE FROM idempotency_v1 WHERE tenant_id = :tenant AND idem_key = :key "
                    "AND status = 'in_progress'"
                ),
                {"tenant": tenant_id, "key": key},
            )
