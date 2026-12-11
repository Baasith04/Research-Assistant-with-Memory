"""Repository for public.report_idempotency_keys and atomic claim RPC."""

from dataclasses import dataclass
from typing import Any, Literal, Optional
from uuid import UUID

from app.repositories.base import BaseRepository

ClaimOutcome = Literal["acquired", "completed", "in_progress", "conflict"]


@dataclass(frozen=True)
class IdempotencyClaimResult:
    """Result of atomically claiming a report idempotency key in PostgreSQL."""

    outcome: ClaimOutcome
    report_id: Optional[UUID] = None
    response_payload: Optional[dict[str, Any]] = None


class ReportIdempotencyRepository(BaseRepository):
    """Database-backed atomic idempotency coordination for report creation."""

    _TABLE = "report_idempotency_keys"
    _RPC_CLAIM = "claim_report_idempotency_key"

    def claim(
        self,
        *,
        user_id: UUID,
        idempotency_key: str,
        request_hash: str,
        stale_after_seconds: int = 120,
        ttl_seconds: int = 600,
    ) -> IdempotencyClaimResult:
        params = {
            "p_user_id": str(user_id),
            "p_idempotency_key": idempotency_key,
            "p_request_hash": request_hash,
            "p_stale_after_seconds": stale_after_seconds,
            "p_ttl_seconds": ttl_seconds,
        }
        rows = self._execute(
            "claim report idempotency key",
            lambda: self._client.rpc(self._RPC_CLAIM, params).execute(),
        )
        row = rows[0] if rows else {"outcome": "conflict"}
        raw_rid = row.get("report_id")
        return IdempotencyClaimResult(
            outcome=row["outcome"],
            report_id=UUID(raw_rid) if raw_rid else None,
            response_payload=row.get("response_payload"),
        )

    def get_status(
        self, *, user_id: UUID, idempotency_key: str
    ) -> Optional[dict[str, Any]]:
        rows = self._execute(
            "get report idempotency key status",
            lambda: self._client.table(self._TABLE)
            .select("status,request_hash,report_id,response_payload")
            .eq("user_id", str(user_id))
            .eq("idempotency_key", idempotency_key)
            .execute(),
        )
        return rows[0] if rows else None

    def mark_completed(
        self,
        *,
        user_id: UUID,
        idempotency_key: str,
        report_id: Optional[UUID],
        response_payload: dict[str, Any],
    ) -> None:
        self._execute(
            "mark report idempotency key completed",
            lambda: self._client.table(self._TABLE)
            .update(
                {
                    "status": "completed",
                    "report_id": str(report_id) if report_id else None,
                    "response_payload": response_payload,
                }
            )
            .eq("user_id", str(user_id))
            .eq("idempotency_key", idempotency_key)
            .execute(),
        )

    def mark_failed(self, *, user_id: UUID, idempotency_key: str) -> None:
        self._execute(
            "mark report idempotency key failed",
            lambda: self._client.table(self._TABLE)
            .update({"status": "failed"})
            .eq("user_id", str(user_id))
            .eq("idempotency_key", idempotency_key)
            .execute(),
        )
