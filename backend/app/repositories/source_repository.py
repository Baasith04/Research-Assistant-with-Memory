"""Repository for public.sources table."""

from typing import Any, Optional
from uuid import UUID

from app.models.database import SourceRecord, SourceStatus
from app.repositories.base import BaseRepository


class SourceRepository(BaseRepository):
    """Data access methods for user-owned ingested URLs."""

    _TABLE = "sources"

    def create(
        self,
        user_id: UUID,
        url: str,
        domain: Optional[str] = None,
        title: Optional[str] = None,
        status: SourceStatus = "pending",
        active_job_id: Optional[UUID] = None,
    ) -> SourceRecord:
        payload: dict[str, Any] = {
            "user_id": str(user_id),
            "url": url,
            "domain": domain,
            "title": title,
            "status": status,
        }
        if active_job_id is not None:
            payload["active_job_id"] = str(active_job_id)
        rows = self._execute(
            "create source",
            lambda: self._client.table(self._TABLE).insert(payload).execute(),
        )
        return SourceRecord.model_validate(rows[0])

    def get_by_id(self, source_id: UUID, user_id: UUID) -> Optional[SourceRecord]:
        rows = self._execute(
            "get source by id",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("id", str(source_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return SourceRecord.model_validate(rows[0]) if rows else None

    def get_by_ids(self, source_ids: list[UUID], user_id: UUID) -> list[SourceRecord]:
        if not source_ids:
            return []
        str_ids = [str(sid) for sid in source_ids]
        rows = self._execute(
            "get sources by ids",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .in_("id", str_ids)
            .eq("user_id", str(user_id))
            .execute(),
        )
        return [SourceRecord.model_validate(row) for row in (rows or [])]

    def get_by_url(self, user_id: UUID, url: str) -> Optional[SourceRecord]:
        rows = self._execute(
            "get source by url",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("user_id", str(user_id))
            .eq("url", url)
            .execute(),
        )
        return SourceRecord.model_validate(rows[0]) if rows else None

    def list_by_user(
        self, user_id: UUID, limit: int = 50, offset: int = 0
    ) -> list[SourceRecord]:
        rows = self._execute(
            "list sources",
            lambda: self._client.table(self._TABLE)
            .select("*")
            .eq("user_id", str(user_id))
            .order("created_at", desc=True)
            .range(offset, offset + limit - 1)
            .execute(),
        )
        return [SourceRecord.model_validate(row) for row in (rows or [])]

    def update_status(
        self,
        source_id: UUID,
        user_id: UUID,
        status: SourceStatus,
        *,
        title: Optional[str] = None,
        content_hash: Optional[str] = None,
        error_message: Optional[str] = None,
        active_job_id: Optional[UUID] = None,
    ) -> Optional[SourceRecord]:
        updates: dict[str, Any] = {
            "status": status,
            "error_message": error_message,
        }
        if title is not None:
            updates["title"] = title
        if content_hash is not None:
            updates["content_hash"] = content_hash
        if active_job_id is not None:
            updates["active_job_id"] = str(active_job_id)

        rows = self._execute(
            "update source status",
            lambda: self._client.table(self._TABLE)
            .update(updates)
            .eq("id", str(source_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return SourceRecord.model_validate(rows[0]) if rows else None

    def delete(self, source_id: UUID, user_id: UUID) -> bool:
        rows = self._execute(
            "delete source",
            lambda: self._client.table(self._TABLE)
            .delete()
            .eq("id", str(source_id))
            .eq("user_id", str(user_id))
            .execute(),
        )
        return bool(rows)
